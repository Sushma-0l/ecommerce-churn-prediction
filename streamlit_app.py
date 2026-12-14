from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Customer Churn Predictor", page_icon="🛒", layout="centered")

# In training, Total_Purchases was capped at this value (99th percentile)
TOTAL_PURCHASES_CAP = 31.2

COUNTRIES = ["Australia", "Canada", "France", "Germany", "India", "Japan", "UK", "USA"]


@st.cache_resource
def load_model():
    """Load the full pipeline (imputer + scaler + encoder + model) saved in Colab."""
    return joblib.load(Path(__file__).parent / "model.pkl")


model = load_model()
FEATURES = list(model.feature_names_in_)


def predict(age, gender, country, quarter, membership_years, login_freq, session_dur,
            pages, cart_abandon, total_purchases, days_since, email_open, service_calls):
    total_purchases = min(total_purchases, TOTAL_PURCHASES_CAP)   # same cap as training

    row = {
        "Age": age,
        "Gender": gender,
        "Country": country,
        "Signup_Quarter": quarter,
        "Membership_Years": membership_years,
        "Login_Frequency": login_freq,
        "Session_Duration_Avg": session_dur,
        "Pages_Per_Session": pages,
        "Cart_Abandonment_Rate": cart_abandon,
        "Total_Purchases": total_purchases,
        "Days_Since_Last_Purchase": days_since,
        "Email_Open_Rate": email_open,
        "Customer_Service_Calls": service_calls,
    }

    # Engineered features: SAME formulas as Step 5 in the notebook
    row["purchases_per_year"] = total_purchases / max(membership_years, 0.1)
    row["engagement_score"] = login_freq * session_dur
    row["support_per_purchase"] = service_calls / (total_purchases + 1)

    # Columns not asked in the form become NaN; the pipeline fills them with the
    # training median. reindex also guarantees the training column order.
    X_row = pd.DataFrame([row]).reindex(columns=FEATURES)
    return float(model.predict_proba(X_row)[0, 1])


def get_suggestions(cart_abandon, service_calls, total_purchases, pages, session_dur,
                    email_open, login_freq, days_since):
    """Short rule-based tips. Thresholds come from the training data: each rule marks
    a group whose churn rate was clearly above average."""
    rules = [
        (cart_abandon >= 70, f"High cart abandonment ({cart_abandon:.0f}%)",
         "Send cart reminders and offer free shipping or a discount"),
        (service_calls >= 8, f"Many support calls ({service_calls:.0f})",
         "Follow up personally and fix their open issues"),
        (total_purchases <= 8, f"Few orders ({total_purchases:.0f})",
         "Give a discount on the next order or a loyalty reward"),
        ((pages <= 6) or (session_dur <= 20), "Low browsing activity",
         "Show personalised product recommendations"),
        (email_open <= 10, f"Low email opens ({email_open:.0f}%)",
         "Use push notifications or SMS instead of email"),
        (login_freq <= 6, f"Rare visits ({login_freq:.0f} logins/month)",
         "Send app notifications about new deals"),
        (days_since >= 45, f"No purchase for {days_since:.0f} days",
         "Send a 'we miss you' message with a comeback coupon"),
    ]
    return [(problem, action) for ok, problem, action in rules if ok][:4]  # 4 strongest


# ---------- Page ----------
DEFAULTS = dict(age=38.0, gender="Female", country="USA", quarter="Q1", membership=2.5,
                logins=11.0, session=27.0, pages=8.0, cart=58.0, purchases=12.0,
                days=21.0, email=20.0, calls=5.0)
HIGH_RISK = dict(age=30.0, gender="Male", country="USA", quarter="Q1", membership=1.0,
                 logins=4.0, session=12.0, pages=3.0, cart=85.0, purchases=5.0,
                 days=70.0, email=5.0, calls=12.0)
LOW_RISK = dict(age=45.0, gender="Female", country="Canada", quarter="Q2", membership=5.0,
                logins=25.0, session=40.0, pages=14.0, cart=25.0, purchases=20.0,
                days=5.0, email=35.0, calls=2.0)

for key, value in DEFAULTS.items():
    st.session_state.setdefault(key, value)


def load_example(values):
    st.session_state.update(values)


st.title("🛒 E-commerce Customer Churn Predictor")
st.write("Enter a customer's details to estimate the chance they will churn. "
         "Fields not shown here are filled with typical (median) values.")

c1, c2 = st.columns(2)
c1.button("Try a high-risk example", on_click=load_example, args=(HIGH_RISK,),
          use_container_width=True)
c2.button("Try a low-risk example", on_click=load_example, args=(LOW_RISK,),
          use_container_width=True)

with st.form("customer_form"):
    st.subheader("Customer profile")
    a, b, c, d = st.columns(4)
    age = a.number_input("Age", 18.0, 100.0, step=1.0, format="%.0f", key="age")
    gender = b.selectbox("Gender", ["Female", "Male", "Other"], key="gender")
    country = c.selectbox("Country", COUNTRIES, key="country")
    quarter = d.selectbox("Signup quarter", ["Q1", "Q2", "Q3", "Q4"], key="quarter")

    st.subheader("Behaviour")
    a, b, c = st.columns(3)
    membership = a.number_input("Membership years (0-10)", 0.0, 10.0, step=0.1,
                                format="%.1f", key="membership")
    logins = b.number_input("Logins per month (0-50)", 0.0, 50.0, step=1.0,
                            format="%.0f", key="logins")
    session = c.number_input("Avg session minutes (0-120)", 0.0, 120.0, step=1.0,
                             format="%.0f", key="session")
    pages = a.number_input("Pages per session (0-30)", 0.0, 30.0, step=1.0,
                           format="%.0f", key="pages")
    cart = b.number_input("Cart abandonment % (0-100)", 0.0, 100.0, step=1.0,
                          format="%.0f", key="cart")
    purchases = c.number_input("Total purchases (0-100)", 0.0, 100.0, step=1.0,
                               format="%.0f", key="purchases")
    days = a.number_input("Days since last purchase (0-365)", 0.0, 365.0, step=1.0,
                          format="%.0f", key="days")
    email = b.number_input("Email open rate % (0-100)", 0.0, 100.0, step=1.0,
                           format="%.0f", key="email")
    calls = c.number_input("Customer service calls (0-30)", 0.0, 30.0, step=1.0,
                           format="%.0f", key="calls")

    submitted = st.form_submit_button("Predict churn", type="primary",
                                      use_container_width=True)

if submitted:
    p = predict(age, gender, country, quarter, membership, logins, session, pages,
                cart, purchases, days, email, calls)
    risk = "HIGH risk" if p >= 0.7 else "MEDIUM risk" if p >= 0.4 else "LOW risk"

    st.divider()
    if p >= 0.5:
        st.error(f"**Likely to CHURN** ({risk})")
    else:
        st.success(f"**Likely to STAY** ({risk})")
    st.metric("Churn probability", f"{p:.0%}")
    st.progress(p)

    st.subheader("Suggestions")
    if p < 0.5:
        st.write("No action needed. This customer is likely to stay.")
    else:
        tips = get_suggestions(cart, calls, purchases, pages, session, email, logins, days)
        if tips:
            for problem, action in tips:
                st.markdown(f"- **{problem}** → {action}")
        else:
            st.markdown("- No single warning sign stands out: try a general discount "
                        "or loyalty offer")

st.caption("Model: Gradient Boosting trained on 50,000 e-commerce customers "
           "(test ROC-AUC 0.93). Suggestions are rule-based.")