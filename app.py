"""Streamlit dashboard for Customer Churn Prediction.  Run:  streamlit run app.py"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st

from churn_utils import (CHOICES, HIGH_RISK_THRESHOLD, MEDIUM_RISK_THRESHOLD,
                         find_model_path, load_model, predict_customer, validate_customer)

st.set_page_config(page_title="Customer Churn Predictor", page_icon="📉", layout="wide")


@st.cache_resource
def get_model():
    return load_model(find_model_path())


RECOMMENDATIONS = {
    "High Risk": ["Contact the customer quickly with a personal retention offer.",
                  "Offer a discount or an upgrade to a 1-year or 2-year contract.",
                  "Review service problems (support tickets, outages) for this customer."],
    "Medium Risk": ["Send a satisfaction survey or a loyalty reward.",
                    "Promote add-ons such as Online Security or Tech Support.",
                    "Encourage automatic payment methods."],
    "Low Risk": ["Keep the current service quality.",
                 "Consider a referral or loyalty programme.",
                 "Re-check the customer regularly."],
}

st.title("📉 Customer Churn Prediction Dashboard")
st.write("Predict whether a telecom customer is likely to leave, using a machine learning model "
         "trained on the IBM Telco Customer Churn dataset.")

try:
    model = get_model()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()
except Exception as e:  # e.g. scikit-learn version mismatch
    st.error(f"The model file could not be loaded: {e}")
    st.info("Fix: use the same scikit-learn version that trained the model, or re-run  python run_project.py")
    st.stop()

st.subheader("Customer Information")
c1, c2, c3 = st.columns(3)

with c1:
    st.markdown("**Demographics**")
    gender = st.selectbox("Gender", CHOICES["gender"])
    senior = st.selectbox("Senior Citizen", CHOICES["SeniorCitizen"], index=1)
    partner = st.selectbox("Partner", CHOICES["Partner"], index=1)
    dependents = st.selectbox("Dependents", CHOICES["Dependents"], index=1)
    tenure = st.number_input("Tenure (months)", 0, 72, 12)

with c2:
    st.markdown("**Services**")
    phone = st.selectbox("Phone Service", CHOICES["PhoneService"])
    if phone == "No":
        multiple = "No phone service"
        st.caption("Multiple Lines: No phone service")
    else:
        multiple = st.selectbox("Multiple Lines", ["Yes", "No"], index=1)
    internet = st.selectbox("Internet Service", CHOICES["InternetService"], index=1)
    extras = {}
    for col, label in [("OnlineSecurity", "Online Security"), ("OnlineBackup", "Online Backup"),
                       ("DeviceProtection", "Device Protection"), ("TechSupport", "Tech Support"),
                       ("StreamingTV", "Streaming TV"), ("StreamingMovies", "Streaming Movies")]:
        if internet == "No":
            extras[col] = "No internet service"
        else:
            extras[col] = st.selectbox(label, ["Yes", "No"], index=1)
    if internet == "No":
        st.caption("Internet add-ons set to 'No internet service'.")

with c3:
    st.markdown("**Contract and Billing**")
    contract = st.selectbox("Contract", CHOICES["Contract"])
    paperless = st.selectbox("Paperless Billing", CHOICES["PaperlessBilling"])
    payment = st.selectbox("Payment Method", CHOICES["PaymentMethod"])
    monthly = st.number_input("Monthly Charges", 0.0, 200.0, 70.0, step=0.5)
    total = st.number_input("Total Charges", 0.0, 20000.0, float(monthly * tenure), step=10.0)

customer = {"gender": gender, "SeniorCitizen": senior, "Partner": partner, "Dependents": dependents,
            "tenure": tenure, "PhoneService": phone, "MultipleLines": multiple,
            "InternetService": internet, **extras, "Contract": contract,
            "PaperlessBilling": paperless, "PaymentMethod": payment,
            "MonthlyCharges": monthly, "TotalCharges": total}

if st.button("Predict Churn", type="primary"):
    problems = validate_customer(customer)
    if problems:
        for p in problems:
            st.error(p)
    else:
        if tenure > 0 and monthly == 0:
            st.warning("Monthly charges are 0 for a customer with tenure above 0. Please double-check.")
        try:
            prob, label, risk = predict_customer(model, customer)
        except Exception as e:
            st.error(f"Prediction failed: {e}")
            st.stop()

        st.divider()
        st.subheader("Prediction Result")
        m1, m2, m3 = st.columns(3)
        m1.metric("Prediction", label)
        m2.metric("Churn Probability", f"{prob:.1%}")
        m3.metric("Risk Level", risk)
        st.progress(min(max(prob, 0.0), 1.0))

        color = {"High Risk": "#d9534f", "Medium Risk": "#f0ad4e", "Low Risk": "#4c9f70"}[risk]
        fig, ax = plt.subplots(figsize=(7, 1.6))
        ax.barh(["Churn probability"], [prob * 100], color=color)
        ax.barh(["Churn probability"], [100 - prob * 100], left=[prob * 100], color="#e6e6e6")
        for t in (MEDIUM_RISK_THRESHOLD, HIGH_RISK_THRESHOLD):
            ax.axvline(t * 100, color="black", linestyle="--", linewidth=1)
        ax.set_xlim(0, 100)
        ax.set_xlabel("Probability (%)  |  dashed lines = risk thresholds")
        st.pyplot(fig)
        plt.close(fig)

        st.subheader("Business Recommendation")
        for tip in RECOMMENDATIONS[risk]:
            st.write(f"- {tip}")
        st.caption(f"Risk levels are configurable business rules (High >= {HIGH_RISK_THRESHOLD:.0%}, "
                   f"Medium >= {MEDIUM_RISK_THRESHOLD:.0%}). They show relative risk, not a guaranteed outcome.")
