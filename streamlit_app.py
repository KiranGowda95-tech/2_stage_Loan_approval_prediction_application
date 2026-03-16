import streamlit as st
import yaml

from app.loader import load_model
from app.utils import build_applicant_from_dict
from app.predict import two_stage_predict

with open("config.yaml") as f:
    config = yaml.safe_load(f)

st.set_page_config(page_title="Loan Approval", layout="centered")

st.title("Loan Approval - Two stage predictor")

cls, reg = load_model(config)

st.sidebar.header("Model info")
try:
    st.sidebar.write("Classifier expects: ", list(cls.feature_names_in_))
except Exception:
    st.sidebar.write("Classifier feature names unavailable")

st.header("Applicant Details")

# SAFE DEFAULT HANDLING
default = config.get('ui', {}).get('default_inputs', {}) or {}

cols = st.columns(2)

with cols[0]:
    no_of_dependents = st.number_input(
        "No of dependents",
        value=int(default.get('no_of_dependents', 1))
    )

    education = st.selectbox(
        "Education",
        options=["Graduate", "Not Graduate"],
        index=0 if default.get('education', "Graduate") == "Graduate" else 1
    )

    self_employed = st.selectbox(
        "Self Employed",
        options=["Yes", "No"],
        index=0 if default.get('self_employed', "No") == "Yes" else 1
    )

    income_annum = st.number_input(
        "Annual income",
        value=float(default.get('income_annum', 1200000))
    )

    loan_amount = st.number_input(
        "Loan Amount requested",
        value=float(default.get('loan_amount', 300000))
    )

with cols[1]:
    loan_term = st.number_input(
        "Loan Term (Years)",
        value=int(default.get('loan_term', 12))
    )

    cibil_score = st.number_input(
        "CIBIL Score",
        value=int(default.get('cibil_score', 750))
    )

    residential_assets_value = st.number_input(
        "Residential assets",
        value=float(default.get('residential_assets_value', 2000000))
    )

    commercial_assets_value = st.number_input(
        "Commercial assets",
        value=float(default.get('commercial_assets_value', 2000000))
    )

    luxury_assets_value = st.number_input(
        "Luxury assets",
        value=float(default.get('luxury_assets_value', 0))
    )

    bank_asset_value = st.number_input(
        "Bank assets",
        value=float(default.get('bank_asset_value', 55000))
    )


applicant = {
    'no_of_dependents': no_of_dependents,
    'education': education,
    'self_employed': self_employed,
    'income_annum': income_annum,
    'loan_amount': loan_amount,
    'loan_term': loan_term,
    'cibil_score': cibil_score,
    'residential_assets_value': residential_assets_value,
    'commercial_assets_value': commercial_assets_value,
    'luxury_assets_value': luxury_assets_value,
    'bank_asset_value': bank_asset_value,
}

if st.button("Predict"):
    try:
        expected_cols = list(cls.feature_names_in_)
        applicant_df = build_applicant_from_dict(applicant, expected_cols)

        results = two_stage_predict(cls, reg, applicant_df)
        res = results[0]

        st.write("Approval probability : {:2%}".format(res['approved_prob']))

        if res["approved"] == 1:
            st.success("✅ Approved")
            st.write(f"Predicted Loan Amount (or interest): {res['reg_pred']:.2f}")
        else:
            st.error("❌ REJECTED")

    except Exception as e:
        st.error(f"Prediction failed: {e}")