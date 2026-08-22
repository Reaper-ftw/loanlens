"""LoanLens: a focused loan approval probability calculator.

Before running, place the original training file at:
data/loan_approval_data.csv
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


st.set_page_config(page_title="LoanLens | Approval Calculator", page_icon="✦", layout="wide")

MODEL_PATH = Path(__file__).parent / "loan_approval_model.joblib"
METRICS_PATH = Path(__file__).parent / "metrics.json"
NUMERIC_COLUMNS = ["Applicant_Income", "Credit_Score", "DTI_Ratio", "Savings", "Collateral_Value"]
CATEGORICAL_COLUMNS = ["Employment_Status"]
INPUT_COLUMNS = NUMERIC_COLUMNS + CATEGORICAL_COLUMNS


@st.cache_resource(show_spinner="Loading the trained approval model…")
def load_model():
    """Load the cleaned-data model built by train_model.py."""
    with METRICS_PATH.open(encoding="utf-8") as file:
        metrics = json.load(file)
    return joblib.load(MODEL_PATH), metrics


def factor(label: str, positive: bool) -> str:
    tone = "positive" if positive else "watch"
    symbol = "✓" if positive else "!"
    return f"<div class='factor {tone}'><b>{symbol}</b>{label}</div>"


st.markdown("""<style>
    .stApp { background: #000000; color: #f8fafc; }
    .block-container { max-width: 1120px; padding-top: 2.6rem; }
    .hero { background: radial-gradient(circle at 82% 18%, #236b69 0, #103f46 25%, #080b10 70%); color:#fff; padding: 2.8rem 3rem; border:1px solid #26323d; border-radius:26px; margin-bottom:1.5rem; }
    .eyebrow { color:#b9f3e8; text-transform:uppercase; letter-spacing:.14em; font-size:.74rem; font-weight:800; }
    .hero h1 { margin:.35rem 0 .5rem; font-size:2.65rem; line-height:1; } .hero p { opacity:.9; font-size:1.05rem; margin:0; max-width:600px; }
    .panel { background:#101317; border:1px solid #27303a; border-radius:20px; padding:1.45rem; box-shadow:0 8px 28px rgba(0,0,0,.35); }
    .panel h2 { color:#f8fafc; font-size:1.25rem; margin:0 0 .3rem; } .panel p { color:#aab5c1; margin:0 0 1.1rem; }
    .stButton > button { background:#0f766e; color:#fff; border:0; border-radius:10px; min-height:48px; font-weight:700; font-size:1rem; }
    .stButton > button:hover { background:#115e59; color:#fff; }
    .result { color:#eefcf7; border-radius:18px; padding:1.6rem; margin-top:1.1rem; background:#0c2522; border:1px solid #216b5c; }
    .result.review { color:#fff4ef; background:#2b1713; border-color:#864638; }
    .score { font-size:3.4rem; line-height:1; font-weight:800; color:#57d9bd; margin:.55rem 0; }
    .review .score { color:#ffad79; } .factor { padding:.55rem .25rem; border-bottom:1px solid #2a343d; } .factor b { display:inline-block; width:25px; } .positive b { color:#57d9bd; } .watch b { color:#ffad79; }
    [data-testid="stNumberInput"] input { color:#f8fafc; background:#181d23; border-color:#39424e; border-radius:9px; }
    [data-testid="stSelectbox"] div[data-baseweb="select"] > div { color:#f8fafc; background:#181d23; border-color:#39424e; border-radius:9px; }
    label, [data-testid="stMetricLabel"], [data-testid="stMetricValue"], .stCaption { color:#dbe4ee !important; }
</style>""", unsafe_allow_html=True)

st.markdown("""<section class='hero'><div class='eyebrow'>Loan decision support</div><h1>Know your approval likelihood.</h1><p>Enter a few key financial details for a model-based estimate of the probability of loan approval.</p></section>""", unsafe_allow_html=True)

if not MODEL_PATH.exists() or not METRICS_PATH.exists():
    st.error("App setup incomplete: the trained model files are missing.")
    st.code("python train_model.py", language=None)
    st.stop()

try:
    model, metrics = load_model()
except (OSError, ValueError) as error:
    st.error(f"The trained model cannot be loaded: {error}")
    st.stop()

form_column, result_column = st.columns([1.18, 0.82], gap="large")

with form_column:
    st.markdown("<div class='panel'><h2>Your financial profile</h2><p>Use monthly income figures and the current value of your assets.</p>", unsafe_allow_html=True)
    income = st.number_input("Monthly income", min_value=0, value=10548, step=500, help="Applicant income before deductions.")
    credit_score = st.slider("Credit score", min_value=300, max_value=850, value=678)
    dti = st.slider("Debt-to-income ratio", min_value=0.0, max_value=1.0, value=0.34, step=0.01, format="%.2f", help="Monthly debt payments divided by monthly income.")
    savings = st.number_input("Savings", min_value=0, value=9880, step=500)
    collateral = st.number_input("Collateral value", min_value=0, value=24321, step=500)
    employment = st.selectbox("Employment status", ["Salaried", "Self-employed", "Contract", "Unemployed"])
    submitted = st.button("Calculate approval chance", type="primary", use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

with result_column:
    st.markdown("<div class='panel'><h2>About this estimate</h2><p>The calculator uses a six-model voting ensemble trained on cleaned loan records. It is an informational estimate, not a lending decision.</p>", unsafe_allow_html=True)
    st.metric("Validation accuracy", f"{metrics['validation_accuracy']:.0%}", help="Accuracy on a 20% held-out portion of the cleaned training data.")
    st.markdown("</div>", unsafe_allow_html=True)

if submitted:
    applicant = pd.DataFrame([{
        "Applicant_Income": income,
        "Credit_Score": credit_score,
        "DTI_Ratio": dti,
        "Savings": savings,
        "Collateral_Value": collateral,
        "Employment_Status": employment,
    }])
    approval_probability = float(model.predict_proba(applicant)[0, 1])
    likely = approval_probability >= 0.5
    title = "Likely to be approved" if likely else "May need further review"
    detail = "The profile is above the model's approval threshold." if likely else "The profile is below the model's approval threshold."
    result_class = "" if likely else " review"
    factors = "".join([
        factor("Credit score is in a stronger range" if credit_score >= 680 else "Credit score may limit approval", credit_score >= 680),
        factor("Debt burden is manageable" if dti <= 0.36 else "Debt-to-income ratio is elevated", dti <= 0.36),
        factor("Savings provide an additional cushion" if savings >= 10000 else "Lower savings may reduce resilience", savings >= 10000),
        factor("Collateral covers the requested security benchmark" if collateral >= 20000 else "Collateral is below the typical benchmark", collateral >= 20000),
    ])
    st.markdown(f"""<div class='result{result_class}'><div class='eyebrow' style='color:#177a61'>Estimated approval probability</div><div class='score'>{approval_probability:.0%}</div><h2>{title}</h2><p>{detail}</p>{factors}</div>""", unsafe_allow_html=True)
    st.progress(approval_probability, text=f"Model confidence: {approval_probability:.1%}")

st.caption("For demonstration and educational use only. Lending decisions should include compliant human review and additional risk checks.")
