"""Loan Lenz: a polished loan-readiness dashboard.

Before running, place the original training file at:
data/loan_approval_data.csv
"""

from __future__ import annotations

from html import escape
import json
import logging
import os
from pathlib import Path

import joblib
from openai import OpenAI, OpenAIError
import pandas as pd
import streamlit as st


st.set_page_config(
    page_title="Loan Lenz | Loan readiness",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="collapsed",
)

ROOT = Path(__file__).parent
MODEL_PATH = ROOT / "loan_approval_model.joblib"
METRICS_PATH = ROOT / "metrics.json"
NUMERIC_COLUMNS = [
    "Applicant_Income",
    "Credit_Score",
    "DTI_Ratio",
    "Savings",
    "Collateral_Value",
]
CATEGORICAL_COLUMNS = ["Employment_Status"]
INPUT_COLUMNS = NUMERIC_COLUMNS + CATEGORICAL_COLUMNS
OPENAI_EXPLANATION_MODEL = "gpt-6-luna"
GROK_EXPLANATION_MODEL = "grok-4.3"
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GROQ_EXPLANATION_MODEL = "openai/gpt-oss-120b"
XAI_BASE_URL = "https://api.x.ai/v1"


@st.cache_resource(show_spinner="Loading the approval model…")
def load_model():
    """Load the fitted model and its validation summary."""
    with METRICS_PATH.open(encoding="utf-8") as file:
        metrics = json.load(file)
    return joblib.load(MODEL_PATH), metrics


def explanation_api_key(name: str) -> str:
    """Read a server-side provider key from the environment or Streamlit secrets."""
    if key := os.environ.get(name, "").strip():
        return key
    try:
        return str(st.secrets.get(name, "")).strip()
    except FileNotFoundError:
        return ""


@st.cache_data(max_entries=101, show_spinner=False)
def generate_explanation(score: str, provider: str, _api_key: str) -> str:
    """Generate reusable text for a whole-number score without sending form inputs."""
    instructions = (
        "Explain in two short plain-English sentences what this demo classifier's "
        "estimated loan approval score means. Use only the supplied score. Do not "
        "attribute it to any applicant input or infer eligibility, give advice, "
        "or promise an outcome. State that a lender makes its own decision."
    )
    request: dict = {
        "model": OPENAI_EXPLANATION_MODEL,
        "instructions": instructions,
        "input": f"LoanLens demo model's rounded estimated approval score: {score}.",
        "max_output_tokens": 300,
        "store": False,
    }
    base_url = None
    if provider == "GroqCloud":
        base_url = GROQ_BASE_URL
        request.update(model=GROQ_EXPLANATION_MODEL, reasoning={"effort": "low"}, max_output_tokens=800)
    elif provider == "Grok":
        base_url = XAI_BASE_URL
        request.update(
            model=GROK_EXPLANATION_MODEL,
            input=[
                {"role": "system", "content": request.pop("instructions")},
                {"role": "user", "content": request["input"]},
            ],
            reasoning={"effort": "none"},
        )

    with OpenAI(api_key=_api_key, base_url=base_url, timeout=12, max_retries=0) as client:
        response = client.responses.create(**request)
    explanation = response.output_text.strip()
    if response.status != "completed" or not explanation:
        raise ValueError("The provider did not return a complete explanation.")
    return explanation


def show_score_explanation(probability: float) -> None:
    """Explain the displayed estimate, with a local explanation when AI is unavailable."""
    score = f"{probability:.0%}"
    groq_key = explanation_api_key("GROQ_API_KEY")
    grok_key = explanation_api_key("XAI_API_KEY")
    # Some existing deployments saved their GroqCloud key under the xAI setting.
    if grok_key.startswith("gsk_"):
        groq_key = groq_key or grok_key
        grok_key = ""
    if groq_key:
        provider, api_key = "GroqCloud", groq_key
    elif grok_key:
        provider, api_key = "Grok", grok_key
    else:
        provider, api_key = "OpenAI", explanation_api_key("OPENAI_API_KEY")
    if api_key:
        destination = "xAI" if provider == "Grok" else provider
        st.caption(f"AI explanations send only the rounded estimate to {destination}.")
    if st.button("Explain this estimate", key="explain_loan_lenz"):
        explanation = (
            f"{score} is the approval estimate produced by the LoanLens demo model. "
            "A lender makes its own decision."
        )
        label = "Score explanation"
        if api_key:
            try:
                with st.spinner("Writing an explanation…"):
                    explanation = generate_explanation(score, provider, api_key)
                label = f"AI-generated explanation by {provider}"
            except (OpenAIError, ValueError) as exc:
                logging.getLogger(__name__).warning(
                    "%s explanation failed (%s, HTTP %s)",
                    provider, type(exc).__name__, getattr(exc, "status_code", None),
                )
                label = "Score explanation · AI temporarily unavailable"
        st.session_state["loan_lenz_explanation"] = label, explanation

    if saved := st.session_state.get("loan_lenz_explanation"):
        label, explanation = saved
        st.caption(label)
        st.text(explanation)


def format_currency(value: int | float) -> str:
    """Show inputs as an easy-to-scan whole-number amount."""
    return f"${value:,.0f}"


def build_factor(title: str, detail: str, tone: str) -> str:
    """Return one accessible, compact influence row for the result card."""
    symbols = {"positive": "✓", "watch": "!", "neutral": "•"}
    return (
        f'<div class="factor-card {tone}">'
        f'<span class="factor-symbol" aria-hidden="true">{symbols[tone]}</span>'
        f"<div><strong>{escape(title)}</strong><span>{escape(detail)}</span></div>"
        "</div>"
    )


def build_factors(
    credit_score: int,
    dti_ratio: float,
    savings: int | float,
    collateral: int | float,
) -> str:
    """Summarize the input ranges used by the calculator without promising approval."""
    dti_percent = round(dti_ratio * 100)

    if credit_score >= 700:
        credit_factor = build_factor(
            "Credit profile",
            f"A score of {credit_score} sits in a stronger range for this estimate.",
            "positive",
        )
    elif credit_score >= 650:
        credit_factor = build_factor(
            "Credit profile",
            f"A score of {credit_score} is a mid-range signal in this estimate.",
            "neutral",
        )
    else:
        credit_factor = build_factor(
            "Credit profile",
            f"A score of {credit_score} may weigh on the estimate.",
            "watch",
        )

    if dti_ratio <= 0.36:
        debt_factor = build_factor(
            "Debt load",
            f"Your {dti_percent}% debt-to-income ratio is within the dashboard reference range.",
            "positive",
        )
    elif dti_ratio <= 0.45:
        debt_factor = build_factor(
            "Debt load",
            f"Your {dti_percent}% debt-to-income ratio is worth monitoring.",
            "neutral",
        )
    else:
        debt_factor = build_factor(
            "Debt load",
            f"Your {dti_percent}% debt-to-income ratio is elevated for this estimate.",
            "watch",
        )

    if savings >= 10_000:
        savings_factor = build_factor(
            "Savings buffer",
            f"{format_currency(savings)} provides a stronger financial cushion.",
            "positive",
        )
    else:
        savings_factor = build_factor(
            "Savings buffer",
            f"{format_currency(savings)} is below the dashboard's {format_currency(10_000)} reference point.",
            "watch",
        )

    if collateral >= 20_000:
        collateral_factor = build_factor(
            "Collateral value",
            f"{format_currency(collateral)} is above the calculator's reference range.",
            "positive",
        )
    else:
        collateral_factor = build_factor(
            "Collateral value",
            f"{format_currency(collateral)} is below the calculator's {format_currency(20_000)} reference point.",
            "watch",
        )

    return "".join([credit_factor, debt_factor, savings_factor, collateral_factor])


def render_result(result: dict) -> str:
    """Render the persisted probability assessment inside the outcome panel."""
    probability = float(result["probability"])
    is_positive = probability >= 0.5
    tone = "positive" if is_positive else "review"
    status = "Positive signal" if is_positive else "Needs a closer look"
    description = (
        "This profile clears the model's 50% estimate threshold."
        if is_positive
        else "This profile falls below the model's 50% estimate threshold."
    )
    factors = build_factors(
        int(result["credit_score"]),
        float(result["dti_ratio"]),
        float(result["savings"]),
        float(result["collateral"]),
    )

    return f"""
        <section class="result-card {tone}" aria-label="Approval estimate">
            <div class="result-status"><span class="status-dot" aria-hidden="true"></span>{status}</div>
            <div class="result-overview">
                <div>
                    <p class="result-kicker">Estimated approval probability</p>
                    <h3>{status}</h3>
                    <p class="result-description">{description}</p>
                </div>
                <div class="score-ring" style="--score: {probability:.1%}">
                    <div class="score-ring-center">
                        <strong>{probability:.0%}</strong>
                        <span>estimate</span>
                    </div>
                </div>
            </div>
            <div class="confidence-track" aria-label="Estimated approval probability {probability:.0%}">
                <span style="width: {probability:.1%}"></span>
            </div>
            <p class="factor-heading">Input reference ranges</p>
            <div class="factor-list">{factors}</div>
        </section>
    """


st.markdown(
    """
    <style>
        :root {
            --ink: #e9eff7;
            --muted: #98a6ba;
            --line: #232c38;
            --blue: #4d9dff;
            --blue-deep: #93c5fd;
            --teal: #2fd6c3;
            --canvas: #000000;
            --card: #0c1117;
        }

        .stApp {
            background:
                radial-gradient(circle at 95% -5%, rgba(51, 133, 235, 0.2), transparent 28rem),
                radial-gradient(circle at 5% 32%, rgba(19, 161, 145, 0.13), transparent 26rem),
                var(--canvas);
            color: var(--ink);
        }

        [data-testid="stHeader"] { background: transparent; }
        [data-testid="stToolbar"] { right: 1.25rem; }
        .block-container { max-width: 1180px; padding-top: 1.25rem; padding-bottom: 3rem; }

        .hero {
            overflow: hidden;
            position: relative;
            padding: 1.7rem 2rem 1.35rem;
            border: 1px solid rgba(125, 211, 235, 0.16);
            border-radius: 28px;
            color: #f8fbff;
            background:
                radial-gradient(circle at 80% 8%, rgba(80, 197, 231, 0.26), transparent 24rem),
                linear-gradient(122deg, #08152c 0%, #0c2f5c 53%, #0d5a60 135%);
            box-shadow: 0 22px 48px rgba(0, 0, 0, 0.55);
            margin-bottom: 1.7rem;
        }

        .brand-lockup { display: flex; align-items: center; gap: 0.7rem; font-weight: 760; letter-spacing: -0.03em; }
        .brand-mark {
            display: grid;
            place-items: center;
            width: 2.15rem;
            height: 2.15rem;
            border-radius: 0.72rem;
            color: #0b345b;
            background: linear-gradient(135deg, #ffffff 0%, #bdebf0 100%);
            font-size: 0.78rem;
            font-weight: 900;
            letter-spacing: -0.12em;
        }
        .brand-name { font-size: 1.03rem; }
        .hero-grid { display: grid; grid-template-columns: minmax(0, 1fr) 230px; gap: 2rem; align-items: end; margin-top: 2.4rem; }
        .hero-eyebrow, .panel-kicker, .form-section-label, .result-kicker {
            margin: 0;
            font-size: 0.72rem;
            font-weight: 800;
            letter-spacing: 0.11em;
            text-transform: uppercase;
        }
        .hero-eyebrow { color: #a7ebeb; }
        .hero h1 { max-width: 700px; margin: 0.55rem 0 0.65rem; color: #ffffff; font-size: clamp(2rem, 4vw, 3.3rem); letter-spacing: -0.055em; line-height: 1.03; }
        .hero-copy { max-width: 620px; margin: 0; color: rgba(245, 250, 255, 0.82); font-size: 1.02rem; line-height: 1.65; }
        .hero-proof {
            padding: 1.1rem 1.15rem;
            border: 1px solid rgba(211, 244, 255, 0.22);
            border-radius: 18px;
            background: rgba(7, 26, 57, 0.25);
            backdrop-filter: blur(10px);
        }
        .hero-proof-label { display: block; color: #b8f4ed; font-size: 0.72rem; font-weight: 750; letter-spacing: 0.09em; text-transform: uppercase; }
        .hero-proof strong { display: block; margin: 0.2rem 0 0.15rem; color: #fff; font-size: 2rem; letter-spacing: -0.06em; }
        .hero-proof span { color: rgba(245, 250, 255, 0.8); font-size: 0.82rem; }
        .hero-footer { display: flex; flex-wrap: wrap; gap: 0.65rem 1.25rem; margin-top: 1.65rem; color: rgba(245, 250, 255, 0.74); font-size: 0.78rem; }
        .hero-footer span::before { content: "•"; margin-right: 0.45rem; color: #7ce3d7; }

        .section-intro { min-height: 4.6rem; margin: 0.15rem 0 0.85rem; }
        .panel-kicker { color: var(--teal); }
        .section-intro h2 { margin: 0.25rem 0 0.3rem; color: var(--ink); font-size: 1.42rem; letter-spacing: -0.035em; }
        .section-intro p { margin: 0; color: var(--muted); font-size: 0.91rem; line-height: 1.5; }

        [data-testid="stVerticalBlockBorderWrapper"] {
            border: 1px solid var(--line) !important;
            border-radius: 22px !important;
            background: var(--card);
            box-shadow: 0 12px 30px rgba(0, 0, 0, 0.45);
        }
        [data-testid="stVerticalBlockBorderWrapper"] > div { padding: 0.15rem; }
        [data-testid="stForm"] { border: 0 !important; padding: 0 !important; }

        .form-section-label { padding-top: 0.55rem; color: #c4d2e4; }
        .form-section-label + div { margin-top: 0.45rem; }
        .form-helper { margin: 0.4rem 0 1.1rem; color: var(--muted); font-size: 0.82rem; }
        [data-testid="stWidgetLabel"] p { color: #b3c2d6 !important; font-size: 0.87rem !important; font-weight: 650 !important; }
        [data-testid="stNumberInput"] input,
        [data-testid="stSelectbox"] [data-baseweb="select"] > div {
            min-height: 2.75rem;
            border-color: #2a3441 !important;
            border-radius: 10px !important;
            background: #080c11 !important;
            color: var(--ink) !important;
        }
        [data-testid="stNumberInput"] input:focus,
        [data-testid="stSelectbox"] [data-baseweb="select"] > div:focus-within {
            border-color: var(--blue) !important;
            box-shadow: 0 0 0 3px rgba(77, 157, 255, 0.28) !important;
        }
        [data-testid="stSlider"] [data-testid="stTickBarMin"],
        [data-testid="stSlider"] [data-testid="stTickBarMax"] { color: var(--muted); }
        [data-testid="stFormSubmitButton"] { margin-top: 0.65rem; }
        [data-testid="stFormSubmitButton"] > button {
            min-height: 3.15rem;
            border: 0;
            border-radius: 12px;
            background: linear-gradient(100deg, #1f7ae0 0%, #0f9d95 125%);
            color: #ffffff;
            font-size: 0.98rem;
            font-weight: 750;
            box-shadow: 0 9px 22px rgba(31, 122, 224, 0.32);
        }
        [data-testid="stFormSubmitButton"] > button:hover { background: linear-gradient(100deg, #338ced 0%, #14b0a6 125%); color: #ffffff; }
        [data-testid="stFormSubmitButton"] > button:focus-visible { outline: 3px solid rgba(77, 157, 255, 0.5); outline-offset: 3px; }

        .privacy-note {
            display: flex;
            gap: 0.55rem;
            align-items: flex-start;
            margin-top: 0.9rem;
            color: var(--muted);
            font-size: 0.8rem;
            line-height: 1.45;
        }
        .privacy-note strong { color: #cbd7e6; }
        .privacy-icon { color: var(--teal); font-weight: 800; }

        .empty-result { padding: 0.6rem 0.1rem 0.2rem; }
        .empty-orb {
            display: grid;
            place-items: center;
            width: 8.8rem;
            height: 8.8rem;
            margin: 0.55rem auto 1.25rem;
            border: 1px dashed #2c3846;
            border-radius: 50%;
            color: #8b9cb3;
            background: radial-gradient(circle, #0f151d 34%, #121a24 35%, #121a24 57%, transparent 58%);
            font-size: 1.75rem;
            font-weight: 760;
        }
        .empty-result h3 { margin: 0 0 0.45rem; color: var(--ink); font-size: 1.18rem; letter-spacing: -0.03em; text-align: center; }
        .empty-result p { max-width: 290px; margin: 0 auto; color: var(--muted); font-size: 0.88rem; line-height: 1.55; text-align: center; }
        .empty-steps { display: grid; gap: 0.58rem; margin-top: 1.45rem; }
        .empty-step { display: flex; align-items: center; gap: 0.68rem; color: #a7b5c8; font-size: 0.84rem; }
        .step-number { display: grid; place-items: center; flex: 0 0 auto; width: 1.45rem; height: 1.45rem; border-radius: 50%; color: var(--blue-deep); background: rgba(77, 157, 255, 0.16); font-size: 0.72rem; font-weight: 800; }

        .result-card { --score-color: #2fd6a0; }
        .result-card.review { --score-color: #f2a95c; }
        .result-status { display: inline-flex; align-items: center; gap: 0.38rem; color: #6fe3b8; font-size: 0.75rem; font-weight: 780; letter-spacing: 0.05em; text-transform: uppercase; }
        .review .result-status { color: #f7bd80; }
        .status-dot { width: 0.52rem; height: 0.52rem; border-radius: 50%; background: var(--score-color); }
        .result-overview { display: grid; grid-template-columns: minmax(0, 1fr) 132px; gap: 1rem; align-items: center; margin: 0.7rem 0 1rem; }
        .result-kicker { color: #8fb3ab; }
        .review .result-kicker { color: #c4a882; }
        .result-overview h3 { margin: 0.28rem 0 0.42rem; color: var(--ink); font-size: 1.35rem; letter-spacing: -0.04em; }
        .result-description { margin: 0; color: var(--muted); font-size: 0.86rem; line-height: 1.5; }
        .score-ring {
            position: relative;
            display: grid;
            place-items: center;
            width: 8.25rem;
            height: 8.25rem;
            justify-self: end;
            border-radius: 50%;
            background: conic-gradient(var(--score-color) var(--score), #1b2430 0);
        }
        .score-ring::after { content: ""; position: absolute; inset: 0.68rem; border-radius: 50%; background: var(--card); }
        .score-ring-center { position: relative; z-index: 1; text-align: center; }
        .score-ring-center strong { display: block; color: var(--ink); font-size: 1.75rem; letter-spacing: -0.07em; }
        .score-ring-center span { color: var(--muted); font-size: 0.67rem; font-weight: 650; letter-spacing: 0.04em; text-transform: uppercase; }
        .confidence-track { overflow: hidden; height: 0.4rem; border-radius: 999px; background: #1b2430; }
        .confidence-track span { display: block; height: 100%; border-radius: inherit; background: var(--score-color); }
        .factor-heading { margin: 1.2rem 0 0.2rem; color: #a9b8cc; font-size: 0.78rem; font-weight: 780; letter-spacing: 0.08em; text-transform: uppercase; }
        .factor-list { display: grid; }
        .factor-card { display: grid; grid-template-columns: 1.5rem minmax(0, 1fr); gap: 0.55rem; padding: 0.75rem 0; border-bottom: 1px solid #1d2632; }
        .factor-card:last-child { border-bottom: 0; padding-bottom: 0.2rem; }
        .factor-symbol { display: grid; place-items: center; width: 1.36rem; height: 1.36rem; margin-top: 0.06rem; border-radius: 50%; color: #57e0b4; background: rgba(47, 214, 160, 0.15); font-size: 0.75rem; font-weight: 850; }
        .factor-card.watch .factor-symbol { color: #f7b878; background: rgba(242, 169, 92, 0.16); }
        .factor-card.neutral .factor-symbol { color: #9db8d4; background: rgba(157, 184, 212, 0.14); }
        .factor-card strong { display: block; color: #dbe5f0; font-size: 0.84rem; }
        .factor-card span:last-child { display: block; margin-top: 0.1rem; color: var(--muted); font-size: 0.78rem; line-height: 1.42; }

        [data-testid="stExpander"] { margin-top: 0.8rem; border: 1px solid var(--line); border-radius: 14px; background: rgba(255, 255, 255, 0.03); }
        [data-testid="stExpander"] summary { color: #b3c2d6; font-size: 0.88rem; font-weight: 650; }
        [data-testid="stCaptionContainer"] { color: var(--muted); }

        @media (max-width: 740px) {
            .block-container { padding-top: 0.7rem; padding-left: 1rem; padding-right: 1rem; }
            .hero { padding: 1.35rem 1.2rem 1.15rem; border-radius: 22px; }
            .hero-grid { grid-template-columns: 1fr; gap: 1.35rem; margin-top: 1.8rem; }
            .hero-proof { max-width: 210px; }
            .hero-footer { margin-top: 1.25rem; }
            .section-intro { min-height: 0; margin-top: 0.9rem; }
            .result-overview { grid-template-columns: minmax(0, 1fr) 105px; }
            .score-ring { width: 6.6rem; height: 6.6rem; }
            .score-ring::after { inset: 0.55rem; }
            .score-ring-center strong { font-size: 1.42rem; }
        }
    </style>
    """,
    unsafe_allow_html=True,
)

if not MODEL_PATH.exists() or not METRICS_PATH.exists():
    st.error("App setup is incomplete: the trained model files are missing.")
    st.code("python train_model.py", language=None)
    st.stop()

try:
    model, metrics = load_model()
except (OSError, ValueError) as error:
    st.error(f"The trained model cannot be loaded: {error}")
    st.stop()

st.markdown(
    f"""
    <section class="hero">
        <div class="brand-lockup"><span class="brand-mark">LL</span><span class="brand-name">Loan Lenz</span></div>
        <div class="hero-grid">
            <div>
                <p class="hero-eyebrow">Loan readiness, clarified</p>
                <h1>Bring more confidence to your next application.</h1>
                <p class="hero-copy">Use a focused financial snapshot to understand how this model reads your approval likelihood before you apply.</p>
            </div>
            <aside class="hero-proof" aria-label="Model validation accuracy">
                <span class="hero-proof-label">Validated model</span>
                <strong>{metrics['validation_accuracy']:.0%}</strong>
                <span>accuracy on held-out records</span>
            </aside>
        </div>
        <div class="hero-footer">
            <span>Six-model ensemble</span>
            <span>{metrics['training_records']:,} training profiles</span>
            <span>Educational estimate</span>
        </div>
    </section>
    """,
    unsafe_allow_html=True,
)

form_column, result_column = st.columns([1.18, 0.82], gap="large")

with form_column:
    st.markdown(
        """
        <section class="section-intro">
            <p class="panel-kicker">Build your profile</p>
            <h2>A few details, one clear snapshot.</h2>
            <p>Use the same currency for every monetary value. Your details stay in this browser session.</p>
        </section>
        """,
        unsafe_allow_html=True,
    )
    with st.container(border=True):
        with st.form("loan_lenz_profile"):
            st.markdown("<p class='form-section-label'>Income & assets</p>", unsafe_allow_html=True)
            st.markdown("<p class='form-helper'>Add monthly income and current asset values.</p>", unsafe_allow_html=True)
            income_column, savings_column = st.columns(2, gap="medium")
            with income_column:
                income = st.number_input(
                    "Monthly income",
                    min_value=0,
                    value=10_548,
                    step=500,
                    help="Income before deductions. Use the same currency as the other amounts.",
                )
            with savings_column:
                savings = st.number_input(
                    "Savings",
                    min_value=0,
                    value=9_880,
                    step=500,
                    help="Available savings, using the same currency as monthly income.",
                )
            collateral = st.number_input(
                "Collateral value",
                min_value=0,
                value=24_321,
                step=500,
                help="Current value of assets offered as collateral, if applicable.",
            )

            st.markdown("<p class='form-section-label'>Credit & debt</p>", unsafe_allow_html=True)
            score_column, debt_column = st.columns(2, gap="medium")
            with score_column:
                credit_score = st.slider(
                    "Credit score",
                    min_value=300,
                    max_value=850,
                    value=678,
                    help="Use the score from your most recent credit report.",
                )
            with debt_column:
                dti_percent = st.slider(
                    "Debt-to-income ratio",
                    min_value=0,
                    max_value=100,
                    value=34,
                    step=1,
                    format="%d%%",
                    help="Monthly debt payments divided by monthly income.",
                )
                st.caption(f"{dti_percent}% of monthly income is allocated to debt payments.")

            st.markdown("<p class='form-section-label'>Employment</p>", unsafe_allow_html=True)
            employment = st.selectbox(
                "Employment status",
                ["Salaried", "Self-employed", "Contract", "Unemployed"],
                help="Choose the status that best reflects your current work arrangement.",
            )
            submitted = st.form_submit_button("See my approval estimate", type="primary", use_container_width=True)

    st.markdown(
        """
        <div class="privacy-note">
            <span class="privacy-icon" aria-hidden="true">✦</span>
            <span><strong>Private by design.</strong> This demo uses the profile you enter to calculate an estimate; it does not create a lending application.</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

if submitted:
    st.session_state.pop("loan_lenz_explanation", None)
    dti_ratio = dti_percent / 100
    applicant = pd.DataFrame(
        [
            {
                "Applicant_Income": income,
                "Credit_Score": credit_score,
                "DTI_Ratio": dti_ratio,
                "Savings": savings,
                "Collateral_Value": collateral,
                "Employment_Status": employment,
            }
        ],
        columns=INPUT_COLUMNS,
    )
    approval_probability = float(model.predict_proba(applicant)[0, 1])
    st.session_state["loan_lenz_result"] = {
        "probability": approval_probability,
        "credit_score": credit_score,
        "dti_ratio": dti_ratio,
        "savings": savings,
        "collateral": collateral,
    }

with result_column:
    st.markdown(
        """
        <section class="section-intro">
            <p class="panel-kicker">Decision snapshot</p>
            <h2>Your estimate, in context.</h2>
            <p>A probability is a signal to explore, not a lending decision.</p>
        </section>
        """,
        unsafe_allow_html=True,
    )
    with st.container(border=True):
        if result := st.session_state.get("loan_lenz_result"):
            st.markdown(render_result(result), unsafe_allow_html=True)
            show_score_explanation(float(result["probability"]))
        else:
            st.markdown(
                """
                <section class="empty-result" aria-label="No estimate yet">
                    <div class="empty-orb" aria-hidden="true">?</div>
                    <h3>Your estimate will appear here.</h3>
                    <p>Complete the profile on the left, then run an assessment to see a clear, model-based signal.</p>
                    <div class="empty-steps" aria-label="How to get an estimate">
                        <div class="empty-step"><span class="step-number">1</span><span>Add your current financial snapshot.</span></div>
                        <div class="empty-step"><span class="step-number">2</span><span>Review the score and input reference ranges.</span></div>
                    </div>
                </section>
                """,
                unsafe_allow_html=True,
            )

    with st.expander("How this estimate works"):
        st.write(
            f"Loan Lenz combines six classification models trained on {metrics['training_records']:,} cleaned loan records. "
            f"On {metrics['validation_records']:,} held-out records, it achieved {metrics['validation_accuracy']:.1%} accuracy."
        )
        st.caption(
            "The calculator considers income, credit score, debt-to-income ratio, savings, collateral value, and employment status. "
            "It cannot account for lender policies, requested loan terms, identity verification, or a full credit history."
        )

st.caption(
    "For educational and demonstration use only. Lending decisions should include compliant human review and additional risk checks."
)
