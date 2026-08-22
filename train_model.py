"""Clean the loan data and create the model used by the Streamlit app.

Run with: python train_model.py
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


ROOT = Path(__file__).parent
RAW_DATA = ROOT / "data" / "loan_approval_data.csv"
CLEAN_DATA = ROOT / "data" / "loan_approval_cleaned.csv"
MODEL_FILE = ROOT / "loan_approval_model.joblib"
METRICS_FILE = ROOT / "metrics.json"

NUMERIC_COLUMNS = ["Applicant_Income", "Credit_Score", "DTI_Ratio", "Savings", "Collateral_Value"]
CATEGORICAL_COLUMNS = ["Employment_Status"]
FEATURES = NUMERIC_COLUMNS + CATEGORICAL_COLUMNS
TARGET = "Loan_Approved"


def clean_data(data: pd.DataFrame) -> pd.DataFrame:
    """Drop unknown labels and fill input gaps with robust column statistics."""
    required = set(FEATURES + [TARGET])
    missing = required - set(data.columns)
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(sorted(missing)))

    cleaned = data.copy()
    cleaned[TARGET] = cleaned[TARGET].astype("string").str.strip().str.lower()
    cleaned = cleaned[cleaned[TARGET].isin(["yes", "no"])].copy()

    for column in cleaned.select_dtypes(include="number").columns:
        cleaned[column] = cleaned[column].fillna(cleaned[column].median())
    for column in cleaned.select_dtypes(include=["object", "string"]).columns:
        if column != TARGET:
            cleaned[column] = cleaned[column].fillna(cleaned[column].mode().iloc[0])

    return cleaned


def make_model() -> Pipeline:
    preprocess = ColumnTransformer([
        ("numeric", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), NUMERIC_COLUMNS),
        ("employment", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore")),
        ]), CATEGORICAL_COLUMNS),
    ])
    voting_model = VotingClassifier(
        estimators=[
            ("logistic", LogisticRegression(C=10, max_iter=1000)),
            ("tree", DecisionTreeClassifier(max_depth=5, min_samples_split=10, random_state=42)),
            ("svm", SVC(C=10, kernel="rbf", probability=True, random_state=42)),
            ("bayes", GaussianNB()),
            ("knn", KNeighborsClassifier(n_neighbors=5)),
            ("forest", RandomForestClassifier(n_estimators=50, max_depth=10, random_state=42)),
        ],
        voting="soft",
    )
    return Pipeline([("preprocess", preprocess), ("model", voting_model)])


def main() -> None:
    raw_data = pd.read_csv(RAW_DATA)
    cleaned = clean_data(raw_data)
    cleaned.to_csv(CLEAN_DATA, index=False)

    X = cleaned[FEATURES]
    y = cleaned[TARGET].map({"no": 0, "yes": 1})
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = make_model()
    model.fit(X_train, y_train)
    prediction = model.predict(X_test)
    metrics = {
        "training_records": int(len(X_train)),
        "validation_records": int(len(X_test)),
        "validation_accuracy": round(float(accuracy_score(y_test, prediction)), 4),
        "precision": round(float(precision_score(y_test, prediction)), 4),
        "recall": round(float(recall_score(y_test, prediction)), 4),
        "f1_score": round(float(f1_score(y_test, prediction)), 4),
        "features": FEATURES,
    }

    model.fit(X, y)  # Final model uses every cleaned labelled record.
    joblib.dump(model, MODEL_FILE)
    METRICS_FILE.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"Cleaned {len(raw_data):,} rows to {len(cleaned):,} labelled records.")
    print(f"Validation accuracy: {metrics['validation_accuracy']:.1%}")
    print(f"Saved model to: {MODEL_FILE}")


if __name__ == "__main__":
    main()
