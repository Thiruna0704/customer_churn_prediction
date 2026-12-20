"""Shared settings and helper functions used by every script in the project."""
from pathlib import Path

import joblib
import pandas as pd

# ---------- Paths (pathlib works the same on Windows, Mac and Linux) ----------
PROJECT_DIR = Path(__file__).resolve().parent
RAW_PATH = PROJECT_DIR / "data" / "raw" / "Telco-Customer-Churn.csv"
CLEAN_PATH = PROJECT_DIR / "data" / "processed" / "telco_churn_cleaned.csv"
MODEL_PATH = PROJECT_DIR / "models" / "customer_churn_best_model.pkl"
OUTPUT_DIR = PROJECT_DIR / "outputs"

DATA_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)

# ---------- Features (must match the training data exactly) ----------
NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_FEATURES = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod",
]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "Churn"

YES_NO = ["Yes", "No"]
YES_NO_NOINT = ["Yes", "No", "No internet service"]
CHOICES = {
    "gender": ["Female", "Male"],
    "SeniorCitizen": YES_NO,
    "Partner": YES_NO,
    "Dependents": YES_NO,
    "PhoneService": YES_NO,
    "MultipleLines": ["Yes", "No", "No phone service"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": YES_NO_NOINT,
    "OnlineBackup": YES_NO_NOINT,
    "DeviceProtection": YES_NO_NOINT,
    "TechSupport": YES_NO_NOINT,
    "StreamingTV": YES_NO_NOINT,
    "StreamingMovies": YES_NO_NOINT,
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": YES_NO,
    "PaymentMethod": [
        "Electronic check", "Mailed check",
        "Bank transfer (automatic)", "Credit card (automatic)",
    ],
}

# ---------- Risk thresholds: configurable BUSINESS RULES, not guarantees ----------
HIGH_RISK_THRESHOLD = 0.60    # probability >= 60%  -> High Risk
MEDIUM_RISK_THRESHOLD = 0.30  # probability >= 30%  -> Medium Risk


def risk_category(probability: float) -> str:
    if probability >= HIGH_RISK_THRESHOLD:
        return "High Risk"
    if probability >= MEDIUM_RISK_THRESHOLD:
        return "Medium Risk"
    return "Low Risk"


def validate_customer(customer: dict) -> list:
    """Return a list of problems. An empty list means the input is valid."""
    errors = []
    missing = [c for c in FEATURE_COLUMNS if c not in customer]
    if missing:
        return [f"Missing fields: {missing}"]

    ranges = {"tenure": (0, 72), "MonthlyCharges": (0, 200), "TotalCharges": (0, 20000)}
    for col, (low, high) in ranges.items():
        try:
            value = float(customer[col])
        except (TypeError, ValueError):
            errors.append(f"{col} must be a number.")
            continue
        if value != value or not (low <= value <= high):  # value != value catches NaN
            errors.append(f"{col} must be between {low} and {high}.")

    for col, allowed in CHOICES.items():
        if customer[col] not in allowed:
            errors.append(f"{col} must be one of {allowed}.")
    return errors


def find_model_path() -> Path:
    """Look for the model in models/ first, then in the project root."""
    for p in (MODEL_PATH, PROJECT_DIR / "customer_churn_best_model.pkl"):
        if p.exists():
            return p
    raise FileNotFoundError(
        "Model file 'customer_churn_best_model.pkl' not found. "
        "Run  python run_project.py  first (or copy the file into the 'models' folder)."
    )


def load_model(path=None):
    return joblib.load(path or find_model_path())


def predict_customer(model, customer: dict):
    """Return (churn_probability, predicted_label, risk_level) for one customer."""
    errors = validate_customer(customer)
    if errors:
        raise ValueError(" | ".join(errors))
    row = pd.DataFrame([customer])[FEATURE_COLUMNS]
    for col in NUMERIC_FEATURES:
        row[col] = row[col].astype(float)
    prob = float(model.predict_proba(row)[0, 1])
    label = "Churn" if prob >= 0.5 else "No Churn"
    return prob, label, risk_category(prob)
