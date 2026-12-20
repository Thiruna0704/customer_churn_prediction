venv\Scripts\activate"""Phase 8 tests.  Run:  python test_project.py   (after python run_project.py)"""
import copy
import traceback

import pandas as pd

from churn_utils import (CLEAN_PATH, FEATURE_COLUMNS, MODEL_PATH, OUTPUT_DIR, PROJECT_DIR,
                         find_model_path, load_model, predict_customer, risk_category, validate_customer)

VALID = {"gender": "Female", "SeniorCitizen": "No", "Partner": "Yes", "Dependents": "No", "tenure": 24,
         "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "DSL", "OnlineSecurity": "Yes",
         "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": "Yes", "StreamingTV": "No",
         "StreamingMovies": "No", "Contract": "One year", "PaperlessBilling": "No",
         "PaymentMethod": "Credit card (automatic)", "MonthlyCharges": 55.0, "TotalCharges": 1320.0}


def t_model_loading():
    assert type(load_model()).__name__ == "Pipeline"

def t_valid_input():
    assert validate_customer(VALID) == []
    predict_customer(load_model(), VALID)

def t_invalid_input():
    bad = copy.deepcopy(VALID); bad["tenure"] = -5; bad["Contract"] = "Weekly"
    assert len(validate_customer(bad)) == 2
    try:
        predict_customer(load_model(), bad)
    except ValueError:
        return
    raise AssertionError("invalid input was accepted")

def t_prediction_output():
    prob, label, risk = predict_customer(load_model(), VALID)
    assert label in ("Churn", "No Churn") and risk in ("High Risk", "Medium Risk", "Low Risk")

def t_probability_range():
    df = pd.read_csv(CLEAN_PATH).head(300)
    p = load_model().predict_proba(df[FEATURE_COLUMNS])[:, 1]
    assert ((p >= 0) & (p <= 1)).all()
    assert risk_category(0.9) == "High Risk" and risk_category(0.4) == "Medium Risk" and risk_category(0.1) == "Low Risk"

def t_feature_consistency():
    pre = load_model().named_steps["preprocess"]
    trained = list(pre.feature_names_in_)
    assert trained == FEATURE_COLUMNS, f"{trained} != {FEATURE_COLUMNS}"

def t_streamlit_app():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(PROJECT_DIR / "app.py"), default_timeout=60).run()
    assert not at.exception, at.exception
    at.button[0].click().run()
    assert not at.exception, at.exception
    assert len(at.metric) == 3, "prediction metrics not shown"

def t_missing_model():
    try:
        load_model(PROJECT_DIR / "models" / "does_not_exist.pkl")
    except FileNotFoundError:
        return
    raise AssertionError("expected FileNotFoundError")

def t_csv_export():
    f = OUTPUT_DIR / "customer_churn_predictions.csv"
    df = pd.read_csv(f)
    assert list(df.columns) == ["customerID", "Actual_Churn", "Predicted_Churn", "Churn_Probability", "Risk_Level"]
    assert len(df) > 0 and df["Churn_Probability"].between(0, 1).all()

def t_restart():
    a = load_model(); b = load_model()
    assert predict_customer(a, VALID)[0] == predict_customer(b, VALID)[0]
    from streamlit.testing.v1 import AppTest
    for _ in range(2):
        assert not AppTest.from_file(str(PROJECT_DIR / "app.py"), default_timeout=60).run().exception


TESTS = [t_model_loading, t_valid_input, t_invalid_input, t_prediction_output, t_probability_range,
         t_feature_consistency, t_streamlit_app, t_missing_model, t_csv_export, t_restart]

if __name__ == "__main__":
    failed = 0
    for t in TESTS:
        try:
            t(); print(f"PASS  {t.__name__}")
        except Exception:
            failed += 1; print(f"FAIL  {t.__name__}"); traceback.print_exc()
    print(f"\n{len(TESTS) - failed}/{len(TESTS)} tests passed")
    raise SystemExit(1 if failed else 0)
