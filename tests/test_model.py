"""The quality gate. If these fail, the pipeline fails and nothing ships."""
import json, subprocess, sys, pathlib
import pytest

MIN_AUC = 0.75          # the floor agreed with the business

@pytest.fixture(scope="session")
def metrics():
    subprocess.run([sys.executable, "src/train.py"], check=True)
    return json.load(open("artifacts/metrics.json"))

def test_auc_above_floor(metrics):
    assert metrics["auc"] >= MIN_AUC, (
        f"AUC dropped to {metrics['auc']}, below the agreed floor of {MIN_AUC}"
    )

def test_model_file_was_written():
    assert pathlib.Path("artifacts/model.pkl").exists()

def test_model_scores_a_lead():
    import joblib, pandas as pd
    model = joblib.load("artifacts/model.pkl")
    hot_lead = pd.DataFrame([{
        "company_size": 3000, "pages_viewed": 30, "emails_opened": 12,
        "demo_requested": 1, "days_since_first_touch": 5,
    }])
    cold_lead = pd.DataFrame([{
        "company_size": 20, "pages_viewed": 1, "emails_opened": 0,
        "demo_requested": 0, "days_since_first_touch": 110,
    }])
    assert model.predict_proba(hot_lead)[0][1] > model.predict_proba(cold_lead)[0][1]
