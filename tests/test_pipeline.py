"""End-to-end tests for data cleaning, ML models, and Flask API."""

from __future__ import annotations

import io
import json

import pytest

from app import app
from src.data_generator import generate_raw_dataset
from src.predict import clear_model_cache, predict_batch, predict_single
from src.preprocessing import clean_dataset, prepare_inference_frame
from src.train import run_training_pipeline


@pytest.fixture(scope="session", autouse=True)
def trained_artifacts():
    """Ensure trained models, metrics, and charts exist before API tests."""
    results = run_training_pipeline()
    clear_model_cache()
    return results


def test_data_cleaning_removes_defects():
    raw_df = generate_raw_dataset(n_samples=300, seed=7, save=False)
    clean_df, report = clean_dataset(raw_df, save=False)

    assert report["duplicates_removed"] > 0
    assert report["total_missing_imputed"] > 0
    assert report["outliers_corrected"] > 0
    assert clean_df.isna().sum().sum() == 0
    assert (clean_df["Tenure"] >= 0).all()
    assert (clean_df["MonthlyCharges"] <= 200).all()
    assert "ServiceCount" in clean_df.columns
    assert "HasAutoPay" in clean_df.columns


def test_inference_frame_handles_messy_inputs():
    frame = prepare_inference_frame(
        [
            {
                "Contract": " month-to-month ",
                "Tenure": 4,
                "MonthlyCharges": 90.0,
                "TotalCharges": "",
                "InternetService": "fiber optic",
                "PaymentMethod": "Electronic check",
            }
        ]
    )
    assert len(frame) == 1
    assert frame.isna().sum().sum() == 0
    assert float(frame.iloc[0]["TotalCharges"]) == 360.0


def test_trained_models_quality(trained_artifacts):
    lr = trained_artifacts["models"]["logistic_regression"]
    dt = trained_artifacts["models"]["decision_tree"]

    assert lr["roc_auc"] > 0.72
    assert dt["roc_auc"] > 0.70
    assert 0.0 <= lr["accuracy"] <= 1.0
    assert 0.0 <= dt["accuracy"] <= 1.0


def test_predict_single_high_vs_low_risk():
    high_risk = {
        "Contract": "Month-to-month",
        "Tenure": 2,
        "MonthlyCharges": 98.0,
        "TotalCharges": 196.0,
        "SupportTickets": 5,
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "TechSupport": "No",
        "PaymentMethod": "Electronic check",
    }
    low_risk = {
        "Contract": "Two year",
        "Tenure": 62,
        "MonthlyCharges": 55.0,
        "TotalCharges": 3410.0,
        "SupportTickets": 0,
        "InternetService": "DSL",
        "OnlineSecurity": "Yes",
        "TechSupport": "Yes",
        "PaymentMethod": "Bank transfer (automatic)",
    }

    res_high = predict_single(high_risk, model_key="both")
    res_low = predict_single(low_risk, model_key="both")

    assert res_high["churn_probability"] > res_low["churn_probability"]
    assert res_high["churn_prediction"] == "Churn"
    assert res_low["churn_prediction"] == "No Churn"


def test_predict_batch():
    preds = predict_batch(
        [
            {"Contract": "Month-to-month", "Tenure": 1, "MonthlyCharges": 95.0, "SupportTickets": 4},
            {"Contract": "Two year", "Tenure": 60, "MonthlyCharges": 50.0, "SupportTickets": 0},
        ],
        model_key="decision_tree",
    )
    assert len(preds) == 2
    assert all(p["churn_prediction"] in {"Churn", "No Churn"} for p in preds)


def test_flask_endpoints():
    client = app.test_client()

    health = client.get("/health")
    assert health.status_code == 200
    assert health.get_json()["models_ready"] is True

    home = client.get("/")
    assert home.status_code == 200
    assert b"Customer Churn Prediction" in home.data

    metrics = client.get("/api/metrics")
    assert metrics.status_code == 200
    assert "models" in metrics.get_json()["metrics"]

    pred = client.post(
        "/api/predict",
        data=json.dumps({"model": "both", "Contract": "Month-to-month", "Tenure": 3, "MonthlyCharges": 90}),
        content_type="application/json",
    )
    assert pred.status_code == 200
    assert "churn_probability" in pred.get_json()

    csv_content = (
        "CustomerID,Contract,Tenure,MonthlyCharges,SupportTickets\n"
        "C-1,Month-to-month,2,92.0,4\n"
        "C-2,Two year,55,54.0,0\n"
    )
    batch = client.post(
        "/api/batch-predict",
        data={
            "model": "logistic_regression",
            "file": (io.BytesIO(csv_content.encode("utf-8")), "test.csv"),
        },
        content_type="multipart/form-data",
    )
    assert batch.status_code == 200
    assert batch.get_json()["total_records"] == 2


def test_netlify_js_inference_matches_sklearn():
    import subprocess
    from pathlib import Path
    from src.export_netlify import export_netlify_bundle

    out_dir = export_netlify_bundle()
    samples = [
        {
            "Contract": "Month-to-month",
            "Tenure": 2,
            "MonthlyCharges": 95.5,
            "TotalCharges": 191.0,
            "SupportTickets": 5,
            "InternetService": "Fiber optic",
            "OnlineSecurity": "No",
            "TechSupport": "No",
            "PaymentMethod": "Electronic check",
        },
        {
            "Contract": "Two year",
            "Tenure": 60,
            "MonthlyCharges": 58.0,
            "TotalCharges": 3480.0,
            "SupportTickets": 0,
            "InternetService": "DSL",
            "OnlineSecurity": "Yes",
            "TechSupport": "Yes",
            "PaymentMethod": "Bank transfer (automatic)",
        },
        {
            "Contract": "One year",
            "Tenure": 18,
            "MonthlyCharges": 74.25,
            "SupportTickets": 2,
            "InternetService": "Fiber optic",
            "OnlineSecurity": "Yes",
            "TechSupport": "No",
            "PaymentMethod": "Credit card (automatic)",
        },
    ]

    node_script = """
    const fs = require('fs');
    const inf = require('./netlify_site/inference.js');
    const bundle = JSON.parse(fs.readFileSync('./netlify_site/data/models.json', 'utf8'));
    const samples = JSON.parse(process.argv[1]);
    const out = samples.map(s => inf.predictCustomer(s, bundle, 'both'));
    console.log(JSON.stringify(out));
    """
    proc = subprocess.run(
        ["node", "-e", node_script, json.dumps(samples)],
        cwd=Path(out_dir).parent,
        capture_output=True,
        text=True,
        check=True,
    )
    js_results = json.loads(proc.stdout)

    for sample, js_res in zip(samples, js_results):
        py_res = predict_single(sample, model_key="both")
        assert abs(js_res["models"]["logistic_regression"]["churn_probability"] - py_res["models"]["logistic_regression"]["churn_probability"]) <= 1e-4
        assert abs(js_res["models"]["decision_tree"]["churn_probability"] - py_res["models"]["decision_tree"]["churn_probability"]) <= 1e-4
        assert js_res["churn_prediction"] == py_res["churn_prediction"]

