"""Prediction and risk-explanation service for deployed churn models."""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Any

import joblib

from src.config import (
    CLEANING_REPORT_PATH,
    EDA_SUMMARY_PATH,
    LOGISTIC_MODEL_PATH,
    METRICS_PATH,
    TREE_MODEL_PATH,
)
from src.preprocessing import prepare_inference_frame

MODEL_PATHS = {
    "logistic_regression": LOGISTIC_MODEL_PATH,
    "decision_tree": TREE_MODEL_PATH,
}


@lru_cache(maxsize=2)
def load_model(model_key: str):
    """Load and cache a trained scikit-learn pipeline by model key."""
    if model_key not in MODEL_PATHS:
        raise ValueError(f"Unsupported model '{model_key}'. Choose from {list(MODEL_PATHS)}.")
    path = MODEL_PATHS[model_key]
    if not path.exists():
        raise FileNotFoundError(
            f"Trained model artifact not found at {path}. Run `python -m src.train` first."
        )
    return joblib.load(path)


def clear_model_cache() -> None:
    """Reset cached model objects (useful after retraining or in tests)."""
    load_model.cache_clear()


def _risk_tier(probability: float) -> str:
    if probability >= 0.65:
        return "High"
    if probability >= 0.35:
        return "Medium"
    return "Low"


def _identify_risk_factors(record: dict[str, Any]) -> list[str]:
    """Identify human-readable churn risk drivers from customer attributes."""
    factors: list[str] = []
    contract = str(record.get("Contract", "")).strip().lower()
    tenure = float(record.get("Tenure", 0) or 0)
    monthly = float(record.get("MonthlyCharges", 0) or 0)
    tickets = float(record.get("SupportTickets", 0) or 0)
    internet = str(record.get("InternetService", "")).strip().lower()
    tech_support = str(record.get("TechSupport", "")).strip().lower()
    security = str(record.get("OnlineSecurity", "")).strip().lower()
    payment = str(record.get("PaymentMethod", "")).strip().lower()

    if contract == "month-to-month":
        factors.append("Month-to-month contract (no long-term lock-in)")
    if tenure <= 12:
        factors.append(f"Short tenure ({int(tenure)} months)")
    if monthly >= 75:
        factors.append(f"High monthly bill (${monthly:.2f}/mo)")
    if tickets >= 3:
        factors.append(f"Elevated support tickets ({int(tickets)} tickets)")
    if internet == "fiber optic" and (tech_support == "no" or security == "no"):
        factors.append("Fiber optic plan without Tech Support / Online Security")
    if payment == "electronic check":
        factors.append("Manual Electronic check payment (no AutoPay)")

    if not factors:
        factors.append("Stable tenure, contract, or bundled protections")
    return factors[:4]


def predict_single(
    customer_data: dict[str, Any], model_key: str = "logistic_regression"
) -> dict[str, Any]:
    """Predict churn probability and class for a single customer."""
    if model_key == "both":
        lr_res = predict_single(customer_data, "logistic_regression")
        dt_res = predict_single(customer_data, "decision_tree")
        avg_prob = round((lr_res["churn_probability"] + dt_res["churn_probability"]) / 2.0, 4)
        return {
            "model_used": "both",
            "churn_prediction": "Churn" if avg_prob >= 0.5 else "No Churn",
            "churn_probability": avg_prob,
            "risk_tier": _risk_tier(avg_prob),
            "risk_factors": lr_res["risk_factors"],
            "models": {
                "logistic_regression": lr_res,
                "decision_tree": dt_res,
            },
        }

    pipeline = load_model(model_key)
    features_df = prepare_inference_frame([customer_data])
    prob = float(pipeline.predict_proba(features_df)[0][1])
    pred = int(prob >= 0.5)

    return {
        "model_used": model_key,
        "churn_prediction": "Churn" if pred == 1 else "No Churn",
        "churn_probability": round(prob, 4),
        "risk_tier": _risk_tier(prob),
        "risk_factors": _identify_risk_factors(customer_data),
    }


def predict_batch(
    records: list[dict[str, Any]], model_key: str = "logistic_regression"
) -> list[dict[str, Any]]:
    """Predict churn for a list of customer records."""
    if not records:
        return []

    if model_key == "both":
        model_key = "logistic_regression"

    pipeline = load_model(model_key)
    features_df = prepare_inference_frame(records)
    probs = pipeline.predict_proba(features_df)[:, 1]

    results = []
    for idx, (rec, prob) in enumerate(zip(records, probs)):
        p = float(prob)
        results.append(
            {
                "row_index": idx,
                "customer_id": rec.get("CustomerID", f"ROW-{idx + 1:03d}"),
                "churn_prediction": "Churn" if p >= 0.5 else "No Churn",
                "churn_probability": round(p, 4),
                "risk_tier": _risk_tier(p),
            }
        )
    return results


def load_dashboard_metadata() -> dict[str, Any]:
    """Load saved metrics, EDA summary, and cleaning report JSONs."""
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8")) if METRICS_PATH.exists() else {}
    eda = json.loads(EDA_SUMMARY_PATH.read_text(encoding="utf-8")) if EDA_SUMMARY_PATH.exists() else {}
    cleaning = (
        json.loads(CLEANING_REPORT_PATH.read_text(encoding="utf-8"))
        if CLEANING_REPORT_PATH.exists()
        else {}
    )
    return {"metrics": metrics, "eda": eda, "cleaning": cleaning}
