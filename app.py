"""Flask web dashboard and REST API for Customer Churn Prediction."""

from __future__ import annotations

import io
import os

import pandas as pd
from flask import Flask, Response, jsonify, render_template, request

from src.predict import (
    load_dashboard_metadata,
    load_model,
    predict_batch,
    predict_single,
)

app = Flask(__name__)


def _ensure_models_ready() -> bool:
    try:
        load_model("logistic_regression")
        load_model("decision_tree")
        return True
    except FileNotFoundError:
        return False


@app.route("/", methods=["GET"])
def index():
    """Render the interactive churn prediction & analytics dashboard."""
    meta = load_dashboard_metadata()
    return render_template(
        "index.html",
        metrics=meta.get("metrics", {}),
        eda=meta.get("eda", {}),
        cleaning=meta.get("cleaning", {}),
    )


@app.route("/health", methods=["GET"])
def health():
    """Health check endpoint for container and cloud deployments."""
    ready = _ensure_models_ready()
    status_code = 200 if ready else 503
    return jsonify({"status": "ok" if ready else "models_missing", "models_ready": ready}), status_code


@app.route("/api/metrics", methods=["GET"])
def api_metrics():
    """Return saved model evaluation metrics, EDA findings, and cleaning stats."""
    return jsonify(load_dashboard_metadata())


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """Predict churn for a single customer JSON payload."""
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Request body must be valid JSON object."}), 400

    model_key = str(payload.get("model", "both")).strip().lower()
    if model_key not in {"logistic_regression", "decision_tree", "both"}:
        return (
            jsonify(
                {
                    "error": "Invalid model. Choose 'logistic_regression', 'decision_tree', or 'both'."
                }
            ),
            400,
        )

    customer_data = {k: v for k, v in payload.items() if k != "model"}
    try:
        result = predict_single(customer_data, model_key=model_key)
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 503
    except Exception as exc:  # pragma: no cover - defensive guard
        return jsonify({"error": f"Prediction failed: {exc}"}), 400

    return jsonify(result), 200


@app.route("/api/batch-predict", methods=["POST"])
def api_batch_predict():
    """Predict churn for multiple customers via uploaded CSV or JSON array."""
    model_key = request.form.get("model", "logistic_regression")

    if "file" in request.files and request.files["file"].filename:
        uploaded = request.files["file"]
        try:
            df = pd.read_csv(uploaded)
        except Exception as exc:
            return jsonify({"error": f"Failed to parse CSV file: {exc}"}), 400
        records = df.to_dict(orient="records")
    else:
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict) or not isinstance(payload.get("records"), list):
            return (
                jsonify({"error": "Provide a CSV 'file' or JSON with a 'records' list."}),
                400,
            )
        model_key = str(payload.get("model", "logistic_regression")).strip().lower()
        records = payload["records"]

    if len(records) == 0:
        return jsonify({"error": "No customer records provided."}), 400
    if len(records) > 5000:
        return jsonify({"error": "Batch size exceeds 5,000 rows limit."}), 400

    try:
        predictions = predict_batch(records, model_key=model_key)
    except (ValueError, FileNotFoundError) as exc:
        return jsonify({"error": str(exc)}), 400

    churn_count = sum(1 for item in predictions if item["churn_prediction"] == "Churn")
    return jsonify(
        {
            "model_used": model_key,
            "total_records": len(predictions),
            "predicted_churn_count": churn_count,
            "predicted_churn_rate_pct": round(churn_count / len(predictions) * 100.0, 2),
            "predictions": predictions,
        }
    )


@app.route("/api/sample-csv", methods=["GET"])
def api_sample_csv():
    """Download a small sample customer CSV for testing batch prediction."""
    sample_rows = [
        {
            "CustomerID": "SAMPLE-101",
            "Gender": "Female",
            "SeniorCitizen": 0,
            "Partner": "No",
            "Dependents": "No",
            "Tenure": 3,
            "PhoneService": "Yes",
            "MultipleLines": "No",
            "InternetService": "Fiber optic",
            "OnlineSecurity": "No",
            "TechSupport": "No",
            "StreamingTV": "Yes",
            "Contract": "Month-to-month",
            "PaperlessBilling": "Yes",
            "PaymentMethod": "Electronic check",
            "MonthlyCharges": 89.5,
            "TotalCharges": 268.5,
            "SupportTickets": 4,
        },
        {
            "CustomerID": "SAMPLE-102",
            "Gender": "Male",
            "SeniorCitizen": 0,
            "Partner": "Yes",
            "Dependents": "Yes",
            "Tenure": 58,
            "PhoneService": "Yes",
            "MultipleLines": "Yes",
            "InternetService": "DSL",
            "OnlineSecurity": "Yes",
            "TechSupport": "Yes",
            "StreamingTV": "No",
            "Contract": "Two year",
            "PaperlessBilling": "No",
            "PaymentMethod": "Bank transfer (automatic)",
            "MonthlyCharges": 62.0,
            "TotalCharges": 3596.0,
            "SupportTickets": 0,
        },
        {
            "CustomerID": "SAMPLE-103",
            "Gender": "Female",
            "SeniorCitizen": 1,
            "Partner": "No",
            "Dependents": "No",
            "Tenure": 14,
            "PhoneService": "Yes",
            "MultipleLines": "No",
            "InternetService": "Fiber optic",
            "OnlineSecurity": "Yes",
            "TechSupport": "No",
            "StreamingTV": "No",
            "Contract": "One year",
            "PaperlessBilling": "Yes",
            "PaymentMethod": "Credit card (automatic)",
            "MonthlyCharges": 76.25,
            "TotalCharges": 1067.5,
            "SupportTickets": 2,
        },
    ]
    buf = io.StringIO()
    pd.DataFrame(sample_rows).to_csv(buf, index=False)
    return Response(
        buf.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=sample_customers.csv"},
    )


if __name__ == "__main__":
    from waitress import serve

    port = int(os.environ.get("PORT", "5000"))
    print(f"Serving Customer Churn Prediction app on http://127.0.0.1:{port}")
    serve(app, host="0.0.0.0", port=port)
