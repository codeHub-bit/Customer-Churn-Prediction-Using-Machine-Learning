"""Export trained scikit-learn models, metrics, and dashboard assets for Netlify static deployment."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from src.config import (
    BASE_DIR,
    CATEGORICAL_FEATURES,
    CHARTS_DIR,
    LOGISTIC_MODEL_PATH,
    METRICS_PATH,
    NUMERIC_FEATURES,
    TREE_MODEL_PATH,
)

NETLIFY_SITE_DIR = BASE_DIR / "netlify_site"


def _export_preprocessor(preprocessor) -> dict[str, Any]:
    num_pipe = preprocessor.named_transformers_["num"]
    scaler = num_pipe.named_steps["scaler"]

    cat_pipe = preprocessor.named_transformers_["cat"]
    ohe = cat_pipe.named_steps["onehot"]

    return {
        "numeric_features": list(NUMERIC_FEATURES),
        "scaler_mean": [float(x) for x in scaler.mean_],
        "scaler_scale": [float(x) for x in scaler.scale_],
        "categorical_features": list(CATEGORICAL_FEATURES),
        "categorical_levels": [[str(v) for v in cats] for cats in ohe.categories_],
    }


def _export_logistic_regression(pipeline) -> dict[str, Any]:
    pre = _export_preprocessor(pipeline.named_steps["preprocessor"])
    clf = pipeline.named_steps["classifier"]
    return {
        "preprocessor": pre,
        "coef": [float(c) for c in clf.coef_[0]],
        "intercept": float(clf.intercept_[0]),
    }


def _export_decision_tree(pipeline) -> dict[str, Any]:
    pre = _export_preprocessor(pipeline.named_steps["preprocessor"])
    tree = pipeline.named_steps["classifier"].tree_

    # Compute P(y=1) at each node from weighted class counts
    probs = []
    for node_vals in tree.value:
        counts = node_vals[0]
        total = float(np.sum(counts))
        probs.append(float(counts[1] / total) if total > 0 else 0.0)

    return {
        "preprocessor": pre,
        "children_left": [int(x) for x in tree.children_left],
        "children_right": [int(x) for x in tree.children_right],
        "feature": [int(x) for x in tree.feature],
        "threshold": [float(x) for x in tree.threshold],
        "node_prob": probs,
    }


def _render_static_html(metrics: dict[str, Any], eda: dict[str, Any], cleaning: dict[str, Any]) -> str:
    lr = metrics["models"]["logistic_regression"]
    dt = metrics["models"]["decision_tree"]
    best_model = metrics.get("best_model", "logistic_regression")

    lr_best_pill = '<span class="pill-best">Best AUC</span>' if best_model == "logistic_regression" else ""
    dt_best_pill = '<span class="pill-best">Best AUC</span>' if best_model == "decision_tree" else ""

    findings_html = "\n".join(f"            <li>{item}</li>" for item in eda.get("key_findings", []))
    tags_html = "\n".join(
        f'            <span class="tag">{feat}</span>' for feat in cleaning.get("engineered_features", [])
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Customer Churn Prediction | ML Analytics &amp; Deployment</title>
  <link rel="stylesheet" href="/style.css" />
</head>
<body>
  <header class="topbar">
    <div class="container topbar-inner">
      <div>
        <span class="badge">Deployed on Netlify</span>
        <h1>Customer Churn Prediction</h1>
        <p class="subtitle">
          Data Cleaning, EDA, Logistic Regression &amp; Decision Tree Classification
        </p>
      </div>
      <div class="topbar-stats">
        <div class="mini-stat">
          <span class="mini-label">Logistic Regression AUC</span>
          <span class="mini-val">{lr['roc_auc']:.3f}</span>
        </div>
        <div class="mini-stat">
          <span class="mini-label">Decision Tree AUC</span>
          <span class="mini-val">{dt['roc_auc']:.3f}</span>
        </div>
        <div class="mini-stat">
          <span class="mini-label">Dataset Churn Rate</span>
          <span class="mini-val">{eda['churn_rate_pct']}%</span>
        </div>
      </div>
    </div>
  </header>

  <main class="container">
    <nav class="tabs" role="tablist">
      <button class="tab-btn active" data-tab="predict">Live Prediction</button>
      <button class="tab-btn" data-tab="models">Model Comparison</button>
      <button class="tab-btn" data-tab="eda">EDA &amp; Data Cleaning</button>
      <button class="tab-btn" data-tab="batch">Batch CSV Scoring</button>
    </nav>

    <!-- TAB 1: LIVE PREDICTION -->
    <section id="tab-predict" class="tab-panel active">
      <div class="grid-two">
        <div class="card">
          <div class="card-header">
            <h2>Customer Profile Input</h2>
            <div class="preset-actions">
              <button type="button" class="btn btn-ghost btn-sm" id="preset-high-risk">High-Risk Sample</button>
              <button type="button" class="btn btn-ghost btn-sm" id="preset-low-risk">Low-Risk Sample</button>
            </div>
          </div>

          <form id="predict-form" class="form-grid">
            <div class="form-group">
              <label for="model">Classifier Model</label>
              <select id="model" name="model">
                <option value="both" selected>Compare Both (LR + Decision Tree)</option>
                <option value="logistic_regression">Logistic Regression</option>
                <option value="decision_tree">Decision Tree</option>
              </select>
            </div>

            <div class="form-group">
              <label for="Contract">Contract Type</label>
              <select id="Contract" name="Contract">
                <option value="Month-to-month">Month-to-month</option>
                <option value="One year">One year</option>
                <option value="Two year">Two year</option>
              </select>
            </div>

            <div class="form-group">
              <label for="Tenure">Tenure (Months: 0-72)</label>
              <input id="Tenure" name="Tenure" type="number" min="0" max="72" value="5" required />
            </div>

            <div class="form-group">
              <label for="MonthlyCharges">Monthly Charges ($)</label>
              <input id="MonthlyCharges" name="MonthlyCharges" type="number" step="0.01" min="15" max="200" value="88.50" required />
            </div>

            <div class="form-group">
              <label for="TotalCharges">Total Charges ($)</label>
              <input id="TotalCharges" name="TotalCharges" type="number" step="0.01" min="0" value="442.50" required />
            </div>

            <div class="form-group">
              <label for="SupportTickets">Support Tickets</label>
              <input id="SupportTickets" name="SupportTickets" type="number" min="0" max="15" value="3" required />
            </div>

            <div class="form-group">
              <label for="InternetService">Internet Service</label>
              <select id="InternetService" name="InternetService">
                <option value="Fiber optic">Fiber optic</option>
                <option value="DSL">DSL</option>
                <option value="No">No</option>
              </select>
            </div>

            <div class="form-group">
              <label for="OnlineSecurity">Online Security</label>
              <select id="OnlineSecurity" name="OnlineSecurity">
                <option value="No">No</option>
                <option value="Yes">Yes</option>
                <option value="No internet service">No internet service</option>
              </select>
            </div>

            <div class="form-group">
              <label for="TechSupport">Tech Support</label>
              <select id="TechSupport" name="TechSupport">
                <option value="No">No</option>
                <option value="Yes">Yes</option>
                <option value="No internet service">No internet service</option>
              </select>
            </div>

            <div class="form-group">
              <label for="StreamingTV">Streaming TV</label>
              <select id="StreamingTV" name="StreamingTV">
                <option value="Yes">Yes</option>
                <option value="No">No</option>
                <option value="No internet service">No internet service</option>
              </select>
            </div>

            <div class="form-group">
              <label for="PaymentMethod">Payment Method</label>
              <select id="PaymentMethod" name="PaymentMethod">
                <option value="Electronic check">Electronic check</option>
                <option value="Mailed check">Mailed check</option>
                <option value="Bank transfer (automatic)">Bank transfer (automatic)</option>
                <option value="Credit card (automatic)">Credit card (automatic)</option>
              </select>
            </div>

            <div class="form-group">
              <label for="PaperlessBilling">Paperless Billing</label>
              <select id="PaperlessBilling" name="PaperlessBilling">
                <option value="Yes">Yes</option>
                <option value="No">No</option>
              </select>
            </div>

            <div class="form-group">
              <label for="PhoneService">Phone Service</label>
              <select id="PhoneService" name="PhoneService">
                <option value="Yes">Yes</option>
                <option value="No">No</option>
              </select>
            </div>

            <div class="form-group">
              <label for="MultipleLines">Multiple Lines</label>
              <select id="MultipleLines" name="MultipleLines">
                <option value="No">No</option>
                <option value="Yes">Yes</option>
                <option value="No phone service">No phone service</option>
              </select>
            </div>

            <div class="form-group">
              <label for="SeniorCitizen">Senior Citizen</label>
              <select id="SeniorCitizen" name="SeniorCitizen">
                <option value="0">No (0)</option>
                <option value="1">Yes (1)</option>
              </select>
            </div>

            <div class="form-group">
              <label for="Partner">Partner</label>
              <select id="Partner" name="Partner">
                <option value="No">No</option>
                <option value="Yes">Yes</option>
              </select>
            </div>

            <div class="form-group">
              <label for="Dependents">Dependents</label>
              <select id="Dependents" name="Dependents">
                <option value="No">No</option>
                <option value="Yes">Yes</option>
              </select>
            </div>

            <div class="form-group">
              <label for="Gender">Gender</label>
              <select id="Gender" name="Gender">
                <option value="Female">Female</option>
                <option value="Male">Male</option>
              </select>
            </div>

            <div class="form-actions">
              <button type="submit" class="btn btn-primary">Predict Customer Churn</button>
            </div>
          </form>
        </div>

        <div class="card result-card">
          <h2>Prediction Result</h2>
          <div id="prediction-placeholder" class="placeholder">
            Submit customer details to score churn probability using Logistic Regression and Decision Tree models.
          </div>
          <div id="prediction-output" class="hidden">
            <div class="verdict-row">
              <div>
                <div class="verdict-label">Predicted Status</div>
                <div id="verdict-text" class="verdict-text">--</div>
              </div>
              <span id="risk-badge" class="risk-badge">--</span>
            </div>

            <div class="prob-box">
              <div class="prob-header">
                <span>Churn Probability</span>
                <strong id="prob-percent">0%</strong>
              </div>
              <div class="progress-track">
                <div id="prob-bar" class="progress-fill" style="width: 0%"></div>
              </div>
            </div>

            <div id="model-breakdown" class="breakdown-grid hidden">
              <div class="breakdown-item">
                <span class="mini-label">Logistic Regression</span>
                <strong id="lr-prob-val">--</strong>
                <span id="lr-pred-val" class="small-muted">--</span>
              </div>
              <div class="breakdown-item">
                <span class="mini-label">Decision Tree</span>
                <strong id="dt-prob-val">--</strong>
                <span id="dt-pred-val" class="small-muted">--</span>
              </div>
            </div>

            <div class="factors-section">
              <h3>Key Churn Drivers</h3>
              <ul id="risk-factors-list"></ul>
            </div>
          </div>
        </div>
      </div>
    </section>

    <!-- TAB 2: MODEL COMPARISON -->
    <section id="tab-models" class="tab-panel">
      <div class="card">
        <h2>Logistic Regression vs. Decision Tree Evaluation</h2>
        <p class="muted">
          Evaluated on {metrics['test_samples']} held-out test customers (80/20 stratified split) and 5-fold cross-validation.
        </p>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Algorithm</th>
                <th>Accuracy</th>
                <th>Precision</th>
                <th>Recall</th>
                <th>F1-Score</th>
                <th>Test ROC-AUC</th>
                <th>5-Fold CV AUC</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td><strong>{lr['model_name']}</strong>{lr_best_pill}</td>
                <td>{lr['accuracy']*100:.2f}%</td>
                <td>{lr['precision']*100:.2f}%</td>
                <td>{lr['recall']*100:.2f}%</td>
                <td>{lr['f1_score']*100:.2f}%</td>
                <td><strong>{lr['roc_auc']:.4f}</strong></td>
                <td>{lr['cv_roc_auc_mean']:.4f} &plusmn; {lr['cv_roc_auc_std']:.4f}</td>
              </tr>
              <tr>
                <td><strong>{dt['model_name']}</strong>{dt_best_pill}</td>
                <td>{dt['accuracy']*100:.2f}%</td>
                <td>{dt['precision']*100:.2f}%</td>
                <td>{dt['recall']*100:.2f}%</td>
                <td>{dt['f1_score']*100:.2f}%</td>
                <td><strong>{dt['roc_auc']:.4f}</strong></td>
                <td>{dt['cv_roc_auc_mean']:.4f} &plusmn; {dt['cv_roc_auc_std']:.4f}</td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>

      <div class="grid-two">
        <div class="card">
          <h3>ROC Curve Comparison</h3>
          <img class="chart-img" src="/charts/roc_comparison.png" alt="ROC Curve Comparison" />
        </div>
        <div class="card">
          <h3>Confusion Matrices</h3>
          <img class="chart-img" src="/charts/confusion_matrices.png" alt="Confusion Matrices" />
        </div>
      </div>

      <div class="card">
        <h3>Feature Importance &amp; Coefficients</h3>
        <img class="chart-img" src="/charts/feature_importance.png" alt="Feature Importance" />
      </div>
    </section>

    <!-- TAB 3: EDA & DATA CLEANING -->
    <section id="tab-eda" class="tab-panel">
      <div class="grid-two">
        <div class="card">
          <h2>Data Cleaning &amp; Preprocessing Summary</h2>
          <ul class="stat-list">
            <li><span>Raw Rows Ingested</span><strong>{cleaning['initial_rows']}</strong></li>
            <li><span>Clean Rows Retained</span><strong>{cleaning['final_rows']}</strong></li>
            <li><span>Duplicate Customers Removed</span><strong>{cleaning['duplicates_removed']}</strong></li>
            <li><span>Missing Values Imputed</span><strong>{cleaning['total_missing_imputed']}</strong></li>
            <li><span>Categorical Labels Normalized</span><strong>{cleaning['categories_normalized']}</strong></li>
            <li><span>Numeric Outliers Corrected</span><strong>{cleaning['outliers_corrected']}</strong></li>
          </ul>
          <h3>Engineered Features</h3>
          <div class="tag-row">
{tags_html}
          </div>
        </div>

        <div class="card">
          <h2>Key EDA Insights</h2>
          <ul class="findings-list">
{findings_html}
          </ul>
        </div>
      </div>

      <div class="grid-two">
        <div class="card">
          <h3>Overall Churn Distribution</h3>
          <img class="chart-img" src="/charts/churn_distribution.png" alt="Churn Distribution" />
        </div>
        <div class="card">
          <h3>Churn by Contract &amp; Internet Service</h3>
          <img class="chart-img" src="/charts/churn_by_segment.png" alt="Churn by Segment" />
        </div>
        <div class="card">
          <h3>Tenure &amp; Monthly Charges</h3>
          <img class="chart-img" src="/charts/tenure_charges_distribution.png" alt="Tenure and Charges" />
        </div>
        <div class="card">
          <h3>Numeric Correlations with Churn</h3>
          <img class="chart-img" src="/charts/feature_correlations.png" alt="Feature Correlations" />
        </div>
      </div>
    </section>

    <!-- TAB 4: BATCH SCORING -->
    <section id="tab-batch" class="tab-panel">
      <div class="card">
        <div class="card-header">
          <h2>Batch Customer CSV Scoring</h2>
          <button type="button" id="download-sample-csv" class="btn btn-ghost btn-sm">Download Sample CSV</button>
        </div>
        <p class="muted">Upload a customer CSV file to classify multiple accounts directly with the trained Logistic Regression or Decision Tree model.</p>
        <form id="batch-form" class="batch-controls">
          <select id="batch-model" name="model">
            <option value="logistic_regression">Logistic Regression</option>
            <option value="decision_tree">Decision Tree</option>
          </select>
          <input id="batch-file" type="file" name="file" accept=".csv" required />
          <button type="submit" class="btn btn-primary">Score CSV</button>
        </form>

        <div id="batch-summary" class="batch-summary hidden"></div>
        <div id="batch-table-wrap" class="table-wrap hidden">
          <table>
            <thead>
              <tr>
                <th>Customer ID</th>
                <th>Prediction</th>
                <th>Churn Probability</th>
                <th>Risk Tier</th>
              </tr>
            </thead>
            <tbody id="batch-tbody"></tbody>
          </table>
        </div>
      </div>
    </section>
  </main>

  <script src="/inference.js"></script>
  <script src="/app.js"></script>
</body>
</html>
"""


def export_netlify_bundle() -> Path:
    """Export trained models, metrics, charts, and static app into netlify_site/."""
    lr_pipe = joblib.load(LOGISTIC_MODEL_PATH)
    dt_pipe = joblib.load(TREE_MODEL_PATH)
    metrics_payload = json.loads(METRICS_PATH.read_text(encoding="utf-8"))

    NETLIFY_SITE_DIR.mkdir(parents=True, exist_ok=True)
    (NETLIFY_SITE_DIR / "data").mkdir(parents=True, exist_ok=True)
    (NETLIFY_SITE_DIR / "charts").mkdir(parents=True, exist_ok=True)

    bundle = {
        "logistic_regression": _export_logistic_regression(lr_pipe),
        "decision_tree": _export_decision_tree(dt_pipe),
    }
    (NETLIFY_SITE_DIR / "data" / "models.json").write_text(
        json.dumps(bundle), encoding="utf-8"
    )

    shutil.copy2(BASE_DIR / "static" / "style.css", NETLIFY_SITE_DIR / "style.css")
    for chart_file in CHARTS_DIR.glob("*.png"):
        shutil.copy2(chart_file, NETLIFY_SITE_DIR / "charts" / chart_file.name)

    html = _render_static_html(
        metrics_payload,
        metrics_payload["eda_summary"],
        metrics_payload["cleaning_report"],
    )
    (NETLIFY_SITE_DIR / "index.html").write_text(html, encoding="utf-8")
    (NETLIFY_SITE_DIR / "_redirects").write_text("/*  /index.html  200\n", encoding="utf-8")
    return NETLIFY_SITE_DIR


if __name__ == "__main__":
    out_dir = export_netlify_bundle()
    print(f"Exported Netlify static bundle -> {out_dir}")
