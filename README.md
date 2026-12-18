# Customer Churn Prediction using Machine Learning

**Live Demo (Netlify):** https://customer-churn-prediction-anahad.netlify.app

End-to-end Machine Learning project to predict whether a customer is likely to leave a company based on subscription, billing, and behavioral data — complete with data cleaning, Exploratory Data Analysis (EDA), Logistic Regression & Decision Tree models, a deployed Flask web dashboard + REST API, and container/cloud deployment configs.

## Key Capabilities

1. **Data Cleaning & Preprocessing (`src/preprocessing.py`)**
   - Deduplicates customer records (`CustomerID`).
   - Coerces numeric fields (e.g., blank strings in `TotalCharges`) and corrects invalid outliers.
   - Normalizes inconsistent category casing and whitespace.
   - Imputes missing numeric/categorical values and engineers domain features (`AvgChargePerMonth`, `ChargesToTenureRatio`, `ServiceCount`, `TenureGroup`, `HasAutoPay`).
   - Applies `StandardScaler` and `OneHotEncoder` inside a reproducible scikit-learn `ColumnTransformer`.

2. **Exploratory Data Analysis (`src/eda.py`)**
   - Generates churn rate breakdowns by contract type, internet service, payment method, tenure, monthly charges, and support tickets.
   - Exports visual charts to `static/charts/`:
     - `churn_distribution.png`
     - `churn_by_segment.png`
     - `tenure_charges_distribution.png`
     - `feature_correlations.png`

3. **Classification Models (`src/train.py`)**
   - Trains and evaluates **Logistic Regression** and **Decision Tree** classifiers on an 80/20 stratified split plus 5-fold cross-validation.
   - Tracks Accuracy, Precision, Recall, F1-Score, ROC-AUC, Confusion Matrices, and Feature Drivers.
   - Saves trained pipelines (`models/logistic_regression.joblib`, `models/decision_tree.joblib`) and evaluation charts (`roc_comparison.png`, `confusion_matrices.png`, `feature_importance.png`).

4. **Deployed Web App & REST API (`app.py`)**
   - Interactive web dashboard (`GET /`) with live single-customer scoring, model comparison, EDA insights, and batch CSV upload scoring.
   - Endpoints:
     - `GET /health`
     - `GET /api/metrics`
     - `POST /api/predict`
     - `POST /api/batch-predict`
     - `GET /api/sample-csv`

## Quick Start (Local)

```bash
# 1. Create virtual environment and install dependencies
python -m venv .venv
.venv\Scripts\activate  # Windows
pip install -r requirements.txt

# 2. Run data generation, cleaning, EDA, and model training
python -m src.train

# 3. Run automated tests
pytest -v

# 4. Launch the production web server
python app.py
```

## Cloud / Container Deployment

- **Docker**:
  ```bash
  docker build -t customer-churn-ml .
  docker run -p 5000:5000 customer-churn-ml
  ```
- **Render**: Includes `render.yaml` with build command `pip install -r requirements.txt && python -m src.train`, start command `python app.py`, and health check `/health`.
- **Heroku / Railway**: Includes `Procfile`.
