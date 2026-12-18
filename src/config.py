"""Central configuration for paths, features, and model parameters."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
STATIC_DIR = BASE_DIR / "static"
CHARTS_DIR = STATIC_DIR / "charts"

RAW_DATA_PATH = DATA_DIR / "raw_customer_churn.csv"
CLEAN_DATA_PATH = DATA_DIR / "cleaned_customer_churn.csv"
METRICS_PATH = MODELS_DIR / "metrics.json"
EDA_SUMMARY_PATH = MODELS_DIR / "eda_summary.json"
CLEANING_REPORT_PATH = MODELS_DIR / "cleaning_report.json"

LOGISTIC_MODEL_PATH = MODELS_DIR / "logistic_regression.joblib"
TREE_MODEL_PATH = MODELS_DIR / "decision_tree.joblib"

RANDOM_STATE = 42
TEST_SIZE = 0.2
DATASET_SIZE = 2500

BASE_NUMERIC_FEATURES = [
    "SeniorCitizen",
    "Tenure",
    "MonthlyCharges",
    "TotalCharges",
    "SupportTickets",
]

ENGINEERED_NUMERIC_FEATURES = [
    "AvgChargePerMonth",
    "ServiceCount",
    "ChargesToTenureRatio",
]

NUMERIC_FEATURES = BASE_NUMERIC_FEATURES + ENGINEERED_NUMERIC_FEATURES

CATEGORICAL_FEATURES = [
    "Gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "TechSupport",
    "StreamingTV",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "TenureGroup",
    "HasAutoPay",
]

ALL_RAW_INPUT_COLUMNS = [
    "Gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "Tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "TechSupport",
    "StreamingTV",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
    "SupportTickets",
]

TARGET_COLUMN = "Churn"

CANONICAL_CATEGORIES = {
    "Gender": {"male": "Male", "female": "Female"},
    "Partner": {"yes": "Yes", "no": "No"},
    "Dependents": {"yes": "Yes", "no": "No"},
    "PhoneService": {"yes": "Yes", "no": "No"},
    "MultipleLines": {
        "yes": "Yes",
        "no": "No",
        "no phone service": "No phone service",
    },
    "InternetService": {
        "dsl": "DSL",
        "fiber optic": "Fiber optic",
        "no": "No",
    },
    "OnlineSecurity": {
        "yes": "Yes",
        "no": "No",
        "no internet service": "No internet service",
    },
    "TechSupport": {
        "yes": "Yes",
        "no": "No",
        "no internet service": "No internet service",
    },
    "StreamingTV": {
        "yes": "Yes",
        "no": "No",
        "no internet service": "No internet service",
    },
    "Contract": {
        "month-to-month": "Month-to-month",
        "one year": "One year",
        "two year": "Two year",
    },
    "PaperlessBilling": {"yes": "Yes", "no": "No"},
    "PaymentMethod": {
        "electronic check": "Electronic check",
        "mailed check": "Mailed check",
        "bank transfer (automatic)": "Bank transfer (automatic)",
        "credit card (automatic)": "Credit card (automatic)",
    },
    "Churn": {"yes": "Yes", "no": "No"},
}
