"""Data cleaning, feature engineering, and scikit-learn preprocessing pipeline."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    ALL_RAW_INPUT_COLUMNS,
    CANONICAL_CATEGORIES,
    CATEGORICAL_FEATURES,
    CLEAN_DATA_PATH,
    CLEANING_REPORT_PATH,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
)

SERVICE_YES_COLUMNS = [
    "PhoneService",
    "MultipleLines",
    "OnlineSecurity",
    "TechSupport",
    "StreamingTV",
]


def _normalize_categoricals(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Strip whitespace and map inconsistent category casing to canonical labels."""
    out = df.copy()
    normalized_count = 0

    for col, mapping in CANONICAL_CATEGORIES.items():
        if col not in out.columns:
            continue
        series = out[col]
        non_null = series.notna()
        if not non_null.any():
            out[col] = out[col].astype(object)
            continue
        cleaned = series[non_null].astype(str).str.strip()
        mapped = cleaned.str.lower().map(mapping)
        # Keep original cleaned string if not in canonical map, else canonical
        final_vals = mapped.where(mapped.notna(), cleaned).astype(object)
        changed = (series[non_null].astype(str) != final_vals).sum()
        normalized_count += int(changed)
        out[col] = out[col].astype(object)
        out.loc[non_null, col] = final_vals

    return out, normalized_count


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create domain-specific churn features from cleaned customer attributes."""
    out = df.copy()

    tenure_safe = out["Tenure"].clip(lower=1)
    out["AvgChargePerMonth"] = np.round(out["TotalCharges"] / tenure_safe, 2)
    out["ChargesToTenureRatio"] = np.round(out["MonthlyCharges"] / tenure_safe, 4)

    service_count = np.zeros(len(out), dtype=int)
    for col in SERVICE_YES_COLUMNS:
        if col in out.columns:
            service_count += (out[col] == "Yes").astype(int)
    if "InternetService" in out.columns:
        service_count += out["InternetService"].isin(["DSL", "Fiber optic"]).astype(int)
    out["ServiceCount"] = service_count

    out["TenureGroup"] = pd.cut(
        out["Tenure"],
        bins=[-1, 12, 24, 48, 73],
        labels=["0-12m", "13-24m", "25-48m", "49-72m"],
    ).astype(str)

    out["HasAutoPay"] = np.where(
        out["PaymentMethod"].astype(str).str.contains("automatic", case=False, na=False),
        "Yes",
        "No",
    )

    return out


def clean_dataset(
    raw_df: pd.DataFrame, save: bool = True
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean raw customer churn dataframe and produce a structured cleaning report."""
    df = raw_df.copy()
    initial_rows = len(df)

    # 1. Remove duplicate rows (keep first occurrence)
    if "CustomerID" in df.columns:
        dup_mask = df.duplicated(subset=["CustomerID"], keep="first")
    else:
        dup_mask = df.duplicated(keep="first")
    duplicates_removed = int(dup_mask.sum())
    df = df.loc[~dup_mask].reset_index(drop=True)

    # 2. Coerce TotalCharges (handles whitespace strings like " ")
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"].replace(r"^\s*$", np.nan, regex=True), errors="coerce"
    )
    df["MonthlyCharges"] = pd.to_numeric(df["MonthlyCharges"], errors="coerce")
    df["Tenure"] = pd.to_numeric(df["Tenure"], errors="coerce")
    df["SeniorCitizen"] = pd.to_numeric(df["SeniorCitizen"], errors="coerce")
    df["SupportTickets"] = pd.to_numeric(df["SupportTickets"], errors="coerce")

    # 3. Normalize whitespace & casing in categorical columns
    df, categories_normalized = _normalize_categoricals(df)

    # 4. Handle invalid numeric outliers before imputation
    invalid_tenure_mask = (df["Tenure"] < 0) | (df["Tenure"] > 72)
    invalid_charges_mask = (df["MonthlyCharges"] <= 0) | (df["MonthlyCharges"] > 200)
    outliers_corrected = int(invalid_tenure_mask.sum() + invalid_charges_mask.sum())
    df.loc[invalid_tenure_mask, "Tenure"] = np.nan
    df.loc[invalid_charges_mask, "MonthlyCharges"] = np.nan

    # Count missing values prior to imputation
    missing_before = {
        col: int(df[col].isna().sum())
        for col in df.columns
        if df[col].isna().sum() > 0
    }
    total_missing_imputed = sum(missing_before.values())

    # 5. Impute missing values cleanly
    df["Tenure"] = df["Tenure"].fillna(df["Tenure"].median()).round().astype(int)
    df["MonthlyCharges"] = df["MonthlyCharges"].fillna(df["MonthlyCharges"].median()).round(2)
    df["SeniorCitizen"] = df["SeniorCitizen"].fillna(0).astype(int)
    df["SupportTickets"] = df["SupportTickets"].fillna(df["SupportTickets"].median()).round().astype(int)

    # Reconstruct missing TotalCharges from Tenure * MonthlyCharges when absent
    missing_total_mask = df["TotalCharges"].isna()
    df.loc[missing_total_mask, "TotalCharges"] = (
        df.loc[missing_total_mask, "Tenure"].clip(lower=1)
        * df.loc[missing_total_mask, "MonthlyCharges"]
    ).round(2)

    for col in CATEGORICAL_FEATURES:
        if col in df.columns and df[col].isna().any():
            mode_val = df[col].mode(dropna=True)
            fill_val = mode_val.iloc[0] if not mode_val.empty else "No"
            df[col] = df[col].fillna(fill_val)

    # Drop rows without valid target if target exists
    if TARGET_COLUMN in df.columns:
        df = df[df[TARGET_COLUMN].isin(["Yes", "No"])].reset_index(drop=True)

    # 6. Engineer domain features
    df = engineer_features(df)

    report: dict[str, Any] = {
        "initial_rows": initial_rows,
        "final_rows": len(df),
        "duplicates_removed": duplicates_removed,
        "categories_normalized": categories_normalized,
        "outliers_corrected": outliers_corrected,
        "missing_values_before_imputation": missing_before,
        "total_missing_imputed": total_missing_imputed,
        "engineered_features": [
            "AvgChargePerMonth",
            "ChargesToTenureRatio",
            "ServiceCount",
            "TenureGroup",
            "HasAutoPay",
        ],
    }

    if save:
        CLEAN_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(CLEAN_DATA_PATH, index=False)
        CLEANING_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        CLEANING_REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return df, report


def prepare_inference_frame(records: list[dict[str, Any]]) -> pd.DataFrame:
    """Validate, coerce, normalize, and feature-engineer raw inference records."""
    df = pd.DataFrame(records)
    for col in ALL_RAW_INPUT_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan

    df["Tenure"] = pd.to_numeric(df["Tenure"], errors="coerce").fillna(12).clip(0, 72)
    df["MonthlyCharges"] = (
        pd.to_numeric(df["MonthlyCharges"], errors="coerce").fillna(65.0).clip(10.0, 200.0)
    )
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    missing_tc = df["TotalCharges"].isna()
    df.loc[missing_tc, "TotalCharges"] = (
        df.loc[missing_tc, "Tenure"].clip(lower=1) * df.loc[missing_tc, "MonthlyCharges"]
    ).round(2)

    df["SeniorCitizen"] = pd.to_numeric(df["SeniorCitizen"], errors="coerce").fillna(0).astype(int)
    df["SupportTickets"] = (
        pd.to_numeric(df["SupportTickets"], errors="coerce").fillna(1).clip(0, 20).astype(int)
    )

    df, _ = _normalize_categoricals(df)
    defaults = {
        "Gender": "Female",
        "Partner": "No",
        "Dependents": "No",
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
    }
    for col, default_val in defaults.items():
        df[col] = df[col].fillna(default_val)

    df = engineer_features(df)
    return df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]


def build_preprocessor() -> ColumnTransformer:
    """Build scikit-learn ColumnTransformer for numeric scaling and one-hot encoding."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )
