"""Synthetic Telco-style customer churn dataset generator with realistic noise."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import DATASET_SIZE, RANDOM_STATE, RAW_DATA_PATH


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def generate_raw_dataset(
    n_samples: int = DATASET_SIZE,
    seed: int = RANDOM_STATE,
    save: bool = True,
) -> pd.DataFrame:
    """Generate a realistic customer churn dataset with controlled data-quality issues.

    The data-generating process models realistic telecom/subscription churn drivers:
    month-to-month contracts, low tenure, high monthly charges, fiber optic without
    security/tech support, electronic check payments, and frequent support tickets.
    """
    rng = np.random.default_rng(seed)

    customer_ids = [f"CUST-{i + 1:04d}" for i in range(n_samples)]
    gender = rng.choice(["Male", "Female"], size=n_samples)
    senior = rng.choice([0, 1], size=n_samples, p=[0.83, 0.17])
    partner = rng.choice(["Yes", "No"], size=n_samples, p=[0.48, 0.52])
    dependents = rng.choice(["Yes", "No"], size=n_samples, p=[0.30, 0.70])

    contract = rng.choice(
        ["Month-to-month", "One year", "Two year"],
        size=n_samples,
        p=[0.55, 0.22, 0.23],
    )

    # Tenure correlates strongly with contract length
    tenure = np.empty(n_samples, dtype=int)
    for i, c in enumerate(contract):
        if c == "Month-to-month":
            tenure[i] = int(np.clip(rng.exponential(scale=16), 1, 72))
        elif c == "One year":
            tenure[i] = int(np.clip(rng.normal(loc=36, scale=16), 3, 72))
        else:
            tenure[i] = int(np.clip(rng.normal(loc=54, scale=14), 6, 72))

    phone_service = rng.choice(["Yes", "No"], size=n_samples, p=[0.90, 0.10])
    multiple_lines = np.where(
        phone_service == "No",
        "No phone service",
        rng.choice(["Yes", "No"], size=n_samples, p=[0.45, 0.55]),
    )

    internet_service = rng.choice(
        ["Fiber optic", "DSL", "No"],
        size=n_samples,
        p=[0.45, 0.35, 0.20],
    )

    def _internet_addon(p_yes: float) -> np.ndarray:
        return np.where(
            internet_service == "No",
            "No internet service",
            rng.choice(["Yes", "No"], size=n_samples, p=[p_yes, 1.0 - p_yes]),
        )

    online_security = _internet_addon(0.36)
    tech_support = _internet_addon(0.35)
    streaming_tv = _internet_addon(0.48)

    paperless_billing = rng.choice(["Yes", "No"], size=n_samples, p=[0.60, 0.40])
    payment_method = rng.choice(
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        ],
        size=n_samples,
        p=[0.34, 0.22, 0.22, 0.22],
    )

    # Monthly charges derived from subscribed services + realistic variance
    base_charge = np.where(phone_service == "Yes", 20.0, 0.0)
    base_charge += np.where(multiple_lines == "Yes", 10.0, 0.0)
    base_charge += np.where(internet_service == "DSL", 28.0, 0.0)
    base_charge += np.where(internet_service == "Fiber optic", 52.0, 0.0)
    base_charge += np.where(online_security == "Yes", 7.0, 0.0)
    base_charge += np.where(tech_support == "Yes", 7.0, 0.0)
    base_charge += np.where(streaming_tv == "Yes", 12.0, 0.0)
    monthly_charges = np.round(
        np.clip(base_charge + rng.normal(0.0, 4.5, size=n_samples), 18.5, 125.0), 2
    )

    total_charges = np.round(
        np.maximum(monthly_charges * tenure + rng.normal(0.0, 25.0, size=n_samples), 18.5),
        2,
    )

    # Support tickets correlate with dissatisfaction / fiber without support
    ticket_rate = (
        0.7
        + 0.9 * (internet_service == "Fiber optic")
        + 0.6 * (tech_support == "No")
        + 0.5 * (contract == "Month-to-month")
    )
    support_tickets = np.clip(rng.poisson(lam=ticket_rate), 0, 8)

    # Latent churn log-odds
    logit = (
        -2.05
        + 1.45 * (contract == "Month-to-month")
        - 0.45 * (contract == "Two year")
        - 0.038 * tenure
        + 0.022 * (monthly_charges - 55.0)
        + 0.65 * (internet_service == "Fiber optic")
        - 0.55 * (online_security == "Yes")
        - 0.58 * (tech_support == "Yes")
        + 0.52 * (payment_method == "Electronic check")
        + 0.30 * (paperless_billing == "Yes")
        + 0.28 * senior
        - 0.25 * (partner == "Yes")
        + 0.42 * support_tickets
        + rng.normal(0.0, 0.35, size=n_samples)
    )
    churn_prob = _sigmoid(logit)
    churn = np.where(rng.random(n_samples) < churn_prob, "Yes", "No")

    df = pd.DataFrame(
        {
            "CustomerID": customer_ids,
            "Gender": gender,
            "SeniorCitizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "Tenure": tenure,
            "PhoneService": phone_service,
            "MultipleLines": multiple_lines,
            "InternetService": internet_service,
            "OnlineSecurity": online_security,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "Contract": contract,
            "PaperlessBilling": paperless_billing,
            "PaymentMethod": payment_method,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges.astype(object),
            "SupportTickets": support_tickets,
            "Churn": churn,
        }
    )

    df = _inject_realistic_data_issues(df, rng)

    if save:
        RAW_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(RAW_DATA_PATH, index=False)

    return df


def _inject_realistic_data_issues(
    df: pd.DataFrame, rng: np.random.Generator
) -> pd.DataFrame:
    """Inject realistic data defects (blanks, NaNs, casing, duplicates, outliers)."""
    dirty = df.copy()
    n = len(dirty)

    # 1. Blank strings and missing values in TotalCharges (common Telco churn artifact)
    blank_idx = rng.choice(n, size=25, replace=False)
    dirty.loc[blank_idx[:15], "TotalCharges"] = " "
    dirty.loc[blank_idx[15:], "TotalCharges"] = np.nan

    # 2. Missing values in MonthlyCharges, Tenure, Contract, InternetService
    dirty.loc[rng.choice(n, size=12, replace=False), "MonthlyCharges"] = np.nan
    dirty.loc[rng.choice(n, size=10, replace=False), "Tenure"] = np.nan
    dirty.loc[rng.choice(n, size=10, replace=False), "Contract"] = np.nan
    dirty.loc[rng.choice(n, size=8, replace=False), "InternetService"] = np.nan

    # 3. Whitespace and inconsistent casing in categorical columns
    case_idx = rng.choice(n, size=20, replace=False)
    dirty.loc[case_idx[:7], "Contract"] = " month-to-month "
    dirty.loc[case_idx[7:14], "InternetService"] = "Fiber Optic "
    dirty.loc[case_idx[14:], "PaperlessBilling"] = " yes"

    # 4. Unrealistic outliers in Tenure and MonthlyCharges
    outlier_idx = rng.choice(n, size=8, replace=False)
    dirty.loc[outlier_idx[:4], "Tenure"] = -3
    dirty.loc[outlier_idx[4:], "MonthlyCharges"] = 480.0

    # 5. Exact duplicate rows
    dup_rows = dirty.sample(n=24, random_state=RANDOM_STATE)
    dirty = pd.concat([dirty, dup_rows], ignore_index=True)

    return dirty


if __name__ == "__main__":
    generated = generate_raw_dataset(save=True)
    print(f"Generated raw dataset: {generated.shape} -> {RAW_DATA_PATH}")
