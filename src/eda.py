"""Exploratory Data Analysis (EDA) summary statistics and visualization generator."""

from __future__ import annotations

import json
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import CHARTS_DIR, EDA_SUMMARY_PATH, TARGET_COLUMN

# Consistent clean visual palette
PALETTE = {
    "no_churn": "#10b981",  # Emerald
    "churn": "#ef4444",     # Coral/Red
    "primary": "#3b82f6",   # Blue
    "slate": "#334155",
    "grid": "#e2e8f0",
}


def _configure_axes(ax: plt.Axes, title: str, xlabel: str = "", ylabel: str = "") -> None:
    ax.set_title(title, fontsize=12, fontweight="bold", pad=12, color="#0f172a")
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=10, color="#334155")
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=10, color="#334155")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#cbd5e1")
    ax.spines["bottom"].set_color("#cbd5e1")
    ax.grid(axis="y", linestyle="--", alpha=0.45, color="#cbd5e1")
    ax.set_axisbelow(True)


def run_eda(df: pd.DataFrame, save: bool = True) -> dict[str, Any]:
    """Compute EDA insights and generate publication-ready charts."""
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    work = df.copy()
    work["ChurnFlag"] = (work[TARGET_COLUMN] == "Yes").astype(int)

    total_customers = int(len(work))
    churned_count = int(work["ChurnFlag"].sum())
    retained_count = total_customers - churned_count
    churn_rate_pct = round(churned_count / total_customers * 100.0, 2)

    contract_rates = (
        work.groupby("Contract")["ChurnFlag"]
        .agg(["count", "mean"])
        .rename(columns={"mean": "churn_rate"})
    )
    contract_summary = {
        idx: {
            "count": int(row["count"]),
            "churn_rate_pct": round(float(row["churn_rate"]) * 100.0, 2),
        }
        for idx, row in contract_rates.iterrows()
    }

    internet_rates = (
        work.groupby("InternetService")["ChurnFlag"]
        .agg(["count", "mean"])
        .rename(columns={"mean": "churn_rate"})
    )
    internet_summary = {
        idx: {
            "count": int(row["count"]),
            "churn_rate_pct": round(float(row["churn_rate"]) * 100.0, 2),
        }
        for idx, row in internet_rates.iterrows()
    }

    payment_rates = (
        work.groupby("PaymentMethod")["ChurnFlag"]
        .agg(["count", "mean"])
        .rename(columns={"mean": "churn_rate"})
    )
    payment_summary = {
        idx: {
            "count": int(row["count"]),
            "churn_rate_pct": round(float(row["churn_rate"]) * 100.0, 2),
        }
        for idx, row in payment_rates.iterrows()
    }

    numeric_stats = {
        "avg_tenure_retained": round(
            float(work.loc[work["ChurnFlag"] == 0, "Tenure"].mean()), 2
        ),
        "avg_tenure_churned": round(
            float(work.loc[work["ChurnFlag"] == 1, "Tenure"].mean()), 2
        ),
        "avg_monthly_retained": round(
            float(work.loc[work["ChurnFlag"] == 0, "MonthlyCharges"].mean()), 2
        ),
        "avg_monthly_churned": round(
            float(work.loc[work["ChurnFlag"] == 1, "MonthlyCharges"].mean()), 2
        ),
        "avg_tickets_retained": round(
            float(work.loc[work["ChurnFlag"] == 0, "SupportTickets"].mean()), 2
        ),
        "avg_tickets_churned": round(
            float(work.loc[work["ChurnFlag"] == 1, "SupportTickets"].mean()), 2
        ),
    }

    # Numeric correlations with ChurnFlag
    num_cols = [
        "Tenure",
        "MonthlyCharges",
        "TotalCharges",
        "SupportTickets",
        "SeniorCitizen",
        "ServiceCount",
        "AvgChargePerMonth",
        "ChargesToTenureRatio",
    ]
    corr_series = (
        work[num_cols + ["ChurnFlag"]].corr()["ChurnFlag"].drop("ChurnFlag").sort_values()
    )
    correlations = {col: round(float(val), 4) for col, val in corr_series.items()}

    if save:
        _plot_churn_distribution(retained_count, churned_count, churn_rate_pct)
        _plot_categorical_churn(work)
        _plot_tenure_and_charges(work)
        _plot_correlations(corr_series)

    summary: dict[str, Any] = {
        "total_customers": total_customers,
        "retained_count": retained_count,
        "churned_count": churned_count,
        "churn_rate_pct": churn_rate_pct,
        "contract_churn": contract_summary,
        "internet_churn": internet_summary,
        "payment_churn": payment_summary,
        "numeric_comparison": numeric_stats,
        "correlations": correlations,
        "key_findings": [
            (
                f"Month-to-month customers churn at "
                f"{contract_summary.get('Month-to-month', {}).get('churn_rate_pct', 0)}% "
                f"compared to {contract_summary.get('Two year', {}).get('churn_rate_pct', 0)}% "
                "for two-year contracts."
            ),
            (
                f"Churned customers stay an average of {numeric_stats['avg_tenure_churned']} months "
                f"vs {numeric_stats['avg_tenure_retained']} months for retained customers."
            ),
            (
                f"Churned customers pay higher average monthly charges "
                f"(${numeric_stats['avg_monthly_churned']} vs ${numeric_stats['avg_monthly_retained']}) "
                f"and log more support tickets ({numeric_stats['avg_tickets_churned']} vs "
                f"{numeric_stats['avg_tickets_retained']})."
            ),
        ],
    }

    if save:
        EDA_SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
        EDA_SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return summary


def _plot_churn_distribution(retained: int, churned: int, churn_rate_pct: float) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4.4), dpi=150)
    labels = ["Retained (No Churn)", "Churned (Yes)"]
    counts = [retained, churned]
    colors = [PALETTE["no_churn"], PALETTE["churn"]]

    bars = ax.bar(labels, counts, color=colors, width=0.52, edgecolor="none")
    _configure_axes(
        ax,
        f"Overall Customer Churn Distribution ({churn_rate_pct}% Churn Rate)",
        ylabel="Number of Customers",
    )

    total = retained + churned
    for bar, count in zip(bars, counts):
        pct = count / total * 100.0
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + total * 0.015,
            f"{count:,}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
            color="#0f172a",
        )
    ax.set_ylim(0, max(counts) * 1.18)
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "churn_distribution.png")
    plt.close(fig)


def _plot_categorical_churn(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=150)

    for ax, col, title in [
        (axes[0], "Contract", "Churn Rate by Contract Type"),
        (axes[1], "InternetService", "Churn Rate by Internet Service"),
    ]:
        rates = (df.groupby(col)["ChurnFlag"].mean() * 100.0).sort_values(ascending=False)
        bars = ax.bar(
            rates.index.astype(str),
            rates.values,
            color=["#ef4444", "#f59e0b", "#10b981"][: len(rates)],
            width=0.52,
        )
        _configure_axes(ax, title, ylabel="Churn Rate (%)")
        for bar, val in zip(bars, rates.values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1.2,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold",
                color="#0f172a",
            )
        ax.set_ylim(0, max(rates.values) * 1.22)

    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "churn_by_segment.png")
    plt.close(fig)


def _plot_tenure_and_charges(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=150)

    retained = df[df["ChurnFlag"] == 0]
    churned = df[df["ChurnFlag"] == 1]

    # Tenure histogram
    axes[0].hist(
        retained["Tenure"],
        bins=18,
        alpha=0.65,
        label="No Churn",
        color=PALETTE["no_churn"],
        density=True,
    )
    axes[0].hist(
        churned["Tenure"],
        bins=18,
        alpha=0.65,
        label="Churn",
        color=PALETTE["churn"],
        density=True,
    )
    _configure_axes(axes[0], "Tenure Distribution by Churn", "Tenure (Months)", "Density")
    axes[0].legend(frameon=False)

    # Monthly Charges histogram
    axes[1].hist(
        retained["MonthlyCharges"],
        bins=18,
        alpha=0.65,
        label="No Churn",
        color=PALETTE["no_churn"],
        density=True,
    )
    axes[1].hist(
        churned["MonthlyCharges"],
        bins=18,
        alpha=0.65,
        label="Churn",
        color=PALETTE["churn"],
        density=True,
    )
    _configure_axes(
        axes[1],
        "Monthly Charges Distribution by Churn",
        "Monthly Charges ($)",
        "Density",
    )
    axes[1].legend(frameon=False)

    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "tenure_charges_distribution.png")
    plt.close(fig)


def _plot_correlations(corr_series: pd.Series) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=150)
    colors = [PALETTE["churn"] if v > 0 else PALETTE["no_churn"] for v in corr_series.values]
    bars = ax.barh(corr_series.index, corr_series.values, color=colors, height=0.6)
    _configure_axes(
        ax,
        "Numeric Feature Correlation with Customer Churn",
        xlabel="Pearson Correlation Coefficient",
    )
    ax.grid(axis="x", linestyle="--", alpha=0.45, color="#cbd5e1")
    ax.grid(axis="y", visible=False)
    ax.axvline(0, color="#64748b", linewidth=1.0)

    for bar, val in zip(bars, corr_series.values):
        offset = 0.015 if val >= 0 else -0.015
        ha = "left" if val >= 0 else "right"
        ax.text(
            val + offset,
            bar.get_y() + bar.get_height() / 2,
            f"{val:+.2f}",
            va="center",
            ha=ha,
            fontsize=9,
            color="#0f172a",
        )
    xlim = max(abs(corr_series.min()), abs(corr_series.max())) + 0.14
    ax.set_xlim(-xlim, xlim)
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "feature_correlations.png")
    plt.close(fig)
