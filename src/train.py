"""Model training, evaluation, comparison, and artifact persistence."""

from __future__ import annotations

import json
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.config import (
    CATEGORICAL_FEATURES,
    CHARTS_DIR,
    LOGISTIC_MODEL_PATH,
    METRICS_PATH,
    MODELS_DIR,
    NUMERIC_FEATURES,
    RANDOM_STATE,
    TARGET_COLUMN,
    TEST_SIZE,
    TREE_MODEL_PATH,
)
from src.data_generator import generate_raw_dataset
from src.eda import run_eda
from src.preprocessing import build_preprocessor, clean_dataset


def _evaluate_model(
    name: str,
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray]:
    """Fit pipeline, evaluate test metrics and 5-fold CV ROC-AUC."""
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_auc = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="roc_auc")

    cm = confusion_matrix(y_test, y_pred)
    metrics = {
        "model_name": name,
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "cv_roc_auc_mean": round(float(cv_auc.mean()), 4),
        "cv_roc_auc_std": round(float(cv_auc.std()), 4),
        "confusion_matrix": cm.tolist(),
    }
    return metrics, y_pred, y_prob, cm


def _extract_feature_importance(
    logistic_pipe: Pipeline, tree_pipe: Pipeline
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Extract top Logistic Regression coefficients and Decision Tree feature importances."""
    feature_names = logistic_pipe.named_steps["preprocessor"].get_feature_names_out()
    clean_names = [name.replace("num__", "").replace("cat__", "") for name in feature_names]

    coefs = logistic_pipe.named_steps["classifier"].coef_[0]
    lr_items = sorted(
        [
            {"feature": fname, "coefficient": round(float(c), 4), "abs_val": abs(float(c))}
            for fname, c in zip(clean_names, coefs)
        ],
        key=lambda x: x["abs_val"],
        reverse=True,
    )[:12]

    tree_names = tree_pipe.named_steps["preprocessor"].get_feature_names_out()
    clean_tree_names = [name.replace("num__", "").replace("cat__", "") for name in tree_names]
    importances = tree_pipe.named_steps["classifier"].feature_importances_
    dt_items = sorted(
        [
            {"feature": fname, "importance": round(float(imp), 4)}
            for fname, imp in zip(clean_tree_names, importances)
            if imp > 0
        ],
        key=lambda x: x["importance"],
        reverse=True,
    )[:12]

    return lr_items, dt_items


def _plot_roc_curves(
    y_test: np.ndarray,
    lr_prob: np.ndarray,
    dt_prob: np.ndarray,
    lr_auc: float,
    dt_auc: float,
) -> None:
    fpr_lr, tpr_lr, _ = roc_curve(y_test, lr_prob)
    fpr_dt, tpr_dt, _ = roc_curve(y_test, dt_prob)

    fig, ax = plt.subplots(figsize=(6.8, 4.8), dpi=150)
    ax.plot(fpr_lr, tpr_lr, color="#2563eb", lw=2.3, label=f"Logistic Regression (AUC = {lr_auc:.3f})")
    ax.plot(fpr_dt, tpr_dt, color="#f59e0b", lw=2.3, label=f"Decision Tree (AUC = {dt_auc:.3f})")
    ax.plot([0, 1], [0, 1], color="#94a3b8", lw=1.2, linestyle="--", label="Random Baseline")

    ax.set_title("ROC Curve Comparison", fontsize=12, fontweight="bold", pad=10, color="#0f172a")
    ax.set_xlabel("False Positive Rate", fontsize=10, color="#334155")
    ax.set_ylabel("True Positive Rate", fontsize=10, color="#334155")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(alpha=0.35, linestyle="--")
    ax.legend(loc="lower right", frameon=False)
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "roc_comparison.png")
    plt.close(fig)


def _plot_confusion_matrices(cm_lr: np.ndarray, cm_dt: np.ndarray) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), dpi=150)
    labels = ["No Churn", "Churn"]

    for ax, cm, title, cmap in [
        (axes[0], cm_lr, "Logistic Regression Confusion Matrix", "Blues"),
        (axes[1], cm_dt, "Decision Tree Confusion Matrix", "Oranges"),
    ]:
        ax.imshow(cm, interpolation="nearest", cmap=cmap)
        ax.set_title(title, fontsize=11, fontweight="bold", pad=10, color="#0f172a")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(labels)
        ax.set_yticklabels(labels)
        ax.set_ylabel("Actual")
        ax.set_xlabel("Predicted")

        thresh = cm.max() / 2.0
        for i in range(2):
            for j in range(2):
                ax.text(
                    j,
                    i,
                    f"{cm[i, j]:,}",
                    ha="center",
                    va="center",
                    fontsize=12,
                    fontweight="bold",
                    color="white" if cm[i, j] > thresh else "#0f172a",
                )

    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "confusion_matrices.png")
    plt.close(fig)


def _plot_feature_importance(
    lr_items: list[dict[str, Any]], dt_items: list[dict[str, Any]]
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0), dpi=150)

    # Logistic Regression Coefficients
    lr_rev = list(reversed(lr_items[:10]))
    lr_labels = [item["feature"] for item in lr_rev]
    lr_vals = [item["coefficient"] for item in lr_rev]
    lr_colors = ["#ef4444" if v > 0 else "#10b981" for v in lr_vals]
    axes[0].barh(lr_labels, lr_vals, color=lr_colors, height=0.6)
    axes[0].axvline(0, color="#64748b", lw=1)
    axes[0].set_title(
        "Logistic Regression Top Drivers (Log-Odds)",
        fontsize=11,
        fontweight="bold",
        color="#0f172a",
    )
    axes[0].set_xlabel("Coefficient (+ Increases Churn, - Reduces Churn)")
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    # Decision Tree Importances
    dt_rev = list(reversed(dt_items[:10]))
    dt_labels = [item["feature"] for item in dt_rev]
    dt_vals = [item["importance"] for item in dt_rev]
    axes[1].barh(dt_labels, dt_vals, color="#f59e0b", height=0.6)
    axes[1].set_title(
        "Decision Tree Top Feature Importances",
        fontsize=11,
        fontweight="bold",
        color="#0f172a",
    )
    axes[1].set_xlabel("Gini Importance")
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "feature_importance.png")
    plt.close(fig)


def run_training_pipeline() -> dict[str, Any]:
    """Run full data generation, cleaning, EDA, model training, and evaluation."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    raw_df = generate_raw_dataset(save=True)
    clean_df, cleaning_report = clean_dataset(raw_df, save=True)
    eda_summary = run_eda(clean_df, save=True)

    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X = clean_df[feature_cols]
    y = (clean_df[TARGET_COLUMN] == "Yes").astype(int).to_numpy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    logistic_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )

    tree_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "classifier",
                DecisionTreeClassifier(
                    max_depth=6,
                    min_samples_split=20,
                    min_samples_leaf=10,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )

    lr_metrics, _, lr_prob, cm_lr = _evaluate_model(
        "Logistic Regression", logistic_pipeline, X_train, y_train, X_test, y_test
    )
    dt_metrics, _, dt_prob, cm_dt = _evaluate_model(
        "Decision Tree", tree_pipeline, X_train, y_train, X_test, y_test
    )

    lr_drivers, dt_drivers = _extract_feature_importance(logistic_pipeline, tree_pipeline)

    _plot_roc_curves(y_test, lr_prob, dt_prob, lr_metrics["roc_auc"], dt_metrics["roc_auc"])
    _plot_confusion_matrices(cm_lr, cm_dt)
    _plot_feature_importance(lr_drivers, dt_drivers)

    joblib.dump(logistic_pipeline, LOGISTIC_MODEL_PATH)
    joblib.dump(tree_pipeline, TREE_MODEL_PATH)

    best_model = (
        "logistic_regression"
        if lr_metrics["roc_auc"] >= dt_metrics["roc_auc"]
        else "decision_tree"
    )

    payload = {
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "best_model": best_model,
        "models": {
            "logistic_regression": lr_metrics,
            "decision_tree": dt_metrics,
        },
        "feature_drivers": {
            "logistic_regression": lr_drivers,
            "decision_tree": dt_drivers,
        },
        "cleaning_report": cleaning_report,
        "eda_summary": eda_summary,
    }

    METRICS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    results = run_training_pipeline()
    lr = results["models"]["logistic_regression"]
    dt = results["models"]["decision_tree"]
    print(f"Logistic Regression -> Acc: {lr['accuracy']}, F1: {lr['f1_score']}, ROC-AUC: {lr['roc_auc']}")
    print(f"Decision Tree       -> Acc: {dt['accuracy']}, F1: {dt['f1_score']}, ROC-AUC: {dt['roc_auc']}")
