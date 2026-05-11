#!/usr/bin/env python3
"""Train baseline predictive-maintenance models on device telemetry data."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import cross_val_score, train_test_split

try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None


FEATURES = [f"metric{i}" for i in range(1, 10)]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train predictive-maintenance classifiers.")
    parser.add_argument("--data", type=Path, default=Path("data/maintenance_prediction.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--test-size", type=float, default=0.2)
    return parser.parse_args()


def evaluate_model(y_true, y_pred, y_proba, model_name: str) -> dict[str, float | str]:
    return {
        "Model": model_name,
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1-Score": f1_score(y_true, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_true, y_proba),
    }


def plot_model_comparison(results_df: pd.DataFrame, output_dir: Path) -> None:
    metrics = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(results_df))
    width = 0.15

    for i, metric in enumerate(metrics):
        ax.bar(x + i * width, results_df[metric], width, label=metric)

    ax.set_xlabel("Model")
    ax.set_ylabel("Score")
    ax.set_title("Model Comparison - All Metrics")
    ax.set_xticks(x + width * 2)
    ax.set_xticklabels(results_df["Model"])
    ax.set_ylim(0, 1.1)
    ax.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "model_comparison.png", dpi=150)
    plt.close()


def plot_feature_importance(model, output_dir: Path, filename: str, title: str) -> None:
    importance_df = (
        pd.DataFrame({"Feature": FEATURES, "Importance": model.feature_importances_})
        .sort_values("Importance", ascending=False)
    )
    plt.figure(figsize=(10, 6))
    sns.barplot(x="Importance", y="Feature", data=importance_df, palette="viridis")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(output_dir / filename, dpi=150)
    plt.close()


def main() -> None:
    args = parse_args()
    if not args.data.exists():
        raise FileNotFoundError(
            f"Could not find {args.data}. See data/README.md for dataset instructions."
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.data)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    X = df[FEATURES]
    y = df["failure"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=args.test_size,
        random_state=args.random_state,
        stratify=y,
    )

    n_estimators_range = [50, 100, 200, 400, 600]
    recall_scores = []
    for n_estimators in n_estimators_range:
        model = RandomForestClassifier(
            n_estimators=n_estimators,
            random_state=args.random_state,
            class_weight="balanced",
        )
        scores = cross_val_score(model, X_train, y_train, cv=5, scoring="recall")
        recall_scores.append(scores.mean())

    best_n = n_estimators_range[int(np.argmax(recall_scores))]
    rf_model = RandomForestClassifier(
        n_estimators=best_n,
        random_state=args.random_state,
        class_weight="balanced",
    )
    rf_model.fit(X_train, y_train)
    rf_pred = rf_model.predict(X_test)
    rf_proba = rf_model.predict_proba(X_test)[:, 1]

    results = [evaluate_model(y_test, rf_pred, rf_proba, "Random Forest")]
    plot_feature_importance(
        rf_model,
        args.output_dir,
        "rf_feature_importance.png",
        f"Random Forest Feature Importance (n_estimators={best_n})",
    )

    if XGBClassifier is not None:
        scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
        xgb_model = XGBClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.8,
            random_state=args.random_state,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            verbosity=0,
        )
        xgb_model.fit(X_train, y_train)
        xgb_pred = xgb_model.predict(X_test)
        xgb_proba = xgb_model.predict_proba(X_test)[:, 1]
        results.append(evaluate_model(y_test, xgb_pred, xgb_proba, "XGBoost"))
        plot_feature_importance(
            xgb_model,
            args.output_dir,
            "xgb_feature_importance.png",
            "XGBoost Feature Importance",
        )
    else:
        print("xgboost is not installed; skipping the XGBoost model.")

    results_df = pd.DataFrame(results)
    results_df.to_csv(args.output_dir / "model_metrics.csv", index=False)
    plot_model_comparison(results_df, args.output_dir)
    print(results_df.to_string(index=False))


if __name__ == "__main__":
    main()
