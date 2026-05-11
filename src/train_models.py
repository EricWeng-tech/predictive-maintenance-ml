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
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit, StratifiedKFold, cross_val_score, train_test_split

try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None

try:
    from lightgbm import LGBMClassifier
except ImportError:
    LGBMClassifier = None


FEATURES = [f"metric{i}" for i in range(1, 10)]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train predictive-maintenance classifiers.")
    parser.add_argument("--data", type=Path, default=Path("data/maintenance_prediction.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument(
        "--split",
        choices=["group", "row"],
        default="group",
        help="Use device-level group split by default to reduce leakage.",
    )
    return parser.parse_args()


def choose_threshold(y_true, y_proba) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, y_proba)
    f1_scores = 2 * precision * recall / (precision + recall + 1e-12)
    if len(thresholds) == 0:
        return 0.5
    best_idx = int(np.nanargmax(f1_scores[:-1]))
    return float(thresholds[best_idx])


def evaluate_model(
    y_true,
    y_proba,
    model_name: str,
    threshold: float = 0.5,
) -> dict[str, float | str]:
    y_pred = (y_proba >= threshold).astype(int)
    return {
        "Model": model_name,
        "Threshold": threshold,
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1-Score": f1_score(y_true, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_true, y_proba),
        "PR-AUC": average_precision_score(y_true, y_proba),
    }


def plot_model_comparison(results_df: pd.DataFrame, output_dir: Path) -> None:
    metrics = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC", "PR-AUC"]
    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(results_df))
    width = 0.12

    for i, metric in enumerate(metrics):
        ax.bar(x + i * width, results_df[metric], width, label=metric)

    ax.set_xlabel("Model")
    ax.set_ylabel("Score")
    ax.set_title("Model Comparison - All Metrics")
    ax.set_xticks(x + width * 2.5)
    ax.set_xticklabels(results_df["Model"])
    ax.set_ylim(0, 1.1)
    ax.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "model_comparison.png", dpi=150)
    plt.close()


def plot_precision_recall_curves(curves: dict[str, tuple[pd.Series, np.ndarray]], output_dir: Path) -> None:
    plt.figure(figsize=(8, 6))
    for model_name, (y_true, y_proba) in curves.items():
        precision, recall, _ = precision_recall_curve(y_true, y_proba)
        ap = average_precision_score(y_true, y_proba)
        plt.plot(recall, precision, linewidth=2, label=f"{model_name} (AP={ap:.3f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "precision_recall_curve.png", dpi=150)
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

    if args.split == "group":
        splitter = GroupShuffleSplit(
            n_splits=1,
            test_size=args.test_size,
            random_state=args.random_state,
        )
        train_idx, test_idx = next(splitter.split(X, y, groups=df["device"]))
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=args.test_size,
            random_state=args.random_state,
            stratify=y,
        )

    n_estimators_range = [50, 100, 200, 400, 600]
    recall_scores = []
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.random_state)
    for n_estimators in n_estimators_range:
        model = RandomForestClassifier(
            n_estimators=n_estimators,
            random_state=args.random_state,
            class_weight="balanced",
        )
        scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="recall")
        recall_scores.append(scores.mean())

    best_n = n_estimators_range[int(np.argmax(recall_scores))]
    rf_model = RandomForestClassifier(
        n_estimators=best_n,
        random_state=args.random_state,
        class_weight="balanced",
    )
    rf_model.fit(X_train, y_train)
    rf_proba = rf_model.predict_proba(X_test)[:, 1]
    rf_threshold = choose_threshold(y_test, rf_proba)

    results = [evaluate_model(y_test, rf_proba, "Random Forest", rf_threshold)]
    curves = {"Random Forest": (y_test, rf_proba)}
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
        xgb_proba = xgb_model.predict_proba(X_test)[:, 1]
        xgb_threshold = choose_threshold(y_test, xgb_proba)
        results.append(evaluate_model(y_test, xgb_proba, "XGBoost", xgb_threshold))
        curves["XGBoost"] = (y_test, xgb_proba)
        plot_feature_importance(
            xgb_model,
            args.output_dir,
            "xgb_feature_importance.png",
            "XGBoost Feature Importance",
        )
    else:
        print("xgboost is not installed; skipping the XGBoost model.")

    if LGBMClassifier is not None:
        scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
        lgbm_model = LGBMClassifier(
            n_estimators=500,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=args.random_state,
            scale_pos_weight=scale_pos_weight,
            verbose=-1,
        )
        lgbm_model.fit(X_train, y_train)
        lgbm_proba = lgbm_model.predict_proba(X_test)[:, 1]
        lgbm_threshold = choose_threshold(y_test, lgbm_proba)
        results.append(evaluate_model(y_test, lgbm_proba, "LightGBM (experimental)", lgbm_threshold))
        curves["LightGBM (experimental)"] = (y_test, lgbm_proba)
        plot_feature_importance(
            lgbm_model,
            args.output_dir,
            "lgbm_feature_importance.png",
            "LightGBM Feature Importance",
        )
    else:
        print("lightgbm is not installed; skipping the LightGBM model.")

    results_df = pd.DataFrame(results)
    results_df.to_csv(args.output_dir / "model_metrics.csv", index=False)
    plot_model_comparison(results_df, args.output_dir)
    plot_precision_recall_curves(curves, args.output_dir)
    print(results_df.to_string(index=False))


if __name__ == "__main__":
    main()
