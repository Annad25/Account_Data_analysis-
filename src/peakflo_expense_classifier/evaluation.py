"""Evaluation helpers for the hybrid model."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)

from .config import HybridModelConfig
from .models import HybridExpenseClassifier
from .splits import SplitResult


@dataclass
class SplitEvaluationResult:
    """Everything needed to report one split evaluation."""

    split_name: str
    target_col: str
    train_index: np.ndarray
    test_index: np.ndarray
    metrics: dict[str, float | int | str]
    predictions: pd.DataFrame
    model: HybridExpenseClassifier


def evaluate_split(
    df: pd.DataFrame,
    embeddings: np.ndarray,
    split: SplitResult,
    target_col: str,
    model_config: HybridModelConfig,
) -> SplitEvaluationResult:
    """Train on one split and evaluate on its held-out partition."""

    train_df = df.loc[split.train_index].copy()
    test_df = df.loc[split.test_index].copy()
    train_embeddings = embeddings[split.train_index]
    test_embeddings = embeddings[split.test_index]

    model = HybridExpenseClassifier(model_config)
    model.fit(train_df, train_embeddings, target_col=target_col)

    prediction_frame = model.predict(test_df, test_embeddings).frame
    prediction_frame["truth"] = test_df[target_col].values
    prediction_frame["is_correct"] = prediction_frame["prediction"] == prediction_frame["truth"]

    metrics = build_metric_dict(
        y_true=prediction_frame["truth"].to_numpy(),
        y_pred=prediction_frame["prediction"].to_numpy(),
        confidence=prediction_frame["confidence"].to_numpy(),
        vendor_prior_applied=prediction_frame["vendor_prior_applied"].to_numpy(),
        needs_review=prediction_frame["needs_review"].to_numpy(),
        split_name=split.split_name,
        target_col=target_col,
        test_size=len(test_df),
        n_test_classes=test_df[target_col].nunique(),
    )

    return SplitEvaluationResult(
        split_name=split.split_name,
        target_col=target_col,
        train_index=split.train_index,
        test_index=split.test_index,
        metrics=metrics,
        predictions=prediction_frame.join(
            test_df[["vendorId", "oid", "itemName", "itemTotalAmount"]]
        ),
        model=model,
    )


def build_metric_dict(
    *,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    confidence: np.ndarray,
    vendor_prior_applied: np.ndarray,
    needs_review: np.ndarray,
    split_name: str,
    target_col: str,
    test_size: int,
    n_test_classes: int,
) -> dict[str, float | int | str]:
    """Build a compact metric dictionary for reporting tables."""

    return {
        "split_name": split_name,
        "target_col": target_col,
        "test_size": int(test_size),
        "test_classes": int(n_test_classes),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_precision": float(
            precision_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "weighted_recall": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "mean_confidence": float(np.mean(confidence)),
        "median_confidence": float(np.median(confidence)),
        "vendor_prior_rate": float(np.mean(vendor_prior_applied)),
        "review_rate": float(np.mean(needs_review)),
    }


def build_metrics_table(results: list[SplitEvaluationResult]) -> pd.DataFrame:
    """Stack multiple split results into one reporting table."""

    return pd.DataFrame([result.metrics for result in results]).sort_values(
        ["target_col", "split_name"]
    )


def per_class_metrics(result: SplitEvaluationResult) -> pd.DataFrame:
    """Return per-class precision, recall, f1, and support for one result."""

    report = classification_report(
        result.predictions["truth"],
        result.predictions["prediction"],
        output_dict=True,
        zero_division=0,
    )

    rows = []
    for label, metrics in report.items():
        if label in {"accuracy", "macro avg", "weighted avg"}:
            continue
        rows.append(
            {
                "label": label,
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1_score": metrics["f1-score"],
                "support": int(metrics["support"]),
            }
        )

    return pd.DataFrame(rows).sort_values(["support", "f1_score"], ascending=[False, False])


def confidence_coverage_table(result: SplitEvaluationResult) -> pd.DataFrame:
    """Compute accuracy at progressively stricter confidence thresholds."""

    thresholds = np.arange(0.50, 0.96, 0.05)
    rows = []

    for threshold in thresholds:
        mask = result.predictions["confidence"] >= threshold
        covered = int(mask.sum())
        accuracy = float(result.predictions.loc[mask, "is_correct"].mean()) if covered else np.nan
        rows.append(
            {
                "threshold": float(threshold),
                "coverage": covered / len(result.predictions),
                "accuracy": accuracy,
                "count": covered,
            }
        )

    return pd.DataFrame(rows)


def top_confusions(result: SplitEvaluationResult, top_n: int = 10) -> pd.DataFrame:
    """Return the most common confusion pairs."""

    errors = result.predictions.loc[~result.predictions["is_correct"]]
    if errors.empty:
        return pd.DataFrame(columns=["truth", "prediction", "count"])

    return (
        errors.groupby(["truth", "prediction"])
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )
