"""Peakflo expense classification package."""

from .config import EmbeddingConfig, HybridModelConfig, SplitConfig, VendorPriorConfig
from .data import (
    CANONICAL_TARGET_COL,
    RAW_TARGET_COL,
    add_canonical_target,
    build_dataset_summary,
    load_expense_data,
)
from .evaluation import (
    SplitEvaluationResult,
    build_metrics_table,
    confidence_coverage_table,
    evaluate_split,
    per_class_metrics,
    top_confusions,
)
from .features import EmbeddingEncoder, add_model_features, amount_feature_columns
from .models import HybridExpenseClassifier
from .splits import make_group_holdout_split, make_stratified_row_split

__all__ = [
    "CANONICAL_TARGET_COL",
    "RAW_TARGET_COL",
    "EmbeddingConfig",
    "EmbeddingEncoder",
    "HybridExpenseClassifier",
    "HybridModelConfig",
    "SplitConfig",
    "SplitEvaluationResult",
    "VendorPriorConfig",
    "add_canonical_target",
    "add_model_features",
    "amount_feature_columns",
    "build_dataset_summary",
    "build_metrics_table",
    "confidence_coverage_table",
    "evaluate_split",
    "load_expense_data",
    "make_group_holdout_split",
    "make_stratified_row_split",
    "per_class_metrics",
    "top_confusions",
]
