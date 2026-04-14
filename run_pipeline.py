"""Train and evaluate the Peakflo hybrid classifier."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from peakflo_expense_classifier import (  # noqa: E402
    CANONICAL_TARGET_COL,
    RAW_TARGET_COL,
    EmbeddingConfig,
    HybridModelConfig,
    SplitConfig,
    add_canonical_target,
    add_model_features,
    build_dataset_summary,
    build_metrics_table,
    evaluate_split,
    load_expense_data,
    make_group_holdout_split,
    make_stratified_row_split,
    per_class_metrics,
    top_confusions,
)
from peakflo_expense_classifier.features import EmbeddingEncoder  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", type=Path, default=Path("accounts-bills.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--cache-path", type=Path, default=Path("embeddings_cache.pkl"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    df = load_expense_data(args.data_path)
    df, normalization_report = add_canonical_target(df)
    df = add_model_features(df)

    embedding_encoder = EmbeddingEncoder(EmbeddingConfig(cache_path=args.cache_path))
    embeddings = embedding_encoder.encode(df["text_clean"].tolist())

    split_config = SplitConfig()
    model_config = HybridModelConfig()

    canonical_row_result = evaluate_split(
        df,
        embeddings,
        make_stratified_row_split(df, CANONICAL_TARGET_COL, split_config),
        target_col=CANONICAL_TARGET_COL,
        model_config=model_config,
    )
    canonical_oid_result = evaluate_split(
        df,
        embeddings,
        make_group_holdout_split(df, CANONICAL_TARGET_COL, "oid", split_config),
        target_col=CANONICAL_TARGET_COL,
        model_config=model_config,
    )
    canonical_vendor_result = evaluate_split(
        df,
        embeddings,
        make_group_holdout_split(df, CANONICAL_TARGET_COL, "vendorId", split_config),
        target_col=CANONICAL_TARGET_COL,
        model_config=model_config,
    )
    raw_row_result = evaluate_split(
        df,
        embeddings,
        make_stratified_row_split(df, RAW_TARGET_COL, split_config),
        target_col=RAW_TARGET_COL,
        model_config=model_config,
    )

    metrics_table = build_metrics_table(
        [canonical_row_result, canonical_oid_result, canonical_vendor_result, raw_row_result]
    )
    metrics_path = args.output_dir / "metrics_summary.csv"
    metrics_table.to_csv(metrics_path, index=False)

    normalization_path = args.output_dir / "label_normalization_report.csv"
    normalization_report.to_csv(normalization_path, index=False)

    predictions_path = args.output_dir / "canonical_row_predictions.csv"
    canonical_row_result.predictions.to_csv(predictions_path, index=False)

    per_class_path = args.output_dir / "canonical_row_per_class_metrics.csv"
    per_class_metrics(canonical_row_result).to_csv(per_class_path, index=False)

    confusions_path = args.output_dir / "canonical_row_top_confusions.csv"
    top_confusions(canonical_row_result, top_n=25).to_csv(confusions_path, index=False)

    summary = build_dataset_summary(df)
    summary["canonical_row_accuracy"] = canonical_row_result.metrics["accuracy"]
    summary["raw_row_accuracy"] = raw_row_result.metrics["accuracy"]
    summary_path = args.output_dir / "run_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("Dataset summary:")
    print(json.dumps(summary, indent=2))
    print("\nMetrics summary:")
    print(metrics_table.to_string(index=False))
    print(f"\nSaved metrics to {metrics_path}")
    print(f"Saved normalization report to {normalization_path}")
    print(f"Saved canonical row predictions to {predictions_path}")
    print(f"Saved per-class metrics to {per_class_path}")
    print(f"Saved top confusions to {confusions_path}")


if __name__ == "__main__":
    main()
