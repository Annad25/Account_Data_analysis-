"""Data loading and dataset-level summaries."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

RAW_TARGET_COL = "accountName"
CANONICAL_TARGET_COL = "accountNameCanonical"


def load_expense_data(path: str | Path) -> pd.DataFrame:
    """Load the Peakflo JSON export into a flat DataFrame."""

    data_path = Path(path)
    with data_path.open("r", encoding="utf-8") as handle:
        raw_data = json.load(handle)

    df = pd.DataFrame(raw_data)
    df["oid"] = df["_id"].apply(lambda value: value["$oid"])
    return df.drop(columns=["_id"]).copy()


def add_canonical_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Resolve account-name noise using the majority name for each accountId."""

    df_out = df.copy()
    normalization_rows = []

    for account_id, subset in df_out.groupby("accountId"):
        label_counts = subset[RAW_TARGET_COL].value_counts()
        canonical_label = label_counts.index[0]
        df_out.loc[df_out["accountId"] == account_id, CANONICAL_TARGET_COL] = canonical_label

        if len(label_counts) > 1:
            normalization_rows.append(
                {
                    "accountId": account_id,
                    "canonical_label": canonical_label,
                    "n_labels": int(len(label_counts)),
                    "records_affected": int((subset[RAW_TARGET_COL] != canonical_label).sum()),
                    "label_breakdown": " | ".join(
                        f"{label} ({count})" for label, count in label_counts.items()
                    ),
                }
            )

    report = pd.DataFrame(
        normalization_rows,
        columns=[
            "accountId",
            "canonical_label",
            "n_labels",
            "records_affected",
            "label_breakdown",
        ],
    )
    if not report.empty:
        report = report.sort_values(["records_affected", "accountId"], ascending=[False, True])
    return df_out, report


def build_dataset_summary(df: pd.DataFrame) -> dict[str, float | int]:
    """Compute high-signal dataset summary numbers for reporting."""

    duplicate_oid_sizes = df.groupby("oid").size()
    account_counts = df[RAW_TARGET_COL].value_counts()

    return {
        "records": int(len(df)),
        "vendors": int(df["vendorId"].nunique()),
        "account_ids": int(df["accountId"].nunique()),
        "account_names": int(df[RAW_TARGET_COL].nunique()),
        "duplicate_oid_groups": int((duplicate_oid_sizes > 1).sum()),
        "records_in_duplicate_oid_groups": int(duplicate_oid_sizes.loc[duplicate_oid_sizes > 1].sum()),
        "classes_leq_5": int((account_counts <= 5).sum()),
        "singleton_classes": int((account_counts == 1).sum()),
        "negative_amounts": int((df["itemTotalAmount"] < 0).sum()),
        "zero_amounts": int((df["itemTotalAmount"] == 0).sum()),
        "amount_min": float(df["itemTotalAmount"].min()),
        "amount_median": float(df["itemTotalAmount"].median()),
        "amount_max": float(df["itemTotalAmount"].max()),
    }
