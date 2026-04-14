"""Leak-aware train/test split helpers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from .config import SplitConfig


@dataclass(frozen=True)
class SplitResult:
    """Holds train/test row indices for a single split."""

    train_index: np.ndarray
    test_index: np.ndarray
    split_name: str


def make_stratified_row_split(
    df: pd.DataFrame,
    target_col: str,
    config: SplitConfig,
) -> SplitResult:
    """Create a row-level stratified split while keeping singleton labels in train."""

    target_counts = df[target_col].value_counts()
    rare_labels = set(target_counts[target_counts < 2].index)
    rare_mask = df[target_col].isin(rare_labels)

    splittable = df.loc[~rare_mask]
    rare_index = df.index[rare_mask].to_numpy()

    train_idx, test_idx = train_test_split(
        splittable.index.to_numpy(),
        test_size=config.test_size,
        random_state=config.random_state,
        stratify=splittable[target_col],
    )

    train_idx = np.concatenate([train_idx, rare_index])
    return SplitResult(train_index=train_idx, test_index=np.asarray(test_idx), split_name="row_stratified")


def make_group_holdout_split(
    df: pd.DataFrame,
    target_col: str,
    group_col: str,
    config: SplitConfig,
) -> SplitResult:
    """Create a group holdout split with singleton labels forced into train."""

    target_counts = df[target_col].value_counts()
    rare_labels = set(target_counts[target_counts < 2].index)
    rare_mask = df[target_col].isin(rare_labels)

    splittable = df.loc[~rare_mask]
    rare_index = df.index[rare_mask].to_numpy()

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=config.test_size,
        random_state=config.random_state,
    )
    group_values = splittable[group_col].to_numpy()
    train_pos, test_pos = next(splitter.split(splittable, groups=group_values))

    train_idx = np.concatenate([splittable.index.to_numpy()[train_pos], rare_index])
    test_idx = splittable.index.to_numpy()[test_pos]
    return SplitResult(train_index=train_idx, test_index=np.asarray(test_idx), split_name=f"group_{group_col}")
