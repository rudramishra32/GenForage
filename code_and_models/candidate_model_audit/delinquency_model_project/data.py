"""Data loading, cleaning, validation and stratified splitting.

The source workbook is treated as read-only: we never modify it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from config import (
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    DEFAULT_FEATURES,
    EMPLOYMENT_STATUS_MAP,
    ID_COL,
    NUMERIC_FEATURES,
    PAYMENT_HISTORY_CATEGORICAL,
    PAYMENT_HISTORY_NUMERIC,
    RANDOM_STATE,
    TEST_SIZE,
    TRAIN_SIZE,
    VAL_SIZE,
    TARGET,
)

REQUIRED_COLUMNS = DEFAULT_FEATURES + PAYMENT_HISTORY_NUMERIC + PAYMENT_HISTORY_CATEGORICAL + [TARGET, ID_COL]


@dataclass
class DataBundle:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    feature_names: list[str]
    n_removed_complete_case: int
    n_positive_removed_complete_case: int


def load_data(path: str) -> pd.DataFrame:
    """Load the source workbook. Read-only; returns a copy."""
    df = pd.read_excel(path)
    return df.copy()


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Apply data-quality cleaning without altering the source workbook.

    - Normalizes Employment_Status variants (EMP / employed -> Employed;
      retired -> Retired) so they are treated as one category.
    - Strips whitespace from all string columns.
    - Does NOT drop rows or impute (imputation is handled by the model
      pipeline, fit on training data only).
    """
    df = df.copy()

    # Strip whitespace on string/object columns.
    for col in df.select_dtypes(include=["object", "str"]).columns:
        df[col] = df[col].astype("string").str.strip()

    # Normalize employment-status spelling/abbreviation variants.
    if "Employment_Status" in df.columns:
        df["Employment_Status"] = df["Employment_Status"].replace(EMPLOYMENT_STATUS_MAP)

    return df


def validate_schema(df: pd.DataFrame) -> None:
    """Raise ValueError if the dataframe lacks required columns or target is not binary."""
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    if df[TARGET].nunique(dropna=False) != 2:
        raise ValueError(f"Target '{TARGET}' must be binary; found {df[TARGET].unique()}")

    if df[ID_COL].isna().any():
        raise ValueError(f"'{ID_COL}' contains missing values.")

    if df.duplicated(subset=[ID_COL]).any():
        raise ValueError(f"'{ID_COL}' contains duplicate values.")


def feature_lists(include_payment_history: bool = False) -> Tuple[list[str], list[str]]:
    """Return (numeric, categorical) feature lists for a given feature set."""
    if include_payment_history:
        numeric = NUMERIC_FEATURES + PAYMENT_HISTORY_NUMERIC
        categorical = CATEGORICAL_FEATURES + PAYMENT_HISTORY_CATEGORICAL
    else:
        numeric = list(NUMERIC_FEATURES)
        categorical = list(CATEGORICAL_FEATURES)
    return numeric, categorical


def split_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratified train / validation / test split on the target.

    Returns clean copies; the test set is held out from all preprocessing,
    feature selection, tuning and threshold selection.
    """
    train_val, test = train_test_split(
        df,
        test_size=TEST_SIZE,
        stratify=df[TARGET],
        random_state=RANDOM_STATE,
        shuffle=True,
    )
    # Relative val size within the train_val portion.
    val_relative = VAL_SIZE / (TRAIN_SIZE + VAL_SIZE)
    train, val = train_test_split(
        train_val,
        test_size=val_relative,
        stratify=train_val[TARGET],
        random_state=RANDOM_STATE,
        shuffle=True,
    )
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def complete_case_frame(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Return rows with no missing values in the given features (and target)."""
    cols = features + [TARGET]
    return df.dropna(subset=cols).copy()


def save_bundle(obj, path) -> None:
    import os

    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(obj, path)


def load_bundle(path):
    return joblib.load(path)
