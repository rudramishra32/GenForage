"""Tests for the GELDIUM delinquency prediction project.

Run:  pytest -q
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from config import (
    CATEGORICAL_FEATURES,
    DEFAULT_FEATURES,
    NUMERIC_FEATURES,
    PAYMENT_HISTORY_NUMERIC,
    PAYMENT_HISTORY_CATEGORICAL,
    RANDOM_STATE,
    TARGET,
)
from data import complete_case_frame, clean_dataframe, feature_lists, load_data, split_data
from evaluate import baselines, compute_metrics, select_threshold
from fairness import audit_subgroup, confusion_counts
from model import BUNDLE_PATH, DelinquencyModel

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT.parent / "Delinquency_prediction_dataset.xlsx"


# --------------------------------------------------------------------------- fixtures
@pytest.fixture
def df():
    return load_data(str(DATA_PATH))


@pytest.fixture
def clean_df(df):
    return clean_dataframe(df)


@pytest.fixture
def split(clean_df):
    return split_data(clean_df)


# --------------------------------------------------------------------------- data validation tests
def test_load_data_rows_columns(clean_df):
    assert len(clean_df) == 500
    assert TARGET in clean_df.columns
    assert "Customer_ID" in clean_df.columns


def test_target_binary(clean_df):
    vals = set(clean_df[TARGET].dropna().unique())
    assert vals == {0, 1}


def test_customer_id_unique(clean_df):
    assert clean_df["Customer_ID"].is_unique


def test_split_stratified_and_sizes(split):
    train, val, test = split
    total = len(train) + len(val) + len(test)
    assert total == 500
    # each split should contain both classes (stratified)
    for name, part in [("train", train), ("val", val), ("test", test)]:
        assert part[TARGET].nunique() == 2, f"{name} missing a class"


def test_clean_normalizes_employment(clean_df):
    vals = set(clean_df["Employment_Status"].unique())
    assert "EMP" not in vals
    assert "employed" not in vals
    assert "Employed" in vals


def test_feature_lists():
    num, cat = feature_lists(include_payment_history=False)
    assert "Missed_Payments" not in num
    assert all(c not in cat for c in PAYMENT_HISTORY_CATEGORICAL)
    num2, cat2 = feature_lists(include_payment_history=True)
    assert "Missed_Payments" in num2


def test_complete_case_removes_rows(split):
    train, _, _ = split
    cc = complete_case_frame(train, DEFAULT_FEATURES)
    assert len(cc) < len(train)  # missing values exist
    removed = len(train) - len(cc)
    removed_pos = int(train[TARGET].sum()) - int(cc[TARGET].sum())
    assert removed > 0
    assert removed_pos >= 0


# --------------------------------------------------------------------------- metrics tests
def test_compute_metrics_bounds():
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 0, 1])
    y_proba = np.array([0.1, 0.4, 0.6, 0.9])
    m = compute_metrics(y_true, y_pred, y_proba, threshold=0.5)
    for attr in ["precision", "recall", "f1", "accuracy", "specificity"]:
        val = getattr(m, attr)
        assert 0.0 <= val <= 1.0, f"{attr} out of range: {val}"
    assert m.tn + m.fp + m.fn + m.tp == len(y_true)


def test_compute_metrics_perfect():
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 0, 1, 1])
    y_proba = np.array([0.0, 0.0, 1.0, 1.0])
    m = compute_metrics(y_true, y_pred, y_proba, threshold=0.5)
    assert m.precision == 1.0
    assert m.recall == 1.0
    assert m.f1 == 1.0
    assert m.accuracy == 1.0


def test_baselines():
    y_true = np.array([0, 0, 0, 1])
    b = baselines(y_true)
    # Majority-class: precision undefined -> 0, recall 0, f1 0
    assert b["majority_class_all_negative"]["recall"] == 0.0
    assert b["majority_class_all_negative"]["f1"] == 0.0
    # All-positive: recall 1
    assert b["all_positive"]["recall"] == 1.0


# --------------------------------------------------------------------------- prediction behavior tests
@pytest.fixture
def fitted_model(split):
    train, _, _ = split
    model = DelinquencyModel()
    model.fit(train, train[TARGET])
    return model


def test_predict_proba_in_unit_interval(fitted_model, split):
    _, _, test = split
    proba = fitted_model.predict_proba(test)
    assert np.all(np.isfinite(proba))
    assert np.all((proba >= 0.0) & (proba <= 1.0))


def test_predict_output_shape(fitted_model, split):
    _, _, test = split
    pred = fitted_model.predict(test)
    assert len(pred) == len(test)
    assert set(np.unique(pred)) <= {0, 1}


def test_predict_valid_record(fitted_model):
    record = {
        "Age": 45, "Income": 100000, "Credit_Score": 600, "Credit_Utilization": 0.4,
        "Loan_Balance": 20000, "Debt_to_Income_Ratio": 0.25, "Account_Tenure": 10,
        "Employment_Status": "Employed", "Credit_Card_Type": "Gold", "Location": "Chicago",
    }
    out = fitted_model.predict(record)
    assert out["valid"] is True
    assert 0.0 <= out["probability"] <= 1.0
    assert out["prediction"] in (0, 1)


def test_predict_missing_required_field(fitted_model):
    record = {"Age": 45}  # missing most fields
    out = fitted_model.predict(record)
    assert out["valid"] is False
    assert "Missing required field" in out["error"]


def test_predict_invalid_type(fitted_model):
    record = {
        "Age": "not_a_number", "Income": 100000, "Credit_Score": 600,
        "Credit_Utilization": 0.4, "Loan_Balance": 20000,
        "Debt_to_Income_Ratio": 0.25, "Account_Tenure": 10,
        "Employment_Status": "Employed", "Credit_Card_Type": "Gold", "Location": "Chicago",
    }
    out = fitted_model.predict(record)
    assert out["valid"] is False
    assert "numeric" in out["error"]


def test_predict_unseen_category(fitted_model):
    """Unseen category should not crash (handle_unknown='ignore')."""
    record = {
        "Age": 45, "Income": 100000, "Credit_Score": 600, "Credit_Utilization": 0.4,
        "Loan_Balance": 20000, "Debt_to_Income_Ratio": 0.25, "Account_Tenure": 10,
        "Employment_Status": "Never_Heard_Of",  # unseen category
        "Credit_Card_Type": "Gold", "Location": "Chicago",
    }
    out = fitted_model.predict(record)
    assert out["valid"] is True
    assert 0.0 <= out["probability"] <= 1.0


def test_predict_missing_values_imputed(fitted_model):
    """Missing numeric values should be imputed, not crash."""
    record = {
        "Age": 45, "Income": np.nan, "Credit_Score": np.nan, "Credit_Utilization": 0.4,
        "Loan_Balance": np.nan, "Debt_to_Income_Ratio": 0.25, "Account_Tenure": 10,
        "Employment_Status": "Employed", "Credit_Card_Type": "Gold", "Location": "Chicago",
    }
    out = fitted_model.predict(record)
    assert out["valid"] is True
    assert 0.0 <= out["probability"] <= 1.0


# --------------------------------------------------------------------------- persistence tests
def test_save_and_reload_predictions_unchanged(split, tmp_path):
    train, _, test = split
    model = DelinquencyModel()
    model.fit(train, train[TARGET])
    bundle_path = tmp_path / "bundle.joblib"
    model.save(bundle_path)

    reloaded = DelinquencyModel.load(bundle_path)
    proba_before = model.predict_proba(test)
    proba_after = reloaded.predict_proba(test)
    assert np.allclose(proba_before, proba_after)
    assert reloaded.threshold == model.threshold


def test_bundle_contains_schema():
    train_df = load_data(str(DATA_PATH))
    train_df = clean_dataframe(train_df)
    train, _, _ = split_data(train_df)
    model = DelinquencyModel()
    model.fit(train, train[TARGET])
    bundle = model.to_bundle()
    assert bundle.feature_names == DEFAULT_FEATURES
    assert bundle.target == TARGET
    assert bundle.id_col == "Customer_ID"
    assert bundle.metadata["algorithm"] == "LogisticRegression"


# --------------------------------------------------------------------------- reproducibility tests
def test_reproducibility_same_seed(split):
    train, _, _ = split
    m1 = DelinquencyModel(C=1.0, class_weight=None)
    m1.fit(train, train[TARGET])
    m2 = DelinquencyModel(C=1.0, class_weight=None)
    m2.fit(train, train[TARGET])
    proba1 = m1.predict_proba(train)
    proba2 = m2.predict_proba(train)
    assert np.allclose(proba1, proba2)


def test_cross_validation_deterministic(split):
    train, _, _ = split
    model = DelinquencyModel()
    model.fit(train, train[TARGET])
    # Not directly testing cv here; ensuring fit/predict repeatable.
    p1 = model.predict_proba(train)
    p2 = model.predict_proba(train)
    assert np.allclose(p1, p2)


# --------------------------------------------------------------------------- fairness smoke
def test_fairness_audit_runs(split):
    _, _, test = split
    model = DelinquencyModel()
    model.fit(train := split_data(load_data(str(DATA_PATH)))[0],
              train[TARGET])  # reuse train
    df_fair = audit_subgroup(model, test, test[TARGET], model.threshold, "Location")
    assert len(df_fair) > 0
    assert "disparate_impact_vs_ref" in df_fair.columns


# --------------------------------------------------------------------------- confusion_counts
def test_confusion_counts():
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 0, 1])
    tn, fp, fn, tp = confusion_counts(y_true, y_pred)
    assert (tn, fp, fn, tp) == (1, 1, 1, 1)


# --------------------------------------------------------------------------- select_threshold constraint
def test_select_threshold_returns_info(split):
    train, val, _ = split
    model = DelinquencyModel()
    model.fit(train, train[TARGET])
    thr, info = select_threshold(model, val, val[TARGET])
    assert 0.0 <= thr <= 1.0
    assert "constraint_met" in info
    assert "note" in info
