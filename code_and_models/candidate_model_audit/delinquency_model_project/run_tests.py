"""Standalone test runner (pytest is unavailable in this environment).

Runs every test scenario from tests/test_main.py manually and reports
PASS / FAIL / WARNING / NOT TESTED for each.
"""

from __future__ import annotations

import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from config import (
    CATEGORICAL_FEATURES,
    DEFAULT_FEATURES,
    NUMERIC_FEATURES,
    PAYMENT_HISTORY_CATEGORICAL,
    PAYMENT_HISTORY_NUMERIC,
    TARGET,
)
from data import complete_case_frame, clean_dataframe, feature_lists, load_data, split_data
from evaluate import baselines, compute_metrics, select_threshold
from fairness import audit_subgroup, confusion_counts
from model import DelinquencyModel
from predict_cli import predict_record

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT.parent / "Delinquency_prediction_dataset.xlsx"

results = []


def record(name, status, detail="", exc=None):
    results.append((name, status, detail))
    msg = f"[{status}] {name}" + (f" — {detail}" if detail else "")
    if exc is not None:
        msg += f"\n    {exc}"
    print(msg)


# Fixtures (manual, since pytest fixtures are unavailable)
df = load_data(str(DATA_PATH))
clean_df = clean_dataframe(df)
train, val, test = split_data(clean_df)
X_train, y_train = train, train[TARGET]
X_val, y_val = val, val[TARGET]
X_test, y_test = test, test[TARGET]

model = DelinquencyModel()
model.fit(X_train, y_train)

# ------------------------------------------------------------------ data tests
try:
    assert len(clean_df) == 500
    assert TARGET in clean_df.columns and "Customer_ID" in clean_df.columns
    record("data.load_rows_columns", "PASS")
except Exception as e:
    record("data.load_rows_columns", "FAIL", repr(e))

try:
    assert set(clean_df[TARGET].dropna().unique()) == {0, 1}
    record("data.target_binary", "PASS")
except Exception as e:
    record("data.target_binary", "FAIL", repr(e))

try:
    assert clean_df["Customer_ID"].is_unique
    record("data.customer_id_unique", "PASS")
except Exception as e:
    record("data.customer_id_unique", "FAIL", repr(e))

try:
    assert len(train) + len(val) + len(test) == 500
    for nm, p in [("train", train), ("val", val), ("test", test)]:
        assert p[TARGET].nunique() == 2
    record("data.split_stratified_sizes", "PASS")
except Exception as e:
    record("data.split_stratified_sizes", "FAIL", repr(e))

try:
    vals = set(clean_df["Employment_Status"].unique())
    assert "EMP" not in vals and "employed" not in vals and "Employed" in vals
    record("data.normalizes_employment", "PASS")
except Exception as e:
    record("data.normalizes_employment", "FAIL", repr(e))

try:
    num, cat = feature_lists(include_payment_history=False)
    assert "Missed_Payments" not in num
    assert all(c not in cat for c in PAYMENT_HISTORY_CATEGORICAL)
    num2, cat2 = feature_lists(include_payment_history=True)
    assert "Missed_Payments" in num2
    record("data.feature_lists", "PASS")
except Exception as e:
    record("data.feature_lists", "FAIL", repr(e))

try:
    cc = complete_case_frame(train, DEFAULT_FEATURES)
    removed = len(train) - len(cc)
    removed_pos = int(train[TARGET].sum()) - int(cc[TARGET].sum())
    assert removed > 0 and removed_pos >= 0
    record("data.complete_case_removes", "PASS", f"removed={removed} pos={removed_pos}")
except Exception as e:
    record("data.complete_case_removes", "FAIL", repr(e))

# ------------------------------------------------------------------ metrics tests
try:
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 0, 1])
    y_proba = np.array([0.1, 0.4, 0.6, 0.9])
    m = compute_metrics(y_true, y_pred, y_proba, threshold=0.5)
    for attr in ["precision", "recall", "f1", "accuracy", "specificity"]:
        assert 0.0 <= getattr(m, attr) <= 1.0
    assert m.tn + m.fp + m.fn + m.tp == len(y_true)
    record("metrics.bounds", "PASS")
except Exception as e:
    record("metrics.bounds", "FAIL", repr(e))

try:
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 0, 1, 1])
    y_proba = np.array([0.0, 0.0, 1.0, 1.0])
    m = compute_metrics(y_true, y_pred, y_proba, threshold=0.5)
    assert m.precision == 1.0 and m.recall == 1.0 and m.f1 == 1.0 and m.accuracy == 1.0
    record("metrics.perfect", "PASS")
except Exception as e:
    record("metrics.perfect", "FAIL", repr(e))

try:
    y_true = np.array([0, 0, 0, 1])
    b = baselines(y_true)
    assert b["majority_class_all_negative"]["recall"] == 0.0
    assert b["majority_class_all_negative"]["f1"] == 0.0
    assert b["all_positive"]["recall"] == 1.0
    record("metrics.baselines", "PASS")
except Exception as e:
    record("metrics.baselines", "FAIL", repr(e))

# ------------------------------------------------------------------ prediction tests
try:
    proba = model.predict_proba(test)
    assert np.all(np.isfinite(proba)) and np.all((proba >= 0.0) & (proba <= 1.0))
    record("predict.proba_unit_interval", "PASS")
except Exception as e:
    record("predict.proba_unit_interval", "FAIL", exc=traceback.format_exc())

try:
    pred = model.predict(test)
    assert len(pred) == len(test) and set(np.unique(pred)) <= {0, 1}
    record("predict.output_shape", "PASS")
except Exception as e:
    record("predict.output_shape", "FAIL", exc=traceback.format_exc())

record_valid = {
    "Age": 45, "Income": 100000, "Credit_Score": 600, "Credit_Utilization": 0.4,
    "Loan_Balance": 20000, "Debt_to_Income_Ratio": 0.25, "Account_Tenure": 10,
    "Employment_Status": "Employed", "Credit_Card_Type": "Gold", "Location": "Chicago",
}
try:
    out = predict_record(model, record_valid)
    assert out["valid"] is True and 0.0 <= out["probability"] <= 1.0 and out["prediction"] in (0, 1)
    record("predict.valid_record", "PASS")
except Exception as e:
    record("predict.valid_record", "FAIL", exc=traceback.format_exc())

try:
    try:
        predict_record(model, {"Age": 45})
        record("predict.missing_required_field", "FAIL", "no error raised")
    except ValueError as e:
        assert "Missing required field" in str(e)
        record("predict.missing_required_field", "PASS")
except Exception as e:
    record("predict.missing_required_field", "FAIL", exc=traceback.format_exc())

try:
    record_bad = dict(record_valid); record_bad["Age"] = "not_a_number"
    try:
        predict_record(model, record_bad)
        record("predict.invalid_type", "FAIL", "no error raised")
    except ValueError as e:
        assert "numeric" in str(e)
        record("predict.invalid_type", "PASS")
except Exception as e:
    record("predict.invalid_type", "FAIL", exc=traceback.format_exc())

record_unseen = dict(record_valid); record_unseen["Employment_Status"] = "Never_Heard_Of"
try:
    out = predict_record(model, record_unseen)
    assert out["valid"] is True and 0.0 <= out["probability"] <= 1.0
    record("predict.unseen_category", "PASS")
except Exception as e:
    record("predict.unseen_category", "FAIL", exc=traceback.format_exc())

record_nan = dict(record_valid)
record_nan["Income"] = np.nan; record_nan["Credit_Score"] = np.nan; record_nan["Loan_Balance"] = np.nan
try:
    out = predict_record(model, record_nan)
    assert out["valid"] is True and 0.0 <= out["probability"] <= 1.0
    record("predict.missing_values_imputed", "PASS")
except Exception as e:
    record("predict.missing_values_imputed", "FAIL", exc=traceback.format_exc())

# ------------------------------------------------------------------ persistence tests
try:
    import tempfile, os
    bundle_path = Path(tempfile.mkdtemp()) / "bundle.joblib"
    model.save(bundle_path)
    reloaded = DelinquencyModel.load(bundle_path)
    assert np.allclose(model.predict_proba(test), reloaded.predict_proba(test))
    assert reloaded.threshold == model.threshold
    record("persistence.save_reload_identical", "PASS")
except Exception as e:
    record("persistence.save_reload_identical", "FAIL", repr(e))

try:
    bundle = model.to_bundle()
    assert bundle.feature_names == DEFAULT_FEATURES
    assert bundle.target == TARGET
    assert bundle.id_col == "Customer_ID"
    assert bundle.metadata["algorithm"] == "LogisticRegression"
    record("persistence.bundle_schema", "PASS")
except Exception as e:
    record("persistence.bundle_schema", "FAIL", repr(e))

# ------------------------------------------------------------------ reproducibility tests
try:
    m1 = DelinquencyModel(C=1.0, class_weight=None)
    m1.fit(X_train, y_train)
    m2 = DelinquencyModel(C=1.0, class_weight=None)
    m2.fit(X_train, y_train)
    assert np.allclose(m1.predict_proba(X_train), m2.predict_proba(X_train))
    record("reproducibility.same_seed", "PASS")
except Exception as e:
    record("reproducibility.same_seed", "FAIL", repr(e))

try:
    p1 = model.predict_proba(X_train)
    p2 = model.predict_proba(X_train)
    assert np.allclose(p1, p2)
    record("reproducibility.deterministic_predict", "PASS")
except Exception as e:
    record("reproducibility.deterministic_predict", "FAIL", repr(e))

# ------------------------------------------------------------------ fairness tests
try:
    rows = audit_subgroup(model, test, test[TARGET], model.threshold, "Location")
    assert len(rows) > 0 and "disparate_impact_vs_ref" in rows[0].__dict__
    record("fairness.audit_runs", "PASS")
except Exception as e:
    record("fairness.audit_runs", "FAIL", exc=traceback.format_exc())

# ------------------------------------------------------------------ helper tests
try:
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 0, 1])
    assert confusion_counts(y_true, y_pred) == (1, 1, 1, 1)
    record("helper.confusion_counts", "PASS")
except Exception as e:
    record("helper.confusion_counts", "FAIL", repr(e))

try:
    thr, info = select_threshold(model, val, val[TARGET])
    assert 0.0 <= thr <= 1.0
    assert "constraint_met" in info and "note" in info
    record("threshold.selection", "PASS", f"thr={thr:.4f} met={info['constraint_met']}")
except Exception as e:
    record("threshold.selection", "FAIL", repr(e))

# ------------------------------------------------------------------ summary
passed = sum(1 for _, s, _ in results if s == "PASS")
failed = sum(1 for _, s, _ in results if s == "FAIL")
print("\n" + "=" * 50)
print(f"TOTAL: {len(results)}  PASS: {passed}  FAIL: {failed}")
print("=" * 50)
for name, status, detail in results:
    if status != "PASS":
        print(f"  {status}: {name} — {detail}")
