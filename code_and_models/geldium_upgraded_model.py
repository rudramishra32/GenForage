"""
GELDIUM — Professional Logistic Regression Delinquency Model
=============================================================
Credit-card delinquency prediction using ONLY Logistic Regression.

Design principles
-----------------
1. Logistic Regression is the sole predictive algorithm.
2. Imputers / scalers / encoders fit on training data only.
3. Hyperparameters and decision thresholds are chosen without the final test set.
4. Unconstrained F1 is treated carefully: with weak signal it collapses to an
   all-positive classifier (F1 ≈ 2p/(1+p) ≈ 0.276 for prevalence p=0.16).
5. Primary model-selection metric is out-of-fold PR-AUC (ranking under imbalance).
6. Thresholds are chosen on validation / OOF data with an optional precision floor.
7. Uncertainty is reported because n=500 with only 80 positives is small.

Audit fixes (v2)
----------------
* Convergence warnings are captured and reported, never suppressed.
* Engineered features are renamed/dropped so their names match their maths:
  ``Tenure_Adjusted_Income`` (not "per dependents"); ``Credit_Score_Gap`` removed
  because it is an exact affine duplicate of ``Credit_Score``.
* ``Loan_to_Income`` uses a zero-safe division; unrecognized payment statuses are
  counted explicitly instead of being treated as zero severity.
* Threshold selection never silently relaxes constraints: infeasible requests are
  reported (``constraints_satisfied=False`` + a named fallback step).
* ``fairness_safer`` is renamed ``reduced_demographic``; credit-card type can still
  proxy for protected characteristics, so its fairness is measured, not assumed.
* CV scores are labelled selection-optimistic; an optional nested CV provides a
  less optimistic ranking estimate.
"""

from __future__ import annotations

import json
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils import resample

# NOTE: warnings are intentionally NOT suppressed here. In particular
# sklearn.exceptions.ConvergenceWarning subclasses UserWarning, so a global
# filter would hide genuine optimizer failures. Fits are wrapped in
# _fit_capture_warnings() and any convergence warning is surfaced to the caller.

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
TARGET_COL = "Delinquent_Account"
ID_COL = "Customer_ID"
MONTH_COLS = ["Month_1", "Month_2", "Month_3", "Month_4", "Month_5", "Month_6"]

EMPLOYMENT_MAP = {
    "EMP": "Employed",
    "employed": "Employed",
    "Employed": "Employed",
    "retired": "Retired",
    "Self-employed": "Self-employed",
    "Unemployed": "Unemployed",
}
STATUS_SCORE_MAP = {"On-time": 0, "Late": 1, "Missed": 2}

REQUIRED_COLUMNS = [
    ID_COL, "Age", "Income", "Credit_Score", "Credit_Utilization",
    "Missed_Payments", TARGET_COL, "Loan_Balance", "Debt_to_Income_Ratio",
    "Employment_Status", "Account_Tenure", "Credit_Card_Type", "Location",
] + MONTH_COLS

# Feature-set definitions (all Logistic Regression only)
FEATURE_SETS: dict[str, dict[str, list[str]]] = {
    # Verified-ish financial / account features; cleaned employment + product type.
    "financial_core": {
        "num": [
            "Income", "Credit_Score", "Credit_Utilization", "Loan_Balance",
            "Debt_to_Income_Ratio", "Account_Tenure", "Missed_Payments",
        ],
        "cat": ["Employment_Status_Clean", "Credit_Card_Type"],
    },
    # Core + engineered financial ratios / flags (no payment-history months).
    "financial_engineered": {
        "num": [
            "Income", "Credit_Score", "Credit_Utilization", "Loan_Balance",
            "Debt_to_Income_Ratio", "Account_Tenure", "Missed_Payments",
            "Loan_to_Income", "High_Utilization_Flag", "Utilization_Over_One_Flag",
            "Tenure_Adjusted_Income",
        ],
        "cat": ["Employment_Status_Clean", "Credit_Card_Type"],
    },
    # Engineered financial + payment-history aggregates (timing unverified).
    "financial_plus_payment": {
        "num": [
            "Income", "Credit_Score", "Credit_Utilization", "Loan_Balance",
            "Debt_to_Income_Ratio", "Account_Tenure", "Missed_Payments",
            "Loan_to_Income", "High_Utilization_Flag", "Utilization_Over_One_Flag",
            "Total_Late_Months", "Total_Missed_Months",
            "Early_Severity_M1_M3", "Recent_Severity_M4_M6", "Delinquency_Trend",
            "Missed_Payments_Discrepancy", "Payment_Status_Unknown_Count",
        ],
        "cat": ["Employment_Status_Clean", "Credit_Card_Type"],
    },
    # Full prior-style set including Age / Location (proxy-risk features).
    "full_with_demographics": {
        "num": [
            "Age", "Income", "Credit_Score", "Credit_Utilization", "Loan_Balance",
            "Debt_to_Income_Ratio", "Account_Tenure", "Missed_Payments",
            "Loan_to_Income", "High_Utilization_Flag", "Utilization_Over_One_Flag",
            "Total_Late_Months", "Total_Missed_Months",
            "Early_Severity_M1_M3", "Recent_Severity_M4_M6", "Delinquency_Trend",
            "Missed_Payments_Discrepancy", "Payment_Status_Unknown_Count",
        ],
        "cat": ["Employment_Status_Clean", "Credit_Card_Type", "Location"],
    },
    # Reduced-demographic: no Age / Location / Employment.
    # Credit_Card_Type is retained but may proxy for other customer traits, so
    # this set is "fairness-safer by construction", NOT fairness-guaranteed.
    # Its group metrics must be measured (see compare_feature_set_fairness).
    "reduced_demographic": {
        "num": [
            "Income", "Credit_Score", "Credit_Utilization", "Loan_Balance",
            "Debt_to_Income_Ratio", "Account_Tenure", "Missed_Payments",
            "Loan_to_Income", "High_Utilization_Flag",
        ],
        "cat": ["Credit_Card_Type"],
    },
}


# ---------------------------------------------------------------------------
# Data loading & quality
# ---------------------------------------------------------------------------
def load_dataset(path: str | Path) -> pd.DataFrame:
    """Load the Excel workbook and validate required columns."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}\n"
            "In Google Colab, upload Delinquency_prediction_dataset.xlsx "
            "to the working directory first."
        )
    df = pd.read_excel(path)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    return df


def build_data_quality_report(df: pd.DataFrame) -> dict[str, Any]:
    """
    Fact-based data-quality summary.
    Distinguishes verified workbook facts from interpretive assumptions.
    """
    months = MONTH_COLS
    missed_from_months = (df[months] == "Missed").sum(axis=1)
    mismatch_mask = missed_from_months != df["Missed_Payments"]
    util_over = df[df["Credit_Utilization"] > 1.0]
    _, unrecognized_statuses, unknown_status_count = _map_month_statuses(df)

    report = {
        "verified_facts": {
            "n_rows": int(len(df)),
            "n_columns": int(df.shape[1]),
            "target_counts": df[TARGET_COL].value_counts().to_dict(),
            "target_prevalence": float(df[TARGET_COL].mean()),
            "missing_values": df.isna().sum().astype(int).to_dict(),
            "duplicate_rows": int(df.duplicated().sum()),
            "duplicate_customer_ids": int(df[ID_COL].duplicated().sum()),
            "employment_raw_labels": df["Employment_Status"].value_counts().to_dict(),
            "credit_utilization_gt_1_count": int(len(util_over)),
            "credit_utilization_gt_1_ids": util_over[ID_COL].tolist(),
            "non_positive_income_count": int(
                (df["Income"].notna() & (df["Income"] <= 0)).sum()
            ),
            "non_positive_income_ids": df.loc[
                df["Income"].notna() & (df["Income"] <= 0), ID_COL
            ].tolist(),
            "unrecognized_month_statuses": unrecognized_statuses,
            "unrecognized_month_status_count": int(unknown_status_count.sum()),
            "missed_payments_vs_month_missed_matches": int((~mismatch_mask).sum()),
            "missed_payments_vs_month_missed_mismatches": int(mismatch_mask.sum()),
            "corr_missed_payments_vs_month_missed": float(
                missed_from_months.corr(df["Missed_Payments"])
            ),
            "numeric_corr_with_target": (
                df.select_dtypes(include=[np.number])
                .corr()[TARGET_COL]
                .drop(TARGET_COL)
                .sort_values(key=lambda s: s.abs(), ascending=False)
                .round(4)
                .to_dict()
            ),
        },
        "assumptions_not_facts": [
            "Month_1–Month_6 are assumed to be historical payment states that "
            "precede Delinquent_Account; the workbook does not document timing.",
            "Missed_Payments and Month_* Missed counts are inconsistent for most "
            "rows; which field is authoritative is unknown.",
            "Credit_Utilization values slightly above 1.0 may be data-entry error "
            "or legitimate over-limit utilization; rows are retained with a flag.",
            "Near-zero univariate associations suggest either weak true signal or "
            "synthetic / poorly aligned labels — this is an interpretive finding.",
        ],
        "potential_leakage_notes": [
            "If Month_* or Missed_Payments are measured after the delinquency "
            "decision window, using them as predictors would leak future information.",
            "Customer_ID is excluded from all predictive models.",
        ],
    }
    return report


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------
def _safe_ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """Element-wise ratio that maps division by zero and infinities to NaN."""
    num = pd.to_numeric(numerator, errors="coerce")
    den = pd.to_numeric(denominator, errors="coerce")
    out = num / den.where(den != 0)
    return out.replace([np.inf, -np.inf], np.nan)


def _map_month_statuses(
    data: pd.DataFrame,
) -> tuple[dict[str, pd.Series], dict[str, list[str]], pd.Series]:
    """
    Map payment statuses to severity scores without conflating "unknown" with 0.

    Returns
    -------
    scores : per-column mapped scores (NaN where status is missing/unrecognized)
    unrecognized : {column: [labels]} for non-null labels absent from STATUS_SCORE_MAP
    unknown_count : per-row count of unrecognized statuses
    """
    scores: dict[str, pd.Series] = {}
    unrecognized: dict[str, list[str]] = {}
    unknown_count = pd.Series(0, index=data.index, dtype=int)
    for col in MONTH_COLS:
        mapped = data[col].map(STATUS_SCORE_MAP)
        bad_mask = mapped.isna() & data[col].notna()
        if bad_mask.any():
            unrecognized[col] = sorted(data.loc[bad_mask, col].astype(str).unique().tolist())
        unknown_count = unknown_count + bad_mask.astype(int)
        scores[col] = mapped
    return scores, unrecognized, unknown_count


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create cleaned / engineered columns. Does not drop rows.
    Suspicious values are flagged, not deleted.
    """
    data = df.copy()

    data["Employment_Status_Clean"] = data["Employment_Status"].map(EMPLOYMENT_MAP)
    if data["Employment_Status_Clean"].isna().any():
        unknown = data.loc[data["Employment_Status_Clean"].isna(), "Employment_Status"].unique()
        raise ValueError(f"Unmapped Employment_Status labels: {unknown}")

    # Financial engineering. Division is zero-safe: infinite ratios become NaN
    # (treated as missing by the imputer) instead of silently entering the model.
    data["Loan_to_Income"] = _safe_ratio(data["Loan_Balance"], data["Income"])
    data["High_Utilization_Flag"] = (data["Credit_Utilization"] > 0.70).astype(int)
    data["Utilization_Over_One_Flag"] = (data["Credit_Utilization"] > 1.0).astype(int)
    # NOTE: Credit_Score_Gap (700 - Credit_Score) was removed. It is an exact
    # affine duplicate of Credit_Score and adds no information while splitting
    # the coefficient across two collinear columns.
    # Tenure-normalized income (NOT dependents): Income / (1 + Account_Tenure).
    data["Tenure_Adjusted_Income"] = _safe_ratio(
        data["Income"], 1 + data["Account_Tenure"].clip(lower=0)
    )

    month_scores, unrecognized, unknown_count = _map_month_statuses(data)
    data["Payment_Status_Unknown_Count"] = unknown_count
    data.attrs["unrecognized_payment_statuses"] = unrecognized

    data["Total_Late_Months"] = (data[MONTH_COLS] == "Late").sum(axis=1)
    data["Total_Missed_Months"] = (data[MONTH_COLS] == "Missed").sum(axis=1)
    # min_count=1 keeps all-missing windows as NaN instead of 0.
    data["Early_Severity_M1_M3"] = pd.concat(
        [month_scores[c] for c in MONTH_COLS[:3]], axis=1
    ).sum(axis=1, min_count=1)
    data["Recent_Severity_M4_M6"] = pd.concat(
        [month_scores[c] for c in MONTH_COLS[3:]], axis=1
    ).sum(axis=1, min_count=1)
    data["Delinquency_Trend"] = data["Recent_Severity_M4_M6"] - data["Early_Severity_M1_M3"]
    data["Missed_Payments_Discrepancy"] = (
        data["Missed_Payments"] - data["Total_Missed_Months"]
    )

    return data


def select_xy(
    data: pd.DataFrame, feature_set: str
) -> tuple[pd.DataFrame, pd.Series, list[str], list[str]]:
    """Return X, y and column lists for a named feature set."""
    if feature_set not in FEATURE_SETS:
        raise KeyError(f"Unknown feature_set '{feature_set}'. Choose from {list(FEATURE_SETS)}")
    num_cols = FEATURE_SETS[feature_set]["num"]
    cat_cols = FEATURE_SETS[feature_set]["cat"]
    X = data[num_cols + cat_cols].copy()
    y = data[TARGET_COL].astype(int).copy()
    return X, y, num_cols, cat_cols


# ---------------------------------------------------------------------------
# Preprocessing / model pipeline
# ---------------------------------------------------------------------------
def build_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    """Median imputation (+ missingness indicators) → scale; OHE categoricals."""
    transformers = [
        (
            "num",
            Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                    ("scaler", StandardScaler()),
                ]
            ),
            num_cols,
        )
    ]
    if cat_cols:
        transformers.append(
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                cat_cols,
            )
        )
    return ColumnTransformer(transformers)


def build_logreg_pipeline(
    num_cols: list[str],
    cat_cols: list[str],
    C: float = 1.0,
    class_weight: Optional[str] = "balanced",
    penalty: str = "l2",
) -> Pipeline:
    """
    Sklearn Pipeline: preprocess → LogisticRegression only.

    Uses sklearn >=1.8 style: l1_ratio=0 → L2, l1_ratio=1 → L1
    (the legacy ``penalty=`` argument is deprecated in recent sklearn).
    """
    if penalty not in {"l1", "l2"}:
        raise ValueError("Only l1/l2 Logistic Regression penalties are supported.")
    l1_ratio = 0.0 if penalty == "l2" else 1.0
    solver = "lbfgs" if penalty == "l2" else "saga"
    clf = LogisticRegression(
        max_iter=5000,
        C=C,
        class_weight=class_weight,
        l1_ratio=l1_ratio,
        solver=solver,
        random_state=RANDOM_STATE,
    )
    return Pipeline([("pre", build_preprocessor(num_cols, cat_cols)), ("clf", clf)])


def rebalance_training_data(
    X_tr: pd.DataFrame,
    y_tr: pd.Series,
    strategy: str,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.Series]:
    """Rebalance training folds only. Never apply to validation/test."""
    if strategy == "none":
        return X_tr, y_tr

    X_maj, y_maj = X_tr[y_tr == 0], y_tr[y_tr == 0]
    X_min, y_min = X_tr[y_tr == 1], y_tr[y_tr == 1]

    if strategy == "oversample":
        X_min_res, y_min_res = resample(
            X_min, y_min, replace=True, n_samples=len(y_maj), random_state=random_state
        )
        X_bal = pd.concat([X_maj, X_min_res], axis=0)
        y_bal = pd.concat([y_maj, y_min_res], axis=0)
    elif strategy == "undersample":
        n = min(len(y_maj), len(y_min))
        X_maj_res, y_maj_res = resample(
            X_maj, y_maj, replace=False, n_samples=n, random_state=random_state
        )
        X_bal = pd.concat([X_maj_res, X_min], axis=0)
        y_bal = pd.concat([y_maj_res, y_min], axis=0)
    else:
        raise ValueError(f"Unknown rebalancing strategy: {strategy}")

    idx = np.random.RandomState(random_state).permutation(len(y_bal))
    return X_bal.iloc[idx], y_bal.iloc[idx]


# ---------------------------------------------------------------------------
# Threshold optimization
# ---------------------------------------------------------------------------
@dataclass
class ThresholdRow:
    threshold: float
    precision: float
    recall: float
    f1: float
    accuracy: float
    false_positive_rate: float
    true_positive_rate: float
    predicted_positive_rate: float


def threshold_evaluation_table(
    y_true: np.ndarray | pd.Series,
    probs: np.ndarray,
    thresholds: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """Build a threshold sweep table (validation / OOF / exploratory test)."""
    y_true = np.asarray(y_true).astype(int)
    if thresholds is None:
        thresholds = np.linspace(0.05, 0.95, 91)
    rows: list[ThresholdRow] = []
    n_neg = max((y_true == 0).sum(), 1)
    n_pos = max((y_true == 1).sum(), 1)
    for thr in thresholds:
        pred = (probs >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
        rows.append(
            ThresholdRow(
                threshold=float(thr),
                precision=float(precision_score(y_true, pred, zero_division=0)),
                recall=float(recall_score(y_true, pred, zero_division=0)),
                f1=float(f1_score(y_true, pred, zero_division=0)),
                accuracy=float(accuracy_score(y_true, pred)),
                false_positive_rate=float(fp / n_neg),
                true_positive_rate=float(tp / n_pos),
                predicted_positive_rate=float(pred.mean()),
            )
        )
    return pd.DataFrame([asdict(r) for r in rows])


@dataclass
class ThresholdSelection:
    """A threshold plus an explicit record of whether constraints were met."""

    threshold: float
    table: pd.DataFrame
    mode: str
    min_precision: float
    max_fpr: float
    constraints_requested: bool
    constraints_satisfied: bool
    fallback_used: Optional[str]  # None | "fpr_only" | "unconstrained_f1"
    achieved_precision: float
    achieved_fpr: float
    note: str


def select_threshold_detailed(
    y_true: np.ndarray | pd.Series,
    probs: np.ndarray,
    mode: str = "constrained_f1",
    min_precision: Optional[float] = None,
    max_fpr: float = 0.50,
) -> ThresholdSelection:
    """
    Select a decision threshold on validation / OOF probabilities only.

    Modes
    -----
    unconstrained_f1 : maximize F1 (can collapse to near-all-positive).
    constrained_f1   : maximize F1 among thresholds with precision >= floor
                       and FPR <= max_fpr. Floor defaults to max(prevalence, 0.20).
    youden           : maximize TPR - FPR.

    Unlike the previous implementation, an infeasible constraint request is never
    silently relaxed. The returned object records ``constraints_satisfied`` and a
    named ``fallback_used`` step so callers can report it honestly.
    """
    table = threshold_evaluation_table(y_true, probs)
    prevalence = float(np.mean(y_true))
    if min_precision is None:
        min_precision = max(prevalence, 0.20)

    fallback_used: Optional[str] = None
    constraints_satisfied = True
    constraints_requested = mode == "constrained_f1"

    if mode == "unconstrained_f1":
        idx = table["f1"].idxmax()
        constraints_satisfied = False
        fallback_used = None  # this mode requests no constraints
        note = "Unconstrained F1; no precision/FPR constraints were requested."
    elif mode == "youden":
        idx = (table["true_positive_rate"] - table["false_positive_rate"]).idxmax()
        constraints_satisfied = False
        fallback_used = None
        note = "Youden-J; no precision/FPR constraints were requested."
    elif mode == "constrained_f1":
        eligible = table[
            (table["precision"] >= min_precision) & (table["false_positive_rate"] <= max_fpr)
        ]
        if not eligible.empty:
            idx = eligible["f1"].idxmax()
            note = (
                f"Both constraints met (precision >= {min_precision:.3f}, "
                f"FPR <= {max_fpr:.3f})."
            )
        else:
            constraints_satisfied = False
            fpr_only = table[table["false_positive_rate"] <= max_fpr]
            if not fpr_only.empty:
                idx = fpr_only["f1"].idxmax()
                fallback_used = "fpr_only"
                note = (
                    f"INFEASIBLE: no threshold reached precision >= {min_precision:.3f} "
                    f"with FPR <= {max_fpr:.3f}. Fell back to FPR-only; the precision "
                    "floor was NOT met."
                )
            else:
                idx = table["f1"].idxmax()
                fallback_used = "unconstrained_f1"
                note = (
                    f"INFEASIBLE: no threshold met precision >= {min_precision:.3f} "
                    f"and FPR <= {max_fpr:.3f}, and no threshold met the FPR limit either. "
                    "Fell back to unconstrained F1; NEITHER constraint was met."
                )
    else:
        raise ValueError(f"Unknown threshold mode: {mode}")

    row = table.loc[idx]
    table.attrs["selection"] = {
        "mode": mode,
        "min_precision": float(min_precision),
        "max_fpr": float(max_fpr),
        "constraints_requested": bool(constraints_requested),
        "constraints_satisfied": bool(constraints_satisfied),
        "fallback_used": fallback_used,
        "achieved_precision": float(row["precision"]),
        "achieved_fpr": float(row["false_positive_rate"]),
        "note": note,
    }
    return ThresholdSelection(
        threshold=float(row["threshold"]),
        table=table,
        mode=mode,
        min_precision=float(min_precision),
        max_fpr=float(max_fpr),
        constraints_requested=bool(constraints_requested),
        constraints_satisfied=bool(constraints_satisfied),
        fallback_used=fallback_used,
        achieved_precision=float(row["precision"]),
        achieved_fpr=float(row["false_positive_rate"]),
        note=note,
    )


def select_threshold(
    y_true: np.ndarray | pd.Series,
    probs: np.ndarray,
    mode: str = "constrained_f1",
    min_precision: Optional[float] = None,
    max_fpr: float = 0.50,
) -> tuple[float, pd.DataFrame]:
    """
    Backwards-compatible wrapper around :func:`select_threshold_detailed`.

    The returned table carries the feasibility record in ``table.attrs["selection"]``.
    Prefer ``select_threshold_detailed`` when the constraint status matters.
    """
    selection = select_threshold_detailed(
        y_true, probs, mode=mode, min_precision=min_precision, max_fpr=max_fpr
    )
    return selection.threshold, selection.table


# ---------------------------------------------------------------------------
# Cross-validated training utilities
# ---------------------------------------------------------------------------
def _fit_capture_warnings(
    pipe: Pipeline, X: pd.DataFrame, y: pd.Series | np.ndarray
) -> tuple[Pipeline, list[str]]:
    """
    Fit a pipeline while capturing (not suppressing) convergence warnings.

    Returns the fitted pipeline and a list of human-readable ConvergenceWarning
    messages. An empty list means the optimizer converged without warnings.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pipe.fit(X, y)
    messages = [
        f"{w.category.__name__}: {w.message}"
        for w in caught
        if issubclass(w.category, ConvergenceWarning)
    ]
    return pipe, messages


def cv_oof_probabilities(
    pipe: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    cv: StratifiedKFold,
    rebalance_strategy: str = "none",
    warning_sink: Optional[list[str]] = None,
) -> np.ndarray:
    """Leakage-free out-of-fold probabilities; rebalancing inside training folds only."""
    oof = np.zeros(len(y), dtype=float)
    y = y.reset_index(drop=True)
    X = X.reset_index(drop=True)
    for fold_idx, (tr_idx, val_idx) in enumerate(cv.split(X, y)):
        X_tr, y_tr = X.iloc[tr_idx], y.iloc[tr_idx]
        X_tr_bal, y_tr_bal = rebalance_training_data(
            X_tr, y_tr, strategy=rebalance_strategy, random_state=RANDOM_STATE + fold_idx
        )
        fold_pipe = clone(pipe)
        fold_pipe, messages = _fit_capture_warnings(fold_pipe, X_tr_bal, y_tr_bal)
        if warning_sink is not None:
            warning_sink.extend(f"CV fold {fold_idx}: {m}" for m in messages)
        oof[val_idx] = fold_pipe.predict_proba(X.iloc[val_idx])[:, 1]
    return oof


@dataclass
class ExperimentResult:
    name: str
    feature_set: str
    C: float
    class_weight: Any
    rebalance: str
    penalty: str
    cv_roc_auc: float
    cv_pr_auc: float
    cv_f1_unconstrained: float
    cv_f1_constrained: float
    threshold_unconstrained: float
    threshold_constrained: float
    n_features_raw: int


def evaluate_oof(y: pd.Series, oof: np.ndarray) -> dict[str, Any]:
    """
    Compute ranking + thresholded metrics from OOF probabilities.

    NOTE: the threshold is selected on these very OOF probabilities, so the
    thresholded metrics are selection-optimistic. Ranking metrics are also
    mildly optimistic because the configuration was chosen on the same OOF data.
    Use nested CV / the held-out test set for less biased estimates.
    """
    sel_u = select_threshold_detailed(y, oof, mode="unconstrained_f1")
    sel_c = select_threshold_detailed(y, oof, mode="constrained_f1")
    pred_u = (oof >= sel_u.threshold).astype(int)
    pred_c = (oof >= sel_c.threshold).astype(int)
    return {
        "cv_roc_auc": float(roc_auc_score(y, oof)),
        "cv_pr_auc": float(average_precision_score(y, oof)),
        "cv_f1_unconstrained": float(f1_score(y, pred_u, zero_division=0)),
        "cv_f1_constrained": float(f1_score(y, pred_c, zero_division=0)),
        "threshold_unconstrained": sel_u.threshold,
        "threshold_constrained": sel_c.threshold,
        "cv_precision_constrained": float(precision_score(y, pred_c, zero_division=0)),
        "cv_recall_constrained": float(recall_score(y, pred_c, zero_division=0)),
        "cv_fpr_constrained": float(
            ((pred_c == 1) & (np.asarray(y) == 0)).sum() / max((np.asarray(y) == 0).sum(), 1)
        ),
        "cv_threshold_feasible": bool(sel_c.constraints_satisfied),
        "cv_threshold_fallback": sel_c.fallback_used or "none",
        "cv_threshold_note": sel_c.note,
    }


def run_experiment_grid(
    X: pd.DataFrame,
    y: pd.Series,
    num_cols: list[str],
    cat_cols: list[str],
    feature_set_name: str,
    C_grid: list[float] | None = None,
    rebalance_options: list[str] | None = None,
    n_splits: int = 5,
) -> pd.DataFrame:
    """
    Compare Logistic Regression configs via stratified OOF CV on the training set.
    Selection uses CV PR-AUC (primary), then constrained F1 (tie-break).
    """
    if C_grid is None:
        C_grid = [0.05, 0.1, 0.5, 1.0, 2.0]
    if rebalance_options is None:
        rebalance_options = ["none", "oversample"]

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    rows: list[dict[str, Any]] = []
    warnings_record: list[str] = []

    configs: list[tuple[str, Any, str, float]] = []
    for reb in rebalance_options:
        if reb == "none":
            for cw in ["balanced", None]:
                for C in C_grid:
                    configs.append(("l2", cw, reb, float(C)))
        else:
            # Avoid double-counting imbalance correction with class_weight
            for C in C_grid:
                configs.append(("l2", None, reb, float(C)))
    # Sparse L1 probe (interpretability / feature shrinkage) — L2-only grids skip this
    if "none" in rebalance_options:
        for C in [0.1, 0.5, 1.0]:
            configs.append(("l1", "balanced", "none", float(C)))

    for penalty, cw, reb, C in configs:
        pipe = build_logreg_pipeline(num_cols, cat_cols, C=C, class_weight=cw, penalty=penalty)
        fold_warnings: list[str] = []
        oof = cv_oof_probabilities(
            pipe, X, y, cv, rebalance_strategy=reb, warning_sink=fold_warnings
        )
        if fold_warnings:
            warnings_record.extend(
                f"[{feature_set_name} penalty={penalty} C={C} cw={cw} reb={reb}] {w}"
                for w in fold_warnings
            )
        metrics = evaluate_oof(y, oof)
        rows.append(
            {
                "feature_set": feature_set_name,
                "penalty": penalty,
                "C": C,
                "class_weight": cw if cw is not None else "None",
                "rebalance": reb,
                "n_features_raw": len(num_cols) + len(cat_cols),
                **metrics,
            }
        )

    results = pd.DataFrame(rows)
    results = results.sort_values(
        by=["cv_pr_auc", "cv_roc_auc", "cv_f1_constrained"],
        ascending=False,
    ).reset_index(drop=True)
    results.attrs["convergence_warnings"] = warnings_record
    return results


def compare_feature_sets(
    data: pd.DataFrame,
    train_idx: np.ndarray,
    feature_sets: list[str] | None = None,
    quick: bool = False,
) -> pd.DataFrame:
    """
    For each feature set, run a reduced LR grid on the training split and
    return the best row per feature set (by CV PR-AUC).
    """
    if feature_sets is None:
        feature_sets = list(FEATURE_SETS.keys())

    # Quick mode: coarse C grid, class_weight only (no oversample), L2 focus via small grid
    C_grid = [0.1, 0.5, 1.0] if quick else [0.05, 0.1, 0.5, 1.0, 2.0]
    reb = ["none"] if quick else ["none", "oversample"]

    best_rows = []
    for fs in feature_sets:
        X, y, num_cols, cat_cols = select_xy(data, fs)
        X_tr = X.iloc[train_idx].reset_index(drop=True)
        y_tr = y.iloc[train_idx].reset_index(drop=True)
        grid = run_experiment_grid(
            X_tr, y_tr, num_cols, cat_cols, fs, C_grid=C_grid, rebalance_options=reb
        )
        row = grid.iloc[0].to_dict()
        row["_grid_size"] = len(grid)
        best_rows.append(row)
    return pd.DataFrame(best_rows).sort_values("cv_pr_auc", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Final fit / holdout evaluation
# ---------------------------------------------------------------------------
@dataclass
class FittedModelBundle:
    pipeline: Pipeline
    feature_set: str
    num_cols: list[str]
    cat_cols: list[str]
    C: float
    class_weight: Any
    rebalance: str
    penalty: str
    threshold: float
    threshold_mode: str
    oof_probs: np.ndarray
    train_index: np.ndarray
    test_index: np.ndarray
    experiment_table: pd.DataFrame
    feature_set_comparison: pd.DataFrame
    threshold_table_oof: pd.DataFrame
    customer_ids: pd.Series
    engineered_data: pd.DataFrame
    metrics_cv: dict[str, float] = field(default_factory=dict)
    metrics_test: dict[str, float] = field(default_factory=dict)
    # Audit transparency fields
    threshold_feasible: bool = True
    threshold_note: str = ""
    threshold_fallback: Optional[str] = None
    convergence_warnings: list[str] = field(default_factory=list)
    metrics_nested_cv: dict[str, float] = field(default_factory=dict)
    fairness_by_feature_set: pd.DataFrame = field(default_factory=pd.DataFrame)


def classification_metrics(
    y_true: np.ndarray | pd.Series, probs: np.ndarray, threshold: float
) -> dict[str, float]:
    y_true = np.asarray(y_true).astype(int)
    pred = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probs)) if len(np.unique(y_true)) > 1 else float("nan"),
        "pr_auc": float(average_precision_score(y_true, probs)),
        "brier": float(brier_score_loss(y_true, probs)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "threshold": float(threshold),
        "prevalence": float(np.mean(y_true)),
    }


def nested_cv_metrics(
    X: pd.DataFrame,
    y: pd.Series,
    num_cols: list[str],
    cat_cols: list[str],
    C_grid: list[float] | None = None,
    rebalance_options: list[str] | None = None,
    n_splits: int = 5,
    inner_splits: int = 4,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """
    Nested cross-validation for a less optimistic ranking estimate.

    The outer loop holds out a fold; the inner loop selects the LR configuration
    by inner-CV PR-AUC using only the outer-training data. The selected config is
    refit on the outer-training fold and scored on the untouched outer fold.

    Only threshold-free ranking metrics are reported (ROC-AUC / PR-AUC). Threshold
    selection adds its own optimism and is reported separately on OOF data.
    """
    if C_grid is None:
        C_grid = [0.1, 0.5, 1.0]
    if rebalance_options is None:
        rebalance_options = ["none"]

    outer = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    oof = np.zeros(len(y), dtype=float)
    chosen: list[dict[str, Any]] = []
    warnings_record: list[str] = []

    for fold_idx, (tr_idx, te_idx) in enumerate(outer.split(X, y)):
        X_tr = X.iloc[tr_idx].reset_index(drop=True)
        y_tr = y.iloc[tr_idx].reset_index(drop=True)
        inner_grid = run_experiment_grid(
            X_tr,
            y_tr,
            num_cols,
            cat_cols,
            "inner_selection",
            C_grid=C_grid,
            rebalance_options=rebalance_options,
            n_splits=inner_splits,
        )
        winner = inner_grid.iloc[0]
        cw_raw = winner["class_weight"]
        pipe = build_logreg_pipeline(
            num_cols,
            cat_cols,
            C=float(winner["C"]),
            class_weight=None if cw_raw == "None" else cw_raw,
            penalty=winner["penalty"],
        )
        X_fit, y_fit = rebalance_training_data(
            X_tr, y_tr, strategy=winner["rebalance"], random_state=random_state + fold_idx
        )
        fitted, messages = _fit_capture_warnings(pipe, X_fit, y_fit)
        warnings_record.extend(f"nested fold {fold_idx}: {m}" for m in messages)
        oof[te_idx] = fitted.predict_proba(X.iloc[te_idx])[:, 1]
        chosen.append(
            {
                "outer_fold": fold_idx,
                "penalty": winner["penalty"],
                "C": float(winner["C"]),
                "class_weight": cw_raw,
                "rebalance": winner["rebalance"],
                "inner_cv_pr_auc": float(winner["cv_pr_auc"]),
            }
        )

    return {
        "nested_cv_roc_auc": float(roc_auc_score(y, oof)),
        "nested_cv_pr_auc": float(average_precision_score(y, oof)),
        "nested_cv_selected_configs": chosen,
        "nested_cv_warnings": warnings_record,
        "selection_optimism_pr_auc": None,  # filled by caller if it has the flat CV score
    }


def train_geldium_model(
    df: pd.DataFrame,
    test_size: float = 0.20,
    threshold_mode: str = "constrained_f1",
    quick: bool = False,
    preferred_feature_set: Optional[str] = None,
    nested_cv: bool = False,
) -> FittedModelBundle:
    """
    End-to-end reproducible training:
    1) Engineer features
    2) Stratified train/test split (test held out)
    3) Compare feature sets + LR configs on training OOF CV
    4) Select best by CV PR-AUC
    5) Choose threshold on OOF probabilities only
    6) Refit on full training set; evaluate test once

    ``nested_cv=True`` additionally reports a nested-CV ranking estimate, which
    removes the configuration-selection optimism of the flat OOF score.
    """
    data = engineer_features(df)
    y_all = data[TARGET_COL].astype(int)
    indices = np.arange(len(data))
    train_idx, test_idx = train_test_split(
        indices,
        test_size=test_size,
        random_state=RANDOM_STATE,
        stratify=y_all,
    )

    # Feature-set bakeoff on training data
    fs_list = list(FEATURE_SETS.keys()) if preferred_feature_set is None else [preferred_feature_set]
    if preferred_feature_set is None:
        fs_comparison = compare_feature_sets(data, train_idx, feature_sets=fs_list, quick=quick)
        best_fs_row = fs_comparison.iloc[0]
        feature_set = best_fs_row["feature_set"]
    else:
        feature_set = preferred_feature_set
        fs_comparison = compare_feature_sets(data, train_idx, feature_sets=[feature_set], quick=quick)
        best_fs_row = fs_comparison.iloc[0]

    X, y, num_cols, cat_cols = select_xy(data, feature_set)
    X_train = X.iloc[train_idx].reset_index(drop=True)
    y_train = y.iloc[train_idx].reset_index(drop=True)
    X_test = X.iloc[test_idx].reset_index(drop=True)
    y_test = y.iloc[test_idx].reset_index(drop=True)

    # Full grid for the winning feature set (for experiment log)
    C_grid = [0.05, 0.1, 0.5, 1.0, 2.0] if quick else None
    reb = ["none"] if quick else None
    experiment_table = run_experiment_grid(
        X_train, y_train, num_cols, cat_cols, feature_set, C_grid=C_grid, rebalance_options=reb
    )
    winner = experiment_table.iloc[0]
    C = float(winner["C"])
    cw_raw = winner["class_weight"]
    class_weight = None if cw_raw == "None" else cw_raw
    rebalance = winner["rebalance"]
    penalty = winner["penalty"]

    pipe = build_logreg_pipeline(num_cols, cat_cols, C=C, class_weight=class_weight, penalty=penalty)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    oof_warnings: list[str] = []
    oof = cv_oof_probabilities(
        pipe, X_train, y_train, cv, rebalance_strategy=rebalance, warning_sink=oof_warnings
    )

    selection = select_threshold_detailed(y_train, oof, mode=threshold_mode)
    thr = selection.threshold
    thr_table = selection.table
    if not selection.constraints_satisfied and selection.constraints_requested:
        print(
            "WARNING: constrained threshold is INFEASIBLE on OOF data — "
            f"fallback={selection.fallback_used}. {selection.note}"
        )
    metrics_cv = classification_metrics(y_train, oof, thr)
    metrics_cv["cv_roc_auc_oof"] = float(roc_auc_score(y_train, oof))
    metrics_cv["cv_pr_auc_oof"] = float(average_precision_score(y_train, oof))
    metrics_cv["cv_selection_optimistic"] = 1.0  # config + threshold chosen on this OOF

    # Final fit on full training set (with chosen rebalance)
    X_tr_final, y_tr_final = rebalance_training_data(
        X_train, y_train, strategy=rebalance, random_state=RANDOM_STATE
    )
    final_pipe = clone(pipe)
    final_pipe, final_warnings = _fit_capture_warnings(final_pipe, X_tr_final, y_tr_final)

    test_probs = final_pipe.predict_proba(X_test)[:, 1]
    metrics_test = classification_metrics(y_test, test_probs, thr)

    convergence_warnings = (
        list(experiment_table.attrs.get("convergence_warnings", []))
        + oof_warnings
        + final_warnings
    )

    nested_metrics: dict[str, Any] = {}
    if nested_cv:
        nested_metrics = nested_cv_metrics(
            X_train,
            y_train,
            num_cols,
            cat_cols,
            C_grid=[0.1, 0.5, 1.0] if quick else None,
            rebalance_options=["none"] if quick else None,
        )
        nested_metrics["selection_optimism_pr_auc"] = (
            float(metrics_cv["cv_pr_auc_oof"] - nested_metrics["nested_cv_pr_auc"])
        )
        nested_metrics["selection_optimism_roc_auc"] = (
            float(metrics_cv["cv_roc_auc_oof"] - nested_metrics["nested_cv_roc_auc"])
        )
        convergence_warnings.extend(nested_metrics.get("nested_cv_warnings", []))

    return FittedModelBundle(
        pipeline=final_pipe,
        feature_set=feature_set,
        num_cols=num_cols,
        cat_cols=cat_cols,
        C=C,
        class_weight=class_weight,
        rebalance=rebalance,
        penalty=penalty,
        threshold=thr,
        threshold_mode=threshold_mode,
        oof_probs=oof,
        train_index=train_idx,
        test_index=test_idx,
        experiment_table=experiment_table,
        feature_set_comparison=fs_comparison,
        threshold_table_oof=thr_table,
        customer_ids=data[ID_COL],
        engineered_data=data,
        metrics_cv=metrics_cv,
        metrics_test=metrics_test,
        threshold_feasible=(
            selection.constraints_satisfied if selection.constraints_requested else True
        ),
        threshold_note=selection.note,
        threshold_fallback=selection.fallback_used,
        convergence_warnings=convergence_warnings,
        metrics_nested_cv=nested_metrics,
    )


# ---------------------------------------------------------------------------
# Coefficient / customer explanations
# ---------------------------------------------------------------------------
def get_coefficient_frame(pipeline: Pipeline) -> pd.DataFrame:
    """Return standardized-space coefficients with feature names."""
    pre = pipeline.named_steps["pre"]
    clf = pipeline.named_steps["clf"]
    names = pre.get_feature_names_out()
    coefs = clf.coef_.ravel()
    out = pd.DataFrame({"feature": names, "coefficient": coefs})
    out["abs_coefficient"] = out["coefficient"].abs()
    out["direction"] = np.where(out["coefficient"] >= 0, "increases log-odds", "decreases log-odds")
    return out.sort_values("abs_coefficient", ascending=False).reset_index(drop=True)


def transform_with_feature_names(pipeline: Pipeline, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    pre = pipeline.named_steps["pre"]
    Xt = pre.transform(X)
    names = pre.get_feature_names_out()
    return Xt, names


def explain_customer(
    bundle: FittedModelBundle,
    customer_id: str,
    top_k: int = 8,
) -> dict[str, Any]:
    """
    Coefficient-contribution explanation for one Customer_ID using the fitted LR.
    Contribution_i ≈ coefficient_i * standardized_feature_i (+ intercept separately).
    """
    data = bundle.engineered_data
    row = data[data[ID_COL] == customer_id]
    if row.empty:
        raise KeyError(f"Customer_ID not found: {customer_id}")

    X_row = row[bundle.num_cols + bundle.cat_cols]
    pipe = bundle.pipeline
    Xt, names = transform_with_feature_names(pipe, X_row)
    clf = pipe.named_steps["clf"]
    coefs = clf.coef_.ravel()
    intercept = float(clf.intercept_[0])
    contrib = coefs * Xt.ravel()
    contrib_df = (
        pd.DataFrame({"feature": names, "value_transformed": Xt.ravel(), "coefficient": coefs, "contribution": contrib})
        .sort_values("contribution", key=lambda s: s.abs(), ascending=False)
        .reset_index(drop=True)
    )

    prob = float(pipe.predict_proba(X_row)[:, 1][0])
    pred = int(prob >= bundle.threshold)
    actual = int(row[TARGET_COL].iloc[0])
    if customer_id in bundle.customer_ids.iloc[bundle.test_index].values:
        split = "test"
    elif customer_id in bundle.customer_ids.iloc[bundle.train_index].values:
        split = "train"
    else:
        split = "unknown"

    # Interpretive tiers, NOT statistically calibrated risk bands. They are
    # simple multiples of the decision threshold and should not be read as
    # probabilities of delinquency.
    if prob >= max(bundle.threshold, 0.65):
        risk = "High"
    elif prob >= bundle.threshold:
        risk = "Elevated"
    elif prob >= bundle.threshold * 0.5:
        risk = "Moderate"
    else:
        risk = "Lower"

    profile_cols = [
        ID_COL, "Age", "Income", "Credit_Score", "Credit_Utilization",
        "Missed_Payments", "Loan_Balance", "Debt_to_Income_Ratio",
        "Employment_Status", "Employment_Status_Clean", "Account_Tenure",
        "Credit_Card_Type", "Location", TARGET_COL,
    ]
    profile = row[profile_cols].iloc[0].to_dict()

    return {
        "customer_id": customer_id,
        "split": split,
        "profile": profile,
        "actual_label": actual,
        "predicted_probability": prob,
        "predicted_class": pred,
        "threshold": bundle.threshold,
        "risk_category": risk,
        "risk_category_basis": "heuristic threshold multiple; not a calibrated risk band",
        "risk_category_is_calibrated": False,
        "intercept": intercept,
        "log_odds": float(intercept + contrib.sum()),
        "top_positive_contributions": contrib_df[contrib_df["contribution"] > 0].head(top_k).to_dict("records"),
        "top_negative_contributions": contrib_df[contrib_df["contribution"] < 0].head(top_k).to_dict("records"),
        "all_contributions": contrib_df,
    }


# ---------------------------------------------------------------------------
# Fairness audit
# ---------------------------------------------------------------------------
def _wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = successes / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    margin = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (float(max(0, center - margin)), float(min(1, center + margin)))


def fairness_audit(
    y_true: np.ndarray | pd.Series,
    probs: np.ndarray,
    groups: pd.Series,
    threshold: float,
    group_name: str,
) -> pd.DataFrame:
    """
    Group-wise rates at a fixed threshold.
    Disparate-impact ratio = P(pred=1 | group) / P(pred=1 | reference),
    reference = largest group. Not a legal determination.
    """
    y_true = np.asarray(y_true).astype(int)
    pred = (np.asarray(probs) >= threshold).astype(int)
    groups = pd.Series(groups).reset_index(drop=True)
    rows = []
    overall_pp = pred.mean()
    # Reference = largest group
    ref = groups.value_counts().idxmax()
    ref_pp = pred[groups == ref].mean() if (groups == ref).any() else np.nan

    for g, idx in groups.groupby(groups).groups.items():
        idx = list(idx)
        yt = y_true[idx]
        pr = pred[idx]
        n = len(idx)
        n_pos = int((yt == 1).sum())
        n_neg = int((yt == 0).sum())
        fp = int(((pr == 1) & (yt == 0)).sum())
        tp = int(((pr == 1) & (yt == 1)).sum())
        pp = float(pr.mean())
        fpr = fp / n_neg if n_neg else float("nan")
        tpr = tp / n_pos if n_pos else float("nan")
        di = pp / ref_pp if ref_pp and ref_pp > 0 else float("nan")
        fpr_ci = _wilson_interval(fp, n_neg) if n_neg else (float("nan"), float("nan"))
        rows.append(
            {
                "group_feature": group_name,
                "group": g,
                "n": n,
                "is_reference": bool(g == ref),
                "actual_delinquency_rate": float(yt.mean()),
                "predicted_positive_rate": pp,
                "false_positive_rate": fpr,
                "true_positive_rate": tpr,
                "disparate_impact_vs_ref": di,
                "fpr_ci_low": fpr_ci[0],
                "fpr_ci_high": fpr_ci[1],
                "small_sample_flag": n < 30 or n_pos < 5 or n_neg < 10,
            }
        )
    out = pd.DataFrame(rows).sort_values("n", ascending=False).reset_index(drop=True)
    out.attrs["overall_predicted_positive_rate"] = overall_pp
    out.attrs["reference_group"] = ref
    out.attrs["notes"] = (
        "Disparate-impact ratios and FPR gaps are descriptive. "
        "The 0.80 rule of thumb is not a universal legal test. "
        "Small subgroups have wide uncertainty."
    )
    return out


def run_fairness_suite(bundle: FittedModelBundle) -> dict[str, pd.DataFrame]:
    """Fairness metrics on the held-out test set at the selected threshold."""
    data = bundle.engineered_data.iloc[bundle.test_index].reset_index(drop=True)
    X = data[bundle.num_cols + bundle.cat_cols]
    y = data[TARGET_COL].astype(int).values
    probs = bundle.pipeline.predict_proba(X)[:, 1]
    thr = bundle.threshold

    age_bins = pd.cut(
        data["Age"],
        bins=[17, 29, 39, 49, 59, 80],
        labels=["18-29", "30-39", "40-49", "50-59", "60+"],
    )
    return {
        "age_group": fairness_audit(y, probs, age_bins.astype(str), thr, "Age_Group"),
        "location": fairness_audit(y, probs, data["Location"], thr, "Location"),
        "employment": fairness_audit(
            y, probs, data["Employment_Status_Clean"], thr, "Employment_Status_Clean"
        ),
        "credit_card_type": fairness_audit(
            y, probs, data["Credit_Card_Type"], thr, "Credit_Card_Type"
        ),
    }


def compare_feature_set_fairness(
    df: pd.DataFrame,
    feature_sets: list[str] | None = None,
    test_size: float = 0.20,
    C: float = 0.5,
    class_weight: Optional[str] = "balanced",
) -> pd.DataFrame:
    """
    Measure — not assume — fairness across feature sets on a common test cohort.

    Each feature set is trained with the *same* fixed Logistic Regression
    configuration and the *same* stratified split, so differences in group rates
    are attributable to the features rather than to tuning. The threshold is
    selected on each set's OOF probabilities and its feasibility is recorded.

    Returns one row per (feature_set, protected attribute) with FPR spread and
    disparate-impact spread on the held-out test set.
    """
    if feature_sets is None:
        feature_sets = list(FEATURE_SETS.keys())

    data = engineer_features(df)
    y_all = data[TARGET_COL].astype(int)
    indices = np.arange(len(data))
    train_idx, test_idx = train_test_split(
        indices, test_size=test_size, random_state=RANDOM_STATE, stratify=y_all
    )
    test_data = data.iloc[test_idx].reset_index(drop=True)

    age_bins = pd.cut(
        test_data["Age"],
        bins=[17, 29, 39, 49, 59, 80],
        labels=["18-29", "30-39", "40-49", "50-59", "60+"],
    ).astype(str)
    group_defs = {
        "Age_Group": age_bins,
        "Location": test_data["Location"],
        "Employment_Status_Clean": test_data["Employment_Status_Clean"],
        "Credit_Card_Type": test_data["Credit_Card_Type"],
    }

    rows: list[dict[str, Any]] = []
    for fs in feature_sets:
        X, y, num_cols, cat_cols = select_xy(data, fs)
        X_train = X.iloc[train_idx].reset_index(drop=True)
        y_train = y.iloc[train_idx].reset_index(drop=True)
        X_test = X.iloc[test_idx].reset_index(drop=True)
        y_test = y.iloc[test_idx].reset_index(drop=True)

        pipe = build_logreg_pipeline(num_cols, cat_cols, C=C, class_weight=class_weight)
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
        oof = cv_oof_probabilities(pipe, X_train, y_train, cv, rebalance_strategy="none")
        selection = select_threshold_detailed(y_train, oof, mode="constrained_f1")
        fitted, _ = _fit_capture_warnings(clone(pipe), X_train, y_train)
        probs = fitted.predict_proba(X_test)[:, 1]
        test_metrics = classification_metrics(y_test, probs, selection.threshold)

        for attribute, groups in group_defs.items():
            frame = fairness_audit(
                y_test, probs, groups, selection.threshold, attribute
            )
            valid = frame.dropna(subset=["false_positive_rate"])
            fpr_gap = float(valid["false_positive_rate"].max() - valid["false_positive_rate"].min())
            di = frame["disparate_impact_vs_ref"].replace([np.inf, -np.inf], np.nan).dropna()
            rows.append(
                {
                    "feature_set": fs,
                    "group_attribute": attribute,
                    "n_groups": int(len(valid)),
                    "small_sample_groups": int(frame["small_sample_flag"].sum()),
                    "fpr_min": float(valid["false_positive_rate"].min()),
                    "fpr_max": float(valid["false_positive_rate"].max()),
                    "fpr_gap": fpr_gap,
                    "di_min": float(di.min()) if len(di) else float("nan"),
                    "di_max": float(di.max()) if len(di) else float("nan"),
                    "threshold": selection.threshold,
                    "threshold_feasible": bool(selection.constraints_satisfied),
                    "test_pr_auc": test_metrics["pr_auc"],
                    "test_roc_auc": test_metrics["roc_auc"],
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Bootstrap uncertainty (test metrics)
# ---------------------------------------------------------------------------
def bootstrap_metric_intervals(
    y_true: np.ndarray,
    probs: np.ndarray,
    threshold: float,
    n_boot: int = 400,
    seed: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Bootstrap percentile intervals for test metrics (small-n uncertainty)."""
    rng = np.random.RandomState(seed)
    y_true = np.asarray(y_true).astype(int)
    records = {k: [] for k in ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]}
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.randint(0, n, size=n)
        yt, pr = y_true[idx], probs[idx]
        if len(np.unique(yt)) < 2:
            continue
        m = classification_metrics(yt, pr, threshold)
        for k in records:
            records[k].append(m[k])
    rows = []
    for k, vals in records.items():
        arr = np.asarray(vals, dtype=float)
        rows.append(
            {
                "metric": k,
                "mean": float(np.mean(arr)),
                "ci05": float(np.percentile(arr, 5)),
                "ci95": float(np.percentile(arr, 95)),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Reporting helpers
# ---------------------------------------------------------------------------
def all_positive_baseline_f1(prevalence: float) -> float:
    """F1 obtained by predicting every customer delinquent."""
    # precision=p, recall=1 → F1 = 2p/(1+p)
    return float(2 * prevalence / (1 + prevalence))


def summarize_bundle(bundle: FittedModelBundle) -> str:
    p = bundle.metrics_test.get("prevalence", 0.16)
    feas = (
        "YES" if bundle.threshold_feasible else f"NO (fallback={bundle.threshold_fallback})"
    )
    lines = [
        "GELDIUM Logistic Regression — Summary",
        f"Feature set        : {bundle.feature_set}",
        f"Penalty / C        : {bundle.penalty} / {bundle.C}",
        f"class_weight       : {bundle.class_weight}",
        f"rebalance          : {bundle.rebalance}",
        f"threshold_mode     : {bundle.threshold_mode} @ {bundle.threshold:.3f}",
        f"threshold feasible : {feas}",
        f"threshold note     : {bundle.threshold_note}",
        f"CV  ROC-AUC / PR-AUC: {bundle.metrics_cv.get('roc_auc', float('nan')):.4f} / "
        f"{bundle.metrics_cv.get('pr_auc', float('nan')):.4f}  [selection-optimistic]",
        f"CV  P / R / F1     : {bundle.metrics_cv.get('precision', float('nan')):.4f} / "
        f"{bundle.metrics_cv.get('recall', float('nan')):.4f} / {bundle.metrics_cv.get('f1', float('nan')):.4f}",
        f"Test ROC-AUC / PR-AUC: {bundle.metrics_test.get('roc_auc', float('nan')):.4f} / "
        f"{bundle.metrics_test.get('pr_auc', float('nan')):.4f}",
        f"Test P / R / F1    : {bundle.metrics_test.get('precision', float('nan')):.4f} / "
        f"{bundle.metrics_test.get('recall', float('nan')):.4f} / {bundle.metrics_test.get('f1', float('nan')):.4f}",
        f"All-positive F1 baseline (prevalence={p:.3f}): {all_positive_baseline_f1(p):.4f}",
        f"Convergence warnings: {len(bundle.convergence_warnings)}",
    ]
    if bundle.metrics_nested_cv:
        lines.append(
            f"Nested CV ROC-AUC / PR-AUC: "
            f"{bundle.metrics_nested_cv.get('nested_cv_roc_auc', float('nan')):.4f} / "
            f"{bundle.metrics_nested_cv.get('nested_cv_pr_auc', float('nan')):.4f}"
        )
        lines.append(
            "Selection optimism (flat CV − nested PR-AUC): "
            f"{bundle.metrics_nested_cv.get('selection_optimism_pr_auc', float('nan')):+.4f}"
        )
    return "\n".join(lines)


def export_reports(
    bundle: FittedModelBundle,
    quality_report: dict[str, Any],
    fairness: dict[str, pd.DataFrame],
    out_dir: str | Path,
) -> None:
    """Write markdown / csv artifacts for the deliverables."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle.experiment_table.to_csv(out_dir / "experiment_comparison.csv", index=False)
    bundle.feature_set_comparison.to_csv(out_dir / "feature_set_comparison.csv", index=False)
    bundle.threshold_table_oof.to_csv(out_dir / "threshold_table_oof.csv", index=False)
    get_coefficient_frame(bundle.pipeline).to_csv(out_dir / "coefficients.csv", index=False)

    for name, frame in fairness.items():
        frame.to_csv(out_dir / f"fairness_{name}.csv", index=False)

    if not bundle.fairness_by_feature_set.empty:
        bundle.fairness_by_feature_set.to_csv(
            out_dir / "fairness_by_feature_set.csv", index=False
        )

    with open(out_dir / "data_quality_report.json", "w", encoding="utf-8") as f:
        json.dump(quality_report, f, indent=2)

    nested_md = ""
    if bundle.metrics_nested_cv:
        nested_md = f"""
## Nested cross-validation (selection-optimistic correction)
| Metric | Value |
|--------|------:|
| Nested CV ROC-AUC | {bundle.metrics_nested_cv.get('nested_cv_roc_auc', float('nan')):.4f} |
| Nested CV PR-AUC | {bundle.metrics_nested_cv.get('nested_cv_pr_auc', float('nan')):.4f} |
| Flat-CV minus nested PR-AUC (optimism) | {bundle.metrics_nested_cv.get('selection_optimism_pr_auc', float('nan')):+.4f} |

The flat OOF score above is **optimistic** because the same OOF predictions were
used to choose the configuration and the threshold.
"""

    warnings_md = (
        "\n".join(f"- {w}" for w in bundle.convergence_warnings)
        if bundle.convergence_warnings
        else "- None. All Logistic Regression fits converged without warning."
    )

    eval_md = f"""# GELDIUM Model Evaluation Report

## Model
- Algorithm: Logistic Regression only
- Feature set: `{bundle.feature_set}`
- Penalty: `{bundle.penalty}`, C=`{bundle.C}`
- class_weight: `{bundle.class_weight}`
- Training rebalance: `{bundle.rebalance}`
- Threshold mode: `{bundle.threshold_mode}` @ **{bundle.threshold:.3f}**
- Threshold constraints satisfied: **{bundle.threshold_feasible}**
  ({bundle.threshold_note})

## Cross-validation (training OOF — selection-optimistic)
| Metric | Value |
|--------|------:|
| ROC-AUC | {bundle.metrics_cv.get('roc_auc', float('nan')):.4f} |
| PR-AUC | {bundle.metrics_cv.get('pr_auc', float('nan')):.4f} |
| Precision | {bundle.metrics_cv.get('precision', float('nan')):.4f} |
| Recall | {bundle.metrics_cv.get('recall', float('nan')):.4f} |
| F1 | {bundle.metrics_cv.get('f1', float('nan')):.4f} |
| Accuracy | {bundle.metrics_cv.get('accuracy', float('nan')):.4f} |
{nested_md}
## Final test set (single evaluation)
| Metric | Value |
|--------|------:|
| ROC-AUC | {bundle.metrics_test.get('roc_auc', float('nan')):.4f} |
| PR-AUC | {bundle.metrics_test.get('pr_auc', float('nan')):.4f} |
| Precision | {bundle.metrics_test.get('precision', float('nan')):.4f} |
| Recall | {bundle.metrics_test.get('recall', float('nan')):.4f} |
| F1 | {bundle.metrics_test.get('f1', float('nan')):.4f} |
| Accuracy | {bundle.metrics_test.get('accuracy', float('nan')):.4f} |
| TP / FP / TN / FN | {bundle.metrics_test.get('tp')} / {bundle.metrics_test.get('fp')} / {bundle.metrics_test.get('tn')} / {bundle.metrics_test.get('fn')} |

## Important baselines
- Positive prevalence (test): {bundle.metrics_test.get('prevalence', float('nan')):.4f}
- All-positive classifier F1: {all_positive_baseline_f1(bundle.metrics_test.get('prevalence', 0.16)):.4f}
- PR-AUC baseline (= prevalence): {bundle.metrics_test.get('prevalence', float('nan')):.4f}

## Convergence warnings (not suppressed)
{warnings_md}

## Interpretation
Scores near 0.5 ROC-AUC / prevalence-level PR-AUC indicate **weak predictive signal**
in this 500-row workbook. Do not treat a high-recall / low-precision operating point
as evidence of a strong model.
"""
    (out_dir / "MODEL_EVALUATION_REPORT.md").write_text(eval_md, encoding="utf-8")

    fair_lines = [
        "# GELDIUM Fairness Audit Report",
        "",
        f"Evaluation split: **held-out test set**. Threshold: **{bundle.threshold:.3f}**.",
        "",
        "These metrics are descriptive. They are **not** a legal determination of",
        "unlawful discrimination. The 0.80 disparate-impact heuristic is a rule of",
        "thumb only. Subgroups with `small_sample_flag=True` are statistically fragile.",
        "",
    ]
    for name, frame in fairness.items():
        fair_lines.append(f"## {name}")
        fair_lines.append("")
        # Avoid pandas.to_markdown dependency on the optional `tabulate` package
        fair_lines.append("```")
        fair_lines.append(frame.to_string(index=False))
        fair_lines.append("```")
        fair_lines.append("")

    if not bundle.fairness_by_feature_set.empty:
        fair_lines.append("## Fairness by feature set (common test cohort, fixed config)")
        fair_lines.append("")
        fair_lines.append(
            "These comparisons train every feature set with the same Logistic "
            "Regression settings on the same split, so the differences come from "
            "the features. `reduced_demographic` removes Age/Location/Employment "
            "but retains Credit_Card_Type, which may proxy for protected traits: "
            "its fairness must be verified, not assumed."
        )
        fair_lines.append("")
        fair_lines.append("```")
        fair_lines.append(bundle.fairness_by_feature_set.to_string(index=False))
        fair_lines.append("```")
        fair_lines.append("")

    (out_dir / "FAIRNESS_AUDIT_REPORT.md").write_text("\n".join(fair_lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(
    data_path: str = "Delinquency_prediction_dataset.xlsx",
    quick: bool = False,
    out_dir: str = "geldium_outputs",
    nested_cv: bool = False,
    compare_fairness: bool = False,
) -> FittedModelBundle:
    print("=" * 72)
    print("GELDIUM — Logistic Regression Upgrade")
    print("=" * 72)

    df = load_dataset(data_path)
    quality = build_data_quality_report(df)
    print("\n[Data quality — verified]")
    vf = quality["verified_facts"]
    print(f"  Rows={vf['n_rows']}, target={vf['target_counts']}, prevalence={vf['target_prevalence']:.3f}")
    print(f"  Missing: Income={vf['missing_values'].get('Income')}, "
          f"Loan_Balance={vf['missing_values'].get('Loan_Balance')}, "
          f"Credit_Score={vf['missing_values'].get('Credit_Score')}")
    print(f"  Credit_Utilization>1: {vf['credit_utilization_gt_1_count']}")
    print(f"  Non-positive Income: {vf['non_positive_income_count']}")
    print(f"  Unrecognized month statuses: {vf['unrecognized_month_status_count']}")
    print(f"  Missed_Payments vs Month Missed mismatches: "
          f"{vf['missed_payments_vs_month_missed_mismatches']}/{vf['n_rows']}")
    print(f"  All-positive F1 baseline: {all_positive_baseline_f1(vf['target_prevalence']):.4f}")

    print("\n[Training — feature-set bakeoff + LR grid on training OOF CV]")
    bundle = train_geldium_model(
        df, quick=quick, threshold_mode="constrained_f1", nested_cv=nested_cv
    )
    print(summarize_bundle(bundle))

    print("\n[Feature-set comparison — best CV PR-AUC per set]")
    cols = ["feature_set", "cv_pr_auc", "cv_roc_auc", "cv_f1_constrained", "C", "class_weight", "rebalance"]
    print(bundle.feature_set_comparison[cols].to_string(index=False))

    print("\n[Top experiment rows for winning feature set]")
    show = ["penalty", "C", "class_weight", "rebalance", "cv_pr_auc", "cv_roc_auc",
            "cv_f1_constrained", "cv_f1_unconstrained", "threshold_constrained"]
    print(bundle.experiment_table[show].head(10).to_string(index=False))

    print("\n[Top coefficients]")
    print(get_coefficient_frame(bundle.pipeline).head(12).to_string(index=False))

    fairness = run_fairness_suite(bundle)
    print("\n[Fairness — Location (test)]")
    print(fairness["location"].to_string(index=False))

    if compare_fairness:
        print("\n[Fairness by feature set — common test cohort, fixed config]")
        bundle.fairness_by_feature_set = compare_feature_set_fairness(df)
        print(bundle.fairness_by_feature_set.to_string(index=False))

    export_reports(bundle, quality, fairness, out_dir)
    print(f"\nReports written to: {out_dir}/")
    return bundle


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="GELDIUM Logistic Regression trainer")
    parser.add_argument("--data", default="Delinquency_prediction_dataset.xlsx")
    parser.add_argument("--quick", action="store_true", help="Smaller grid for faster runs")
    parser.add_argument("--out", default="geldium_outputs")
    parser.add_argument(
        "--nested-cv", action="store_true", help="Also report a nested-CV ranking estimate"
    )
    parser.add_argument(
        "--compare-fairness",
        action="store_true",
        help="Compare group metrics across feature sets on a common test cohort",
    )
    args = parser.parse_args()
    main(
        data_path=args.data,
        quick=args.quick,
        out_dir=args.out,
        nested_cv=args.nested_cv,
        compare_fairness=args.compare_fairness,
    )
