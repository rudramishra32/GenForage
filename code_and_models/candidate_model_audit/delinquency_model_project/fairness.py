"""Fairness audit across age, location, employment status and credit-card type.

Reports subgroup sizes, actual delinquency rate, selection rate, FPR, FNR,
TPR, disparate-impact ratio and Wilson-interval uncertainty where feasible.
Flags small groups. Disparity is not automatically proof of unlawful
discrimination.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats


def df_to_md(df: pd.DataFrame) -> str:
    if df.empty:
        return "(empty)"
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |",
             "| " + " | ".join("---" for _ in cols) + " |"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(v) for v in row.tolist()) + " |")
    return "\n".join(lines)

from config import NUMERIC_FEATURES, RANDOM_STATE


@dataclass
class SubgroupRow:
    group_feature: str
    group: str
    n: int
    n_positive_actual: int
    actual_delinquency_rate: float
    selection_rate: float  # fraction predicted positive
    fpr: float
    fnr: float
    tpr: float
    disparate_impact_vs_ref: Optional[float]
    fpr_ci_low: Optional[float]
    fpr_ci_high: Optional[float]
    small_sample_flag: bool


def _wilson_ci(count: int, n: int, z: float = 1.96) -> tuple[Optional[float], Optional[float]]:
    if n == 0:
        return None, None
    p = count / n
    denom = 1 + z**2 / n
    centre = p + z**2 / (2 * n)
    radius = z * np.sqrt((p * (1 - p) + z**2 / (4 * n)) / n)
    low = max(0.0, (centre - radius) / denom)
    high = min(1.0, (centre + radius) / denom)
    return float(low), float(high)


def _group_metrics(y_true, y_pred) -> dict:
    tn, fp, fn, tp = confusion_counts(y_true, y_pred)
    n = len(y_true)
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    selection_rate = (tp + fp) / n if n > 0 else 0.0
    actual_rate = (tp + fn) / n if n > 0 else 0.0
    return {
        "n": int(n),
        "n_positive_actual": int(tp + fn),
        "actual_delinquency_rate": float(actual_rate),
        "selection_rate": float(selection_rate),
        "fpr": float(fpr),
        "fnr": float(fnr),
        "tpr": float(tpr),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def confusion_counts(y_true, y_pred) -> tuple[int, int, int, int]:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    return tn, fp, fn, tp


def audit_subgroup(
    model, X: pd.DataFrame, y_true: pd.Series, threshold: float, feature: str, reference: Optional[str] = None
) -> list[SubgroupRow]:
    y_pred = model.predict(X, threshold=threshold)
    groups = X[feature].astype(str)
    rows = []
    ref_rate = None

    # Determine reference group: largest group by default, else specified.
    value_counts = groups.value_counts()
    if reference is None:
        reference = str(value_counts.index[0])

    # Compute reference FPR / selection rate for DI.
    ref_mask = groups == reference
    ref_metrics = _group_metrics(y_true[ref_mask], y_pred[ref_mask])
    ref_selection_rate = ref_metrics["selection_rate"]

    for group in value_counts.index:
        mask = groups == group
        m = _group_metrics(y_true[mask], y_pred[mask])
        n = m["n"]
        small = n < 30  # small-sample flag threshold

        # Disparate impact vs reference on selection rate.
        if ref_selection_rate > 0:
            di = m["selection_rate"] / ref_selection_rate
        else:
            di = None

        fpr_low, fpr_high = _wilson_ci(m["fp"], m["fp"] + m["tn"])

        rows.append(
            SubgroupRow(
                group_feature=feature,
                group=str(group),
                n=n,
                n_positive_actual=m["n_positive_actual"],
                actual_delinquency_rate=m["actual_delinquency_rate"],
                selection_rate=m["selection_rate"],
                fpr=m["fpr"],
                fnr=m["fnr"],
                tpr=m["tpr"],
                disparate_impact_vs_ref=di,
                fpr_ci_low=fpr_low,
                fpr_ci_high=fpr_high,
                small_sample_flag=bool(small),
            )
        )
    return rows


def fairness_report(model, X: pd.DataFrame, y_true: pd.Series, threshold: float, features=None) -> pd.DataFrame:
    if features is None:
        features = ["Age", "Location", "Employment_Status", "Credit_Card_Type"]

    all_rows = []
    for feature in features:
        if feature not in X.columns:
            continue
        # Bin Age into meaningful buckets for the audit.
        if feature == "Age":
            X_tmp = X.copy()
            X_tmp["_age_bin"] = pd.cut(
                X_tmp["Age"], bins=[17, 30, 45, 60, 75], labels=["18-30", "31-45", "46-60", "61-74"]
            )
            all_rows.extend(audit_subgroup(model, X_tmp, y_true, threshold, "_age_bin"))
        else:
            all_rows.extend(audit_subgroup(model, X, y_true, threshold, feature))

    records = [r.__dict__ for r in all_rows]
    return pd.DataFrame(records)
