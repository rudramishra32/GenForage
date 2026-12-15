"""
GELDIUM — controlled complete-case comparison
=============================================

The earlier comparison created *separate* train/test splits for the full dataset
and for the reduced dataset. Because rows with missing values were dropped
independently, the two models were scored on different customers — so the
comparison was not controlled.

This script fixes that by evaluating both feature sets on ONE shared cohort:

1. Define a single complete-case cohort (no missing values in any raw feature
   used by either model).
2. Make ONE stratified train/test split on that cohort.
3. Train both feature sets on the identical training rows, with the same fixed
   Logistic Regression configuration.
4. Evaluate both on the identical held-out test rows (same Customer_IDs).

Outputs
-------
geldium_outputs/complete_case_comparison.csv
geldium_outputs/COMPLETE_CASE_COMPARISON.md

Usage
-----
    python compare_complete_case.py
    python compare_complete_case.py --data Delinquency_prediction_dataset.xlsx
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

import geldium_upgraded_model as gm


DEFAULT_FEATURE_SETS = ["full_with_demographics", "reduced_demographic"]
FIXED_C = 0.5
FIXED_CLASS_WEIGHT = "balanced"
FIXED_PENALTY = "l2"
RANDOM_STATE = gm.RANDOM_STATE


def complete_case_mask(df: pd.DataFrame, feature_sets: list[str]) -> pd.Series:
    """Rows with no missing values in any raw feature required by the models."""
    needed: set[str] = set()
    for fs in feature_sets:
        raw = [
            c.replace("Employment_Status_Clean", "Employment_Status")
            for c in gm.FEATURE_SETS[fs]["num"] + gm.FEATURE_SETS[fs]["cat"]
        ]
        needed.update(raw)
    needed.add(gm.TARGET_COL)
    # Keep only columns that exist in the raw workbook; engineered columns are
    # dropped because their source columns are already included (or are MONTH_COLS).
    raw_cols = [c for c in sorted(needed) if c in df.columns]
    raw_cols += [c for c in gm.MONTH_COLS if c not in raw_cols]
    return df[raw_cols].notna().all(axis=1)


def evaluate_feature_set(
    data: pd.DataFrame,
    feature_set: str,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
) -> dict[str, object]:
    X, y, num_cols, cat_cols = gm.select_xy(data, feature_set)
    X_train = X.iloc[train_idx].reset_index(drop=True)
    y_train = y.iloc[train_idx].reset_index(drop=True)
    X_test = X.iloc[test_idx].reset_index(drop=True)
    y_test = y.iloc[test_idx].reset_index(drop=True)

    pipe = gm.build_logreg_pipeline(
        num_cols,
        cat_cols,
        C=FIXED_C,
        class_weight=FIXED_CLASS_WEIGHT,
        penalty=FIXED_PENALTY,
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    oof = gm.cv_oof_probabilities(pipe, X_train, y_train, cv, rebalance_strategy="none")
    selection = gm.select_threshold_detailed(y_train, oof, mode="constrained_f1")

    fitted, messages = gm._fit_capture_warnings(gm.clone(pipe), X_train, y_train)
    probs = fitted.predict_proba(X_test)[:, 1]
    metrics = gm.classification_metrics(y_test, probs, selection.threshold)

    return {
        "feature_set": feature_set,
        "n_features_raw": len(num_cols) + len(cat_cols),
        "threshold": selection.threshold,
        "threshold_feasible": selection.constraints_satisfied,
        "cv_pr_auc": float(gm.average_precision_score(y_train, oof)),
        "test_pr_auc": metrics["pr_auc"],
        "test_roc_auc": metrics["roc_auc"],
        "test_precision": metrics["precision"],
        "test_recall": metrics["recall"],
        "test_f1": metrics["f1"],
        "test_brier": metrics["brier"],
        "test_tp": metrics["tp"],
        "test_fp": metrics["fp"],
        "test_tn": metrics["tn"],
        "test_fn": metrics["fn"],
        "convergence_warnings": len(messages),
        "_y_test": y_test.to_numpy(),
        "_probs": probs,
    }


def main(data_path: str, out_dir: str) -> pd.DataFrame:
    df = gm.load_dataset(data_path)
    feature_sets = list(DEFAULT_FEATURE_SETS)

    mask = complete_case_mask(df, feature_sets)
    cohort = df.loc[mask].reset_index(drop=True)
    print(f"Raw rows: {len(df)} | complete-case rows: {len(cohort)} "
          f"({len(cohort) / len(df):.1%})")

    data = gm.engineer_features(cohort)
    y_all = data[gm.TARGET_COL].astype(int)
    print(f"Complete-case positives: {int(y_all.sum())} / {len(data)} "
          f"(prevalence={y_all.mean():.3f})")

    indices = np.arange(len(data))
    train_idx, test_idx = train_test_split(
        indices,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y_all,
    )
    test_ids = data.loc[test_idx, gm.ID_COL].tolist()
    print(f"Shared test cohort: {len(test_idx)} rows "
          f"({int(y_all.iloc[test_idx].sum())} positives); identical Customer_IDs for both models")

    results = [
        evaluate_feature_set(data, fs, train_idx, test_idx) for fs in feature_sets
    ]

    # Sanity check: truly the same test labels for every model.
    labels = {tuple(r["_y_test"].tolist()) for r in results}
    if len(labels) != 1:
        raise RuntimeError("Models were not evaluated on the same test labels.")

    rows = [{k: v for k, v in r.items() if not k.startswith("_")} for r in results]
    table = pd.DataFrame(rows)

    base = table.loc[table["feature_set"] == feature_sets[0]].iloc[0]
    table["delta_pr_auc_vs_full"] = table["test_pr_auc"] - base["test_pr_auc"]
    table["delta_f1_vs_full"] = table["test_f1"] - base["test_f1"]

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "complete_case_comparison.csv", index=False)

    md = [
        "# GELDIUM complete-case comparison (controlled cohort)",
        "",
        f"- Raw rows: **{len(df)}**",
        f"- Complete-case cohort: **{len(cohort)}** rows "
        f"({len(cohort) / len(df):.1%})",
        f"- Shared test cohort: **{len(test_idx)}** rows "
        f"({int(y_all.iloc[test_idx].sum())} positives)",
        "- Both feature sets use the same split, the same training rows, the same",
        "  test rows, and the same fixed Logistic Regression configuration",
        "  (C=0.5, class_weight='balanced', L2, no resampling).",
        "- A threshold is selected on training OOF data per feature set; its",
        "  feasibility is shown rather than silently relaxed.",
        "",
        "## Results",
        "",
        table.to_string(index=False),
        "",
        "## Reading this",
        "",
        "Differences now reflect the feature sets, not a different test population.",
        "With ~n=80 positives overall the confidence intervals are wide; treat small",
        "PR-AUC deltas as noise unless the bootstrap intervals separate.",
    ]
    (out / "COMPLETE_CASE_COMPARISON.md").write_text("\n".join(md), encoding="utf-8")
    print(table.to_string(index=False))
    print(f"\nWrote {out / 'complete_case_comparison.csv'} and "
          f"{out / 'COMPLETE_CASE_COMPARISON.md'}")
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Controlled complete-case comparison")
    parser.add_argument("--data", default="Delinquency_prediction_dataset.xlsx")
    parser.add_argument("--out", default="geldium_outputs")
    args = parser.parse_args()
    main(data_path=args.data, out_dir=args.out)
