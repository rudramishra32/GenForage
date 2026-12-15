"""End-to-end training: load, clean, split, run experiments, write reports.

Run:  python train.py
Produces reports/ and models/ inside the project folder.
The source workbook is never modified.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from config import (
    BUNDLE_PATH,
    CATEGORICAL_FEATURES,
    DATA_PATH,
    DEFAULT_FEATURES,
    MODELS_DIR,
    NUMERIC_FEATURES,
    PAYMENT_HISTORY_CATEGORICAL,
    PAYMENT_HISTORY_NUMERIC,
    REPORTS_DIR,
    RANDOM_STATE,
    TARGET,
)
from data import complete_case_frame, feature_lists, load_data, split_data, validate_schema
from evaluate import baselines, tune_and_evaluate
from fairness import fairness_report
from model import DelinquencyModel


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def df_to_md(df: pd.DataFrame) -> str:
    """Convert a DataFrame to a markdown table without the tabulate dependency."""
    if df.empty:
        return "(empty)"
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |",
             "| " + " | ".join("---" for _ in cols) + " |"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(v) for v in row.tolist()) + " |")
    return "\n".join(lines)


def write_csv(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8")


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ load
    df = load_data(str(DATA_PATH))
    df = clean_and_validate(df)

    # ------------------------------------------------------------------ split (stratified; test held out)
    train, val, test = split_data(df)

    print(f"Train: {len(train)} | Val: {len(val)} | Test: {len(test)}")
    print(f"Positive train: {int(train[TARGET].sum())} | val: {int(val[TARGET].sum())} | test: {int(test[TARGET].sum())}")

    X_train, y_train = train, train[TARGET]
    X_val, y_val = val, val[TARGET]
    X_test, y_test = test, test[TARGET]

    # ------------------------------------------------------------------ baselines (on test)
    base = baselines(y_test)

    # ------------------------------------------------------------------ experiments
    experiments = []

    # Experiment 1: default feature set (no payment history).
    num, cat = feature_lists(include_payment_history=False)
    res_default = tune_and_evaluate(X_train, y_train, X_val, y_val, X_test, y_test, "default_core_features")
    experiments.append(res_default)
    best_model = res_default["model"]

    # Experiment 2: default + Missed_Payments (payment history, labelled experiment).
    num2, cat2 = feature_lists(include_payment_history=True)
    # Only add Missed_Payments as numeric, keep months out for this variant.
    model2 = DelinquencyModel(numeric_features=NUMERIC_FEATURES + PAYMENT_HISTORY_NUMERIC,
                              categorical_features=CATEGORICAL_FEATURES.copy())
    # tune_and_evaluate builds its own pipeline from feature lists; to keep it simple
    # we run a dedicated grid for variant 2.
    res_missed = run_grid_experiment(
        X_train, y_train, X_val, y_val, X_test, y_test,
        "default_plus_missed_payments",
        numeric_features=NUMERIC_FEATURES + PAYMENT_HISTORY_NUMERIC,
        categorical_features=CATEGORICAL_FEATURES.copy(),
    )
    experiments.append(res_missed)

    # Experiment 3: default + month payment fields (all payment history).
    res_months = run_grid_experiment(
        X_train, y_train, X_val, y_val, X_test, y_test,
        "default_plus_month_payment_fields",
        numeric_features=NUMERIC_FEATURES.copy(),
        categorical_features=CATEGORICAL_FEATURES.copy() + PAYMENT_HISTORY_CATEGORICAL,
    )
    experiments.append(res_months)

    # ------------------------------------------------------------------ complete-case comparison (same test customers)
    cc_train = complete_case_frame(train, DEFAULT_FEATURES)
    cc_val = complete_case_frame(val, DEFAULT_FEATURES)
    removed_rows = len(train) - len(cc_train)
    removed_pos = int(train[TARGET].sum()) - int(cc_train[TARGET].sum())
    print(f"\nComplete-case removes {removed_rows} train rows ({removed_pos} positives).")

    res_cc = run_grid_experiment(
        cc_train, cc_train[TARGET], cc_val, cc_val[TARGET], X_test, y_test,
        "default_complete_case",
        numeric_features=NUMERIC_FEATURES.copy(),
        categorical_features=CATEGORICAL_FEATURES.copy(),
    )
    res_cc["complete_case_removed_rows"] = removed_rows
    res_cc["complete_case_removed_positives"] = removed_pos
    experiments.append(res_cc)

    # ------------------------------------------------------------------ save best model bundle
    best_model.save(BUNDLE_PATH)
    print(f"\nSaved model bundle to {BUNDLE_PATH}")

    # ------------------------------------------------------------------ reports
    write_experiment_table(experiments, base)
    write_model_evaluation_report(res_default, base)
    write_data_quality_report(df, train, val, test, removed_rows, removed_pos)
    write_fairness_report(best_model, X_test, y_test)

    print("\nReports written to", REPORTS_DIR)


def clean_and_validate(df: pd.DataFrame) -> pd.DataFrame:
    from data import clean_dataframe, validate_schema

    df = clean_dataframe(df)
    validate_schema(df)
    return df


def run_grid_experiment(X_train, y_train, X_val, y_val, X_test, y_test, name, numeric_features, categorical_features):
    """Grid search with per-config DelinquencyModel, mirroring tune_and_evaluate."""
    from config import GRID_CLASS_WEIGHT, GRID_C
    from evaluate import (
        bootstrap_ci,
        compute_metrics,
        cross_validate_model,
        select_threshold,
    )

    results = {
        "feature_set": name,
        "n_train": int(len(X_train)),
        "n_val": int(len(X_val)),
        "n_test": int(len(X_test)),
        "n_positive_train": int(np.sum(y_train)),
        "n_positive_test": int(np.sum(y_test)),
    }

    best = {"mean_f1": -1.0, "model": None, "params": None}
    for C in GRID_C:
        for cw in GRID_CLASS_WEIGHT:
            model = DelinquencyModel(
                numeric_features=numeric_features,
                categorical_features=categorical_features,
                C=C,
                class_weight=cw,
            )
            model.fit(X_train, y_train)
            cv = cross_validate_model(model, X_train, y_train)
            mean_f1 = cv.get("f1", {}).get("mean", float("nan"))
            if mean_f1 > best["mean_f1"]:
                best = {"mean_f1": mean_f1, "model": model, "params": {"C": C, "class_weight": cw}}

    model = best["model"]
    chosen_threshold, thr_info = select_threshold(model, X_val, y_val)
    model.threshold = chosen_threshold

    proba_test = model.predict_proba(X_test)
    y_pred_test = model.predict(X_test)
    test_metrics = compute_metrics(y_test, y_pred_test, proba_test, chosen_threshold)

    ci_f1 = bootstrap_ci(model, X_test, y_test, chosen_threshold, metric="f1")
    ci_roc = bootstrap_ci(model, X_test, y_test, chosen_threshold, metric="roc_auc")

    results.update(
        {
            "best_C": best["params"]["C"],
            "best_class_weight": best["params"]["class_weight"],
            "cv_f1_mean": best["mean_f1"],
            "chosen_threshold": chosen_threshold,
            "threshold_constraint_met": thr_info["constraint_met"],
            "threshold_note": thr_info["note"],
            "test_precision": test_metrics.precision,
            "test_recall": test_metrics.recall,
            "test_f1": test_metrics.f1,
            "test_accuracy": test_metrics.accuracy,
            "test_specificity": test_metrics.specificity,
            "test_roc_auc": test_metrics.roc_auc,
            "test_pr_auc": test_metrics.pr_auc,
            "test_prevalence": test_metrics.prevalence,
            "test_tn": test_metrics.tn,
            "test_fp": test_metrics.fp,
            "test_fn": test_metrics.fn,
            "test_tp": test_metrics.tp,
            "test_n": test_metrics.n,
            "test_n_positive": test_metrics.n_positive,
            "bootstrap_f1_mean": ci_f1["mean"],
            "bootstrap_f1_ci_low": ci_f1["ci_low"],
            "bootstrap_f1_ci_high": ci_f1["ci_high"],
            "bootstrap_roc_auc_mean": ci_roc["mean"],
            "bootstrap_roc_auc_ci_low": ci_roc["ci_low"],
            "bootstrap_roc_auc_ci_high": ci_roc["ci_high"],
            "model": model,
        }
    )
    return results


def _experiment_row(r: dict, base: dict) -> dict:
    return {
        "feature_set": r["feature_set"],
        "n_train": r["n_train"],
        "n_test": r["n_test"],
        "n_positive_test": r["test_n_positive"],
        "best_C": r["best_C"],
        "best_class_weight": r["best_class_weight"],
        "cv_f1_mean": round(r["cv_f1_mean"], 4),
        "chosen_threshold": round(r["chosen_threshold"], 4),
        "constraint_met": r["threshold_constraint_met"],
        "test_precision": round(r["test_precision"], 4),
        "test_recall": round(r["test_recall"], 4),
        "test_f1": round(r["test_f1"], 4),
        "test_accuracy": round(r["test_accuracy"], 4),
        "test_specificity": round(r["test_specificity"], 4),
        "test_roc_auc": round(r["test_roc_auc"], 4),
        "test_pr_auc": round(r["test_pr_auc"], 4),
        "bootstrap_f1_ci_low": round(r["bootstrap_f1_ci_low"], 4),
        "bootstrap_f1_ci_high": round(r["bootstrap_f1_ci_high"], 4),
        "complete_case_removed_rows": r.get("complete_case_removed_rows"),
        "complete_case_removed_positives": r.get("complete_case_removed_positives"),
    }


def write_experiment_table(experiments: list[dict], base: dict) -> None:
    rows = [_experiment_row(r, base) for r in experiments]
    df = pd.DataFrame(rows)
    write_csv(REPORTS_DIR / "experiment_results.csv", df)

    md = ["# Experiment Table", ""]
    md.append("All models use **Logistic Regression** only. CV = 5-fold stratified on development data; "
              "threshold chosen on validation data; final metrics on the held-out test set. "
              "Bootstrap 95% CIs (2000 resamples) for test F1.")
    md.append("")
    md.append(df_to_md(df.round(4)))
    md.append("")
    md.append("## Baselines (held-out test set)")
    md.append(f"- Majority-class (predict all negative): F1={base['majority_class_all_negative']['f1']:.4f}, "
              f"accuracy={base['majority_class_all_negative']['accuracy']:.4f}")
    md.append(f"- All-positive (predict all positive): F1={base['all_positive']['f1']:.4f}, "
              f"accuracy={base['all_positive']['accuracy']:.4f}")
    md.append("")
    md.append("## Notes")
    md.append("- Payment-history fields (Missed_Payments, Month_1..Month_6) are excluded from the default model: "
              "their timing is unknown and Missed_Payments disagrees with the month-level fields in 428/500 rows.")
    md.append("- Complete-case evaluation uses the same held-out test customers for a fair comparison.")
    write_text(REPORTS_DIR / "experiment_table.md", "\n".join(md))


def write_model_evaluation_report(r: dict, base: dict) -> None:
    lines = [
        "# Model Evaluation Report",
        "",
        f"**Algorithm:** Logistic Regression (only classifier used).",
        f"**Best regularization:** C={r['best_C']}, class_weight={r['best_class_weight']}",
        f"**Chosen threshold:** {r['chosen_threshold']:.4f} (chosen on validation data only)",
        f"**Threshold constraint met:** {r['threshold_constraint_met']}",
        "",
        f"### Threshold selection note",
        f"{r['threshold_note']}",
        "",
        "## Held-out test-set results (final, untouched during tuning)",
        "",
        "| Metric | Value | Bootstrap 95% CI |",
        "|---|---|---|",
        f"| Precision | {r['test_precision']:.4f} | -- |",
        f"| Recall (Sensitivity) | {r['test_recall']:.4f} | -- |",
        f"| F1 | {r['test_f1']:.4f} | [{r['bootstrap_f1_ci_low']:.4f}, {r['bootstrap_f1_ci_high']:.4f}] |",
        f"| Accuracy | {r['test_accuracy']:.4f} | -- |",
        f"| Specificity | {r['test_specificity']:.4f} | -- |",
        f"| ROC-AUC | {r['test_roc_auc']:.4f} | [{r['bootstrap_roc_auc_ci_low']:.4f}, {r['bootstrap_roc_auc_ci_high']:.4f}] |",
        f"| PR-AUC (average precision) | {r['test_pr_auc']:.4f} | -- |",
        f"| Class prevalence | {r['test_prevalence']:.4f} | -- |",
        f"| Test n | {r['test_n']} | -- |",
        f"| Test positives | {r['test_n_positive']} | -- |",
        "",
        "## Confusion matrix (test, at chosen threshold)",
        "",
        f"| | Predicted Negative | Predicted Positive |",
        f"|---|---|---|",
        f"| Actual Negative | TN={r['test_tn']} | FP={r['test_fp']} |",
        f"| Actual Positive | FN={r['test_fn']} | TP={r['test_tp']} |",
        "",
        "## Baselines (test set)",
        f"- Majority-class (all negative): F1={base['majority_class_all_negative']['f1']:.4f}, "
        f"accuracy={base['majority_class_all_negative']['accuracy']:.4f}",
        f"- All-positive: F1={base['all_positive']['f1']:.4f}, "
        f"accuracy={base['all_positive']['accuracy']:.4f}",
        "",
        "## Metric status",
        "- CV scores (f1, roc_auc, pr_auc) are **selection-optimistic** (used only to pick C / class_weight).",
        "- Threshold chosen on **validation** data (exploratory/selection).",
        "- Test-set metrics are **validation/final** results on data untouched by tuning.",
        "- Bootstrap CIs quantify uncertainty; the dataset is small (500 rows, 80 positives), so intervals are wide.",
    ]
    write_text(REPORTS_DIR / "model_evaluation_report.md", "\n".join(lines))


def write_data_quality_report(df: pd.DataFrame, train: pd.DataFrame, val: pd.DataFrame,
                              test: pd.DataFrame, removed_rows: int, removed_pos: int) -> None:
    month_cols = [f"Month_{i}" for i in range(1, 7)]
    missed_from_months = (df[month_cols] == "Missed").sum(axis=1)
    agree = int((df["Missed_Payments"] == missed_from_months).sum())
    disagree = int(len(df) - agree)

    # Employment status variants before cleaning
    emp_variants = df["Employment_Status"].astype(str).str.strip().value_counts().to_dict()

    lines = [
        "# Data Quality Report",
        "",
        f"**Source:** `Delinquency_prediction_dataset.xlsx` (read-only, not modified).",
        f"**Rows:** {len(df)} | **Columns:** {len(df.columns)}",
        f"**Target:** `{TARGET}` — positive (delinquent) = {int(df[TARGET].sum())} "
        f"({df[TARGET].mean():.1%}), negative = {int((df[TARGET]==0).sum())} ({(df[TARGET]==0).mean():.1%})",
        "",
        "## Missing values",
        "",
        "| Column | Missing | % |",
        "|---|---|---|",
    ]
    missing = df.isna().sum()
    for col in df.columns:
        lines.append(f"| {col} | {int(missing[col])} | {missing[col]/len(df):.1%} |")

    lines += [
        "",
        "## Duplicates",
        f"- Duplicate rows: {int(df.duplicated().sum())}",
        f"- Duplicate Customer_ID: {int(df.duplicated(subset=['Customer_ID']).sum())}",
        "",
        "## Employment status variants (raw, before normalization)",
        "",
    ]
    for k, v in emp_variants.items():
        lines.append(f"- {k}: {v}")
    lines += [
        "",
        "Note: `EMP`, `employed` and `Employed` are normalized to `Employed`; `retired` to `Retired`.",
        "",
        "## Out-of-range / unusual values",
        f"- Credit_Utilization > 1.0: {int((df['Credit_Utilization']>1).sum())} rows (max {df['Credit_Utilization'].max():.4f})",
        f"- Credit_Score < 300: {int((df['Credit_Score']<300).sum())} | > 850: {int((df['Credit_Score']>850).sum())}",
        f"- Age < 18: {int((df['Age']<18).sum())}",
        f"- Income <= 0: {int((df['Income']<=0).sum())}",
        f"- Debt_to_Income_Ratio > 1: {int((df['Debt_to_Income_Ratio']>1).sum())}",
        "",
        "## Payment-history consistency (Missed_Payments vs Missed counts in Month_1..Month_6)",
        f"- Rows where Missed_Payments == sum of 'Missed' across months: {agree}",
        f"- Rows where they DISAGREE: {disagree} ({disagree/len(df):.1%})",
        "",
        "Conclusion: `Missed_Payments` does **not** match the month-level missed counts for most rows, and its "
        "timing relative to the prediction date is unknown. It is therefore **excluded from the default model** "
        "and evaluated only in a separate, clearly labelled experiment. See experiment table.",
        "",
        "## Complete-case impact",
        f"- Rows removed by complete-case filtering on default features: {removed_rows} "
        f"({removed_rows/len(train):.1%} of train)",
        f"- Positive (delinquent) cases removed: {removed_pos}",
        "",
        "Complete-case and imputation are compared fairly on the same held-out test customers.",
    ]
    write_text(REPORTS_DIR / "data_quality_report.md", "\n".join(lines))


def write_fairness_report(model, X_test: pd.DataFrame, y_test: pd.Series) -> None:
    from fairness import fairness_report

    df_fair = fairness_report(model, X_test, y_test, model.threshold)
    write_csv(REPORTS_DIR / "fairness_results.csv", df_fair)

    lines = [
        "# Fairness Report",
        "",
        f"**Protected/candidate attributes audited:** Age (binned), Location, Employment_Status, Credit_Card_Type.",
        f"**Threshold:** {model.threshold:.4f} (chosen on validation data).",
        f"**Test set:** {len(X_test)} customers, {int(y_test.sum())} delinquent.",
        "",
        "**Disparate impact** = group selection rate / reference-group selection rate (reference = largest group). "
        "A value below ~0.8 (the 'four-fifths rule') warrants review; disparity is **not** automatic proof of "
        "unlawful discrimination — base rates and small samples must be considered.",
        "",
    ]

    for feature in ["_age_bin", "Location", "Employment_Status", "Credit_Card_Type"]:
        sub = df_fair[df_fair["group_feature"] == feature]
        if sub.empty:
            continue
        lines.append(f"## {feature}")
        lines.append("")
        lines.append(df_to_md(sub.round(4)))
        lines.append("")
        small = sub[sub["small_sample_flag"]]
        if not small.empty:
            lines.append(f"Small groups flagged (n < 30): {', '.join(small['group'].tolist())}. "
                         "Interpret their metrics with caution.")
        lines.append("")

    lines += [
        "## Guidance",
        "- Do not improve fairness by predicting everyone or no one.",
        "- Report subgroup metrics transparently; investigate causes before acting.",
        "- This is a demonstration model on 500 records; fairness findings are not conclusive.",
    ]
    write_text(REPORTS_DIR / "fairness_report.md", "\n".join(lines))


if __name__ == "__main__":
    main()
