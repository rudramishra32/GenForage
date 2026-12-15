"""Evaluation metrics, baselines, threshold selection and experiment runner.

All metrics are computed on held-out data only. CV runs on development data.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate

from config import CV_FOLDS, GRID_CLASS_WEIGHT, GRID_C, N_BOOTSTRAP, PRECISION_FLOOR, RECALL_FLOOR, RANDOM_STATE
from model import DelinquencyModel


@dataclass
class ClassificationMetrics:
    threshold: float
    precision: float
    recall: float
    f1: float
    accuracy: float
    specificity: float
    roc_auc: float
    pr_auc: float
    prevalence: float
    tn: int
    fp: int
    fn: int
    tp: int
    n: int
    n_positive: int


def _confusion_counts(y_true, y_pred) -> tuple[int, int, int, int]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return int(tn), int(fp), int(fn), int(tp)


def compute_metrics(y_true, y_pred, y_proba, threshold: float) -> ClassificationMetrics:
    tn, fp, fn, tp = _confusion_counts(y_true, y_pred)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    accuracy = (tp + tn) / (tn + fp + fn + tp) if (tn + fp + fn + tp) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    prevalence = float(np.mean(y_true))

    try:
        roc_auc = float(roc_auc_score(y_true, y_proba))
    except ValueError:
        roc_auc = float("nan")
    try:
        pr_auc = float(average_precision_score(y_true, y_proba))
    except ValueError:
        pr_auc = float("nan")

    return ClassificationMetrics(
        threshold=threshold,
        precision=precision,
        recall=recall,
        f1=f1,
        accuracy=accuracy,
        specificity=specificity,
        roc_auc=roc_auc,
        pr_auc=pr_auc,
        prevalence=prevalence,
        tn=tn,
        fp=fp,
        fn=fn,
        tp=tp,
        n=int(len(y_true)),
        n_positive=int(np.sum(y_true)),
    )


def baselines(y_true) -> dict:
    """Majority-class (all-negative) and all-positive baseline F1/accuracy."""
    y_true = np.asarray(y_true)
    n = len(y_true)
    n_pos = int(np.sum(y_true))
    prevalence = n_pos / n

    # Majority-class: predict all 0.
    y_pred_majority = np.zeros_like(y_true)
    m = compute_metrics(y_true, y_pred_majority, y_pred_majority.astype(float), threshold=0.5)

    # All-positive: predict all 1.
    y_pred_allpos = np.ones_like(y_true)
    a = compute_metrics(y_true, y_pred_allpos, y_pred_allpos.astype(float), threshold=0.5)

    return {
        "majority_class_all_negative": {
            "precision": m.precision,
            "recall": m.recall,
            "f1": m.f1,
            "accuracy": m.accuracy,
            "prevalence": prevalence,
        },
        "all_positive": {
            "precision": a.precision,
            "recall": a.recall,
            "f1": a.f1,
            "accuracy": a.accuracy,
            "prevalence": prevalence,
        },
    }


def select_threshold(model: DelinquencyModel, X_val: pd.DataFrame, y_val: pd.Series) -> tuple[float, dict]:
    """Choose a threshold from validation data using a stated business constraint.

    Constraint: recall >= RECALL_FLOOR AND precision >= PRECISION_FLOOR.
    Among thresholds meeting both, pick the one with the highest F1.
    If none meet both, relax to highest-F1 threshold and flag constraint unmet.

    Returns (chosen_threshold, info_dict).
    """
    proba = model.predict_proba(X_val)
    y_val = np.asarray(y_val)

    # Candidate thresholds from the validation probabilities (unique values).
    candidates = np.unique(np.concatenate([[0.0], proba, [1.0]]))
    results = []
    for thr in candidates:
        y_pred = (proba >= thr).astype(int)
        m = compute_metrics(y_val, y_pred, proba, float(thr))
        results.append(
            {
                "threshold": float(thr),
                "precision": m.precision,
                "recall": m.recall,
                "f1": m.f1,
                "accuracy": m.accuracy,
                "specificity": m.specificity,
            }
        )
    results_df = pd.DataFrame(results)

    feasible = results_df[
        (results_df["recall"] >= RECALL_FLOOR) & (results_df["precision"] >= PRECISION_FLOOR)
    ]
    constraint_met = not feasible.empty

    if constraint_met:
        best = feasible.loc[feasible["f1"].idxmax()]
        note = "Constraint met (recall >= %.2f, precision >= %.2f)." % (
            RECALL_FLOOR,
            PRECISION_FLOOR,
        )
    else:
        best = results_df.loc[results_df["f1"].idxmax()]
        note = (
            f"Constraint NOT met on validation data: no threshold achieves "
            f"recall >= {RECALL_FLOOR} and precision >= {PRECISION_FLOOR}. "
            f"Falling back to max-F1 threshold ({best['threshold']:.3f}); "
            f"model may not satisfy the business constraint."
        )

    chosen = float(best["threshold"])
    info = {
        "chosen_threshold": chosen,
        "constraint_met": bool(constraint_met),
        "note": note,
        "validation_metrics_at_chosen": {
            "precision": float(best["precision"]),
            "recall": float(best["recall"]),
            "f1": float(best["f1"]),
            "accuracy": float(best["accuracy"]),
        },
        "n_candidates": int(len(results_df)),
    }
    return chosen, info


def cross_validate_model(model: DelinquencyModel, X: pd.DataFrame, y: pd.Series) -> dict:
    """Stratified cross-validation on development data. Returns mean/std metrics."""
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    scoring = {
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "accuracy": "accuracy",
        "roc_auc": "roc_auc",
        "average_precision": "average_precision",
    }

    cv_results = cross_validate(
        model.pipeline,
        X[model.feature_names],
        y,
        cv=cv,
        scoring=scoring,
        return_train_score=False,
        n_jobs=1,
        error_score="raise",
    )

    summary = {}
    for key, scores in cv_results.items():
        if key.startswith("test_"):
            name = key[len("test_") :]
            summary[name] = {
                "mean": float(np.mean(scores)),
                "std": float(np.std(scores)),
                "min": float(np.min(scores)),
                "max": float(np.max(scores)),
            }
    return summary


def bootstrap_ci(
    model: DelinquencyModel,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    threshold: float,
    metric: str = "f1",
    n_bootstrap: int = N_BOOTSTRAP,
    random_state: int = RANDOM_STATE,
) -> dict:
    """Bootstrap confidence interval for a test-set metric."""
    rng = np.random.RandomState(random_state)
    y_test = np.asarray(y_test)
    proba = model.predict_proba(X_test)
    n = len(y_test)
    estimates = []

    for _ in range(n_bootstrap):
        idx = rng.randint(0, n, n)
        y_b = y_test[idx]
        p_b = proba[idx]
        if len(np.unique(y_b)) < 2:
            continue
        y_pred_b = (p_b >= threshold).astype(int)
        m = compute_metrics(y_b, y_pred_b, p_b, threshold)
        val = getattr(m, metric)
        if np.isfinite(val):
            estimates.append(val)

    if not estimates:
        return {"mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n": 0}
    arr = np.array(estimates)
    ci_low = float(np.percentile(arr, 2.5))
    ci_high = float(np.percentile(arr, 97.5))
    return {
        "mean": float(np.mean(arr)),
        "ci_low": ci_low,
        "ci_high": ci_high,
        "n": int(len(arr)),
    }


def tune_and_evaluate(
    X_train, y_train, X_val, y_val, X_test, y_test, feature_set_name: str
) -> dict:
    """Run a full experiment: grid search via CV on train, threshold on val, final on test.

    Returns a results dict suitable for the experiment table / report.
    """
    results = {
        "feature_set": feature_set_name,
        "n_train": int(len(X_train)),
        "n_val": int(len(X_val)),
        "n_test": int(len(X_test)),
        "n_positive_train": int(np.sum(y_train)),
        "n_positive_test": int(np.sum(y_test)),
    }

    best = {"mean_f1": -1.0, "model": None, "params": None}
    cv_records = []

    for C in GRID_C:
        for cw in GRID_CLASS_WEIGHT:
            model = DelinquencyModel(C=C, class_weight=cw)
            model.fit(X_train, y_train)
            cv_summary = cross_validate_model(model, X_train, y_train)
            mean_f1 = cv_summary.get("f1", {}).get("mean", float("nan"))
            cv_records.append(
                {
                    "C": C,
                    "class_weight": cw,
                    "cv_f1_mean": mean_f1,
                    "cv_f1_std": cv_summary.get("f1", {}).get("std"),
                    "cv_roc_auc_mean": cv_summary.get("roc_auc", {}).get("mean"),
                    "cv_pr_auc_mean": cv_summary.get("average_precision", {}).get("mean"),
                }
            )
            if mean_f1 > best["mean_f1"]:
                best = {"mean_f1": mean_f1, "model": model, "params": {"C": C, "class_weight": cw}}

    model = best["model"]
    # Threshold chosen on validation data only.
    chosen_threshold, thr_info = select_threshold(model, X_val, y_val)
    model.threshold = chosen_threshold

    # Final test-set evaluation (untouched until now).
    proba_test = model.predict_proba(X_test)
    y_pred_test = model.predict(X_test)
    test_metrics = compute_metrics(y_test, y_pred_test, proba_test, chosen_threshold)

    # Bootstrap uncertainty on key test metrics.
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
            "cv_grid": cv_records,
        }
    )
    results["model"] = model
    return results
