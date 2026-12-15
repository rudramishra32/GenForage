# Model Evaluation Report

**Algorithm:** Logistic Regression (only classifier used).
**Best regularization:** C=1.0, class_weight=balanced
**Chosen threshold:** 0.3425 (chosen on validation data only)
**Threshold constraint met:** False

### Threshold selection note
Constraint NOT met on validation data: no threshold achieves recall >= 0.7 and precision >= 0.3. Falling back to max-F1 threshold (0.342); model may not satisfy the business constraint.

## Held-out test-set results (final, untouched during tuning)

| Metric | Value | Bootstrap 95% CI |
|---|---|---|
| Precision | 0.1316 | -- |
| Recall (Sensitivity) | 0.6250 | -- |
| F1 | 0.2174 | [0.1038, 0.3333] |
| Accuracy | 0.2800 | -- |
| Specificity | 0.2143 | -- |
| ROC-AUC | 0.4338 | [0.2560, 0.6081] |
| PR-AUC (average precision) | 0.1556 | -- |
| Class prevalence | 0.1600 | -- |
| Test n | 100 | -- |
| Test positives | 16 | -- |

## Confusion matrix (test, at chosen threshold)

| | Predicted Negative | Predicted Positive |
|---|---|---|
| Actual Negative | TN=18 | FP=66 |
| Actual Positive | FN=6 | TP=10 |

## Baselines (test set)
- Majority-class (all negative): F1=0.0000, accuracy=0.8400
- All-positive: F1=0.2759, accuracy=0.1600

## Metric status
- CV scores (f1, roc_auc, pr_auc) are **selection-optimistic** (used only to pick C / class_weight).
- Threshold chosen on **validation** data (exploratory/selection).
- Test-set metrics are **validation/final** results on data untouched by tuning.
- Bootstrap CIs quantify uncertainty; the dataset is small (500 rows, 80 positives), so intervals are wide.