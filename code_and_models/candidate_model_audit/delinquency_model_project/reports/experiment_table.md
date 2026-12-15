# Experiment Table

All models use **Logistic Regression** only. CV = 5-fold stratified on development data; threshold chosen on validation data; final metrics on the held-out test set. Bootstrap 95% CIs (2000 resamples) for test F1.

| feature_set | n_train | n_test | n_positive_test | best_C | best_class_weight | cv_f1_mean | chosen_threshold | constraint_met | test_precision | test_recall | test_f1 | test_accuracy | test_specificity | test_roc_auc | test_pr_auc | bootstrap_f1_ci_low | bootstrap_f1_ci_high | complete_case_removed_rows | complete_case_removed_positives |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| default_core_features | 300 | 100 | 16 | 1.0 | balanced | 0.214 | 0.3425 | False | 0.1316 | 0.625 | 0.2174 | 0.28 | 0.2143 | 0.4338 | 0.1556 | 0.1038 | 0.3333 | nan | nan |
| default_plus_missed_payments | 300 | 100 | 16 | 10.0 | balanced | 0.2446 | 0.3737 | False | 0.1316 | 0.625 | 0.2174 | 0.28 | 0.2143 | 0.4234 | 0.1621 | 0.1038 | 0.3333 | nan | nan |
| default_plus_month_payment_fields | 300 | 100 | 16 | 1.0 | balanced | 0.2301 | 0.2368 | False | 0.1333 | 0.625 | 0.2198 | 0.29 | 0.2262 | 0.4807 | 0.2173 | 0.1066 | 0.3366 | nan | nan |
| default_complete_case | 259 | 100 | 16 | 10.0 | balanced | 0.2215 | 0.4099 | False | 0.1724 | 0.625 | 0.2703 | 0.46 | 0.4286 | 0.474 | 0.1559 | 0.1333 | 0.4048 | 41.0 | 8.0 |

## Baselines (held-out test set)
- Majority-class (predict all negative): F1=0.0000, accuracy=0.8400
- All-positive (predict all positive): F1=0.2759, accuracy=0.1600

## Notes
- Payment-history fields (Missed_Payments, Month_1..Month_6) are excluded from the default model: their timing is unknown and Missed_Payments disagrees with the month-level fields in 428/500 rows.
- Complete-case evaluation uses the same held-out test customers for a fair comparison.