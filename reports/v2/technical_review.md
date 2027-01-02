# GenForage v2: technical review

## The original score is real, but almost a baseline

The original F1 experiment was rerun unchanged on the 500-row source workbook (Python 3.12, scikit-learn 1.8.0). It reproduced F1 0.2821, precision 16.67%, recall 91.67%, ROC-AUC 0.5040, and the original confusion matrix (TP 11, FP 55, FN 1, TN 8). Of 66 flagged customers, only 11 were delinquent. Predicting all 75 as delinquent gives F1 0.2759, so the apparent improvement is just 0.0062. Predicting all as non-delinquent gives 84% accuracy but zero positive recall.

The distinct old dashboard training script could not run in this environment because pandas 2.2 rejects the string dtype selector in its data cleaning code. Its historical F1 0.2174 (100-row test) is preserved as reported, not claimed as independently reproduced. Old code and reports are available only in Git history for traceability; they are not active implementations.

## Main problems found

| Finding | Why it matters | v2 change |
|---|---|---|
| 80 positive labels / 420 negatives | Without signal, a low F1 threshold can flag almost everybody. | Always-positive and always-negative baselines, precision and rank metrics. |
| 428/500 missed-payment counts differ from the six month records | No dates establish which records were known before the label. The disagreement may be inconsistent data or different time windows; not a basis for correcting targets. | Exclude these fields from training; preserve them for data-quality review. |
| Weak marginal associations | All six raw financial numerical inputs have absolute Pearson correlation with the target under 0.05. This is descriptive only, not proof that no signal exists. | Test a compact core and engineered financial specification with logistic regression, not arbitrary feature hunting. |
| 39 missing income, 29 missing loan balances, 2 missing credit scores; 64 affected rows | Removing incomplete rows reduces an already small dataset. | Training-fold median imputation and missing indicators. No invented labels. |
| Old low cutoff 0.24 gave 91.7% recall but only 16.7% precision | High recall in isolation hides the false-alarm problem. | Inner CV average precision for model selection, explicit 30% precision / 70% recall targets from prior project. If infeasible, label the max-F1 cutoff as an experimental fallback, not a decision threshold. |
| Different legacy scripts use different features, split sizes and reports | Their numbers are not comparable as a single benchmark. | One canonical v2 workflow, one data path and one evaluation protocol; historical 75-row replay is separated. |
| Demographic and product fields can be proxies | Excluding attributes does not certify fairness, and subgroup estimates are unstable with few positives. | Six financial inputs only; age, location, employment and card type reported descriptively in the first outer repeat. |
| No observation or outcome dates, no fresh validation data | A retrospective association is not evidence of future prediction. | Report repeated nested validation as retrospective only, with future Excel schema; require external/temporal evaluation. |

## Actual v2 results

- Repeated nested CV mean: F1 0.2691, precision 15.69%, recall 94.58%, accuracy 17.80%, ROC-AUC 0.4889, average precision 0.1678, flagged 96.47%.
- F1 across the three complete outer repeats: 0.2727, 0.2648, 0.2698 (range 0.2648–0.2727). These repeats share the same observations and are not independent confidence intervals.
- Mean within-outer-fold ROC-AUC 0.4806, mean within-fold average precision 0.1932. Within-fold ranking metrics avoid scale differences across fitted folds.
- The historical 75-row comparison uses the exact previously published v1 test records. v2 F1 0.2759 vs original 0.2821; precision 16%, recall 100%, ROC-AUC 0.4444. v2 flagged all 75. No improvement is claimed.
- Final demonstration model uses core six financial inputs, L2 regularized Logistic Regression, C=10, no class weights, threshold 0.06405. Threshold constraints failed. It fits all 500 rows only after the evaluation and has no independent test performance. Model scores have not been calibrated and should not be interpreted as reliable probabilities.
- The constant prevalence Brier score is 0.1344; v2 pooled score Brier average 0.1919 (weighted fold scores are uncalibrated). Do not use for decisions.

## What to upgrade next

1. Request a permissioned source with exact observation dates and later delinquency labels, account history that agrees with monthly records, defined outcome window, and genuinely predictive information. Avoid filling blanks with fabricated customers or manipulating actual labels.
2. Keep a larger number of distinct delinquent events plus representative non-delinquent accounts. Reserve a later-period or independently sourced test set before training.
3. Learn the foundation: pandas profiling and missingness, stratified splits, transformations fitted only in training, logistic loss/coefficients/regularization, confusion matrix, precision/recall/F1, average precision and threshold selection.
4. Re-evaluate calibration and subgroup errors on enough real, authorized data. Require a meaningful improvement over baseline and acceptable precision and recall. Do not deploy a weak model merely because a certificate or dashboard exists.

The Excel evaluation workbook includes aggregated findings, every outer fold, per-repeat metrics, subgroup checks and an **empty** future data template. It is not a fabricated new training dataset. Original workbook SHA-256 remains unchanged.
