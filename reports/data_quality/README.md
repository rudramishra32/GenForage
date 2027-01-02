# Forage Tasks 1–2: dataset quality and synthetic-data extension

The [official public Tata iQ Forage course](https://www.theforage.com/simulations/tata/data-analytics-t3zr), Task 1, teaches EDA, missing-value treatment, risk profiling and synthetic data generation when available data is insufficient. Task 2 asks for predictive logic, model-choice justification, performance evaluation and responsible use. This is an independent learning extension. Detailed enrolled-only resources were not accessed. Logistic Regression remains the sole predictive model.

## Task 1: Original data audit and cleaning

- The unmodified source contains 500 records, 80 delinquent. No duplicate IDs, 64 rows with missing core features.
- Normalized 245 employment aliases. Original identifiers, labels and financial values remain unchanged.
- Derived missed/late counts from the six provided monthly statuses, flagged 428 disagreements between the original missed total and the derived total. These periods may differ; we do not overwrite the original total or assume either is correct.
- Flagged four over-limit utilization values; these can be valid. Retained missing data rather than writing globally imputed values. Median imputation occurs inside training folds.
- Two generated Excel workbooks are deliberately not committed: the cleaned source has row-level evidence; the synthetic workbook has invented records. Regenerate locally using the command below. Neither replaces the original source.

## Task 2: Does adding synthetic rows genuinely improve source prediction?

Controlled comparison: all three variants use Logistic Regression with C=1 and the same six financial features. Repeated stratified five-fold outer evaluation (three seeds); threshold chosen on four-fold inner out-of-fold scores. A synthetic augmentation variant creates positive training-only replicas using small, training-fold-IQR-scaled perturbations, preserving missing values, clipping to fit-fold observed range and rounding integer features. Labels inherit their positive training anchor, not new observed outcomes. No generated row enters an inner validation fold or outer test fold.

| Method | Mean F1 | Precision | Recall | ROC-AUC |
|---|---:|---:|---:|---:|
| Original, fixed unweighted LR | 0.2670 | 0.1568 | 0.9000 | 0.4832 |
| Original, balanced class weights | 0.2683 | 0.1567 | 0.9333 | 0.4834 |
| Synthetic training-only augmentation | 0.2695 | 0.1577 | 0.9250 | 0.4893 |
| Always predict delinquent | 0.2759 | 0.1600 | 1.0000 | 0.5000 |

The augmentation variant improves this controlled unweighted experiment by only +0.0025 F1 and remains below the all-positive baseline. It is not a validated predictor. This comparison is retrospective on the same workbook, and not directly comparable with v2's tuned settings as an independent benchmark.

## Separate synthetic learning sandbox

A source-independent generator creates 5,000 fictional accounts: 3,000 train, 1,000 validation, 1,000 test. Each has a defined observation date, consistent six-month historical payment counts, an explicitly later 90-day outcome window, and independently injected missing inputs. Different synthetic cohorts have disjoint date ranges and random seeds. Labels are Bernoulli draws from a documented illustrative risk relationship with stochastic noise (lower credit score, utilization, debt-to-income, historical late/missed counts and tenure). These assumptions are invented, not estimated from Forage customers. Logistic Regression learns only from the simulated training cohort; the threshold is set using only simulated validation. The table is explicitly not performance on the original Forage data.

| Synthetic test (1,000 generated accounts) | Value |
|---|---:|
| Delinquent (generated) | 207 |
| F1 | 0.4966 |
| Precision | 0.3805 |
| Recall | 0.7150 |
| ROC-AUC | 0.7687 |
| Average precision | 0.5147 |
| All-positive F1 baseline | 0.3430 |

This result shows the model can learn a plausible *stipulated* relationship instead of proving that source data is improved. It is not legitimate to report 0.4966 as the original GenForage model's F1. Do not mix the generated benchmark with the original test set. The training-augmentation comparison is the appropriate source-data test.

## Reproduce

From the repository root:

```bash
python -m pip install -r requirements-ml.txt
python -m genforage_v2.data_upgrade
python -m unittest discover -s tests_v2 -p test_data_upgrade.py -v
```

The script saves the cleaned dataset and comparison sheets, the separate synthetic practice dataset, the per-fold/seed reports and summary metrics under this directory. Original workbook checksum is verified unchanged. Seven new automated tests verify source preservation, workbook roundtrip, augmentation, generated-cohort separation, reproducibility, synthetic metrics and logistic-only fitting.

Next improvement: acquire permissioned, timestamped observed payment histories and independent future outcomes. No real credit decision, risk scoring or customer targeting is supported.
