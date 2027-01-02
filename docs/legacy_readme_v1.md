# Historical GenForage v1 documentation

> Archived for reproducibility. Use the repository-root README for v2.

**Flagship AI/ML portfolio project · Explainable binary classification · Research prototype**

GenForage investigates whether customer-account information can identify delinquency risk. It demonstrates an end-to-end machine learning workflow using Logistic Regression, from data quality and feature preparation to evaluation, fairness auditing and a Flask interface.

> **Educational prototype only.** The available data and model performance do not support real lending, collections or other customer decisions.

## Project work demonstrated

| Area | Repository evidence |
|---|---|
| Data analysis | [Data quality report](../code_and_models/candidate_model_audit/delinquency_model_project/reports/data_quality_report.md): missing values, duplicates, unusual values and payment-history inconsistencies |
| Model development | [F1 pipeline](../code_and_models/lr_f1_pipeline.py): feature engineering, train-only preprocessing, class-balanced Logistic Regression and validation threshold selection |
| Model comparison | [Training experiments](../code_and_models/candidate_model_audit/delinquency_model_project/train.py): default features, payment-history variants and complete-case comparison |
| Responsible evaluation | [Evaluation report](../code_and_models/candidate_model_audit/delinquency_model_project/reports/model_evaluation_report.md) and [fairness report](../code_and_models/candidate_model_audit/delinquency_model_project/reports/fairness_report.md) |
| Application | [Flask dashboard](../code_and_models/candidate_model_audit/delinquency_model_project/app.py): risk estimate, key drivers and fairness page |
| Testing | [Test suite](../code_and_models/candidate_model_audit/delinquency_model_project/tests/test_main.py) and [standalone runner](../code_and_models/candidate_model_audit/delinquency_model_project/run_tests.py) |

Portfolio project maintained by **Rudra Mishra**. The table describes the implemented project scope, not a claim that every component was authored independently.

## Dataset & pipeline

- 500 account records; 80 delinquent (16%) and 420 non-delinquent.
- Binary target: `Delinquent_Account`. Customer identifiers are not predictive inputs.
- Split by target class before fitting preprocessing.
- In the F1 experiment, fit outlier caps, median/mode imputation, scaling and categorical encoding on training data; apply the same transformations to validation and test data.
- Engineer payment-history features, train class-balanced Logistic Regression, choose the F1-maximizing decision threshold on validation data and score on held-out test data.
- The separate dashboard experiment excludes payment-history inputs from its default model because their consistency and timing are uncertain. Its training script compares alternative feature sets and selects hyperparameters using cross-validation.

## Results: two distinct experiments

These are **reported results**, not a new benchmark run. Both experiments use the same source dataset but different splits, preprocessing and feature configurations; their test sets and scores must not be combined or treated as independent external validation.

| Metric | Experiment A: F1 pipeline | Experiment B: Geldium dashboard default model |
|---|---:|---:|
| Train / validation / test | Approx. 70 / 15 / 15% | 60 / 20 / 20% |
| Held-out test records | 75 (12 positive) | 100 (16 positive) |
| Validation-selected threshold | 0.2400 | 0.3425 |
| F1 | **0.2821** | **0.2174** |
| Precision | 16.67% | 13.16% |
| Recall | 91.67% | 62.50% |
| Accuracy | 25.33% | 28.00% |
| ROC-AUC | 0.5040 | 0.4338 |
| Average precision (PR-AUC, as reported) | 0.2093 | 0.1556 |
| All-positive F1 baseline | 0.2759 | 0.2759 |

**Interpretation:** Experiment A exceeds the all-positive baseline by **0.0062 F1** (about 2.2% relative), a marginal gain, not evidence of a useful model. Experiment B is below the baseline by 0.0585 F1. Its validation threshold could not satisfy both the 70% recall and 30% precision targets, so it falls back to maximum F1. Its reported 95% bootstrap F1 interval is 0.1038–0.3333. ROC-AUC is near chance in A and below chance in B.

## Limitations & next steps

- Small, imbalanced dataset; weak discrimination and high false-positive rates.
- Missed-payment totals disagree with monthly history in 428/500 rows. Experiment A includes payment-history features; their prediction-time availability is not established.
- Some financial fields are missing; complete-case filtering removes 41 training rows in Experiment B.
- The fairness report audits age, location, employment status and credit-card type. Most groups have fewer than 30 test records; estimates are uncertain, not proof of fairness or discrimination.
- Next: obtain more representative, time-stamped data; validate feature availability; compare models on a common fixed split; evaluate calibration and external generalization before considering any real-world use.

## Run locally

From the repository root, install the Python dependencies:

```bash
python -m pip install -r code_and_models/candidate_model_audit/delinquency_model_project/requirements.txt
```

### Experiment A — F1 pipeline

The script reads its spreadsheet from the current working directory. Copy the supplied workbook there before running:

```bash
python -c "import shutil; shutil.copyfile('data/Delinquency_prediction_dataset.xlsx', 'code_and_models/Delinquency_prediction_dataset.xlsx')"
cd code_and_models
python lr_f1_pipeline.py
```

### Experiment B — dashboard and tests

From the repository root:

```bash
cd code_and_models/candidate_model_audit/delinquency_model_project
python app.py
```

Open <http://127.0.0.1:5000/>. The app loads the existing model bundle. The workbook for training is already present in the parent directory. Bootstrap assets use a CDN.

To retrain and run checks from the dashboard directory:

```bash
python train.py
python -m pytest tests -q
```

Alternatively, run `python run_tests.py`. Coverage includes schema/stratified splits, metrics and baselines, prediction input validation, missing/unseen categories, model save/reload, reproducibility, threshold selection and subgroup auditing. Tests are included; this documentation review did not execute them.

## Tech stack

Python · pandas · NumPy · scikit-learn · Flask · joblib · Excel · pytest

[Detailed dashboard documentation](../code_and_models/candidate_model_audit/delinquency_model_project/README.md)
