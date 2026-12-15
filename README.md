# GenForage

Customer Delinquency Prediction — an explainable **Logistic Regression** prototype with data quality checks, fairness review, and a Flask web dashboard (in the Geldium sub-project).

> **For learning and demonstration only — not for real credit decisions.**

## 📋 Project Overview

GenForage explores whether customer account information can help identify delinquency risk. The project uses a single predictive algorithm: **Logistic Regression**, with preprocessing, validation, evaluation, and fairness auditing.

## 🗂️ Repository Structure

```
GenForage-main/
├── README.md                      # This file
├── .gitignore
├── data/
│   └── Delinquency_prediction_dataset.xlsx   # 500-row dataset (80 delinquent, 16% prevalence)
├── docs/
│   ├── Geldium_Business_Summary_Report_Improved.pdf
│   ├── Geldium_Business_Summary_Report_Short.pdf
│   ├── Geldium_Model_Plan_Final.pdf
│   └── Implementing_AI_Driven_Collections_Strategy.pptx
├── code_and_models/
│   ├── lr_f1_pipeline.py          # Self-contained F1-optimized Logistic Regression pipeline
│   ├── geldium_upgraded_model.py  # Core library module (data loading, feature engineering, preprocessing, CV, threshold selection, metrics)
│   ├── final_logistic_regression_model.py  # Full experiment script (feature-set bakeoff, threshold selection, fairness audit, coefficient interpretation)
│   ├── compare_complete_case.py   # Controlled complete-case feature-set comparison
│   └── candidate_model_audit/
│       └── delinquency_model_project/   # Geldium sub-project — Flask web dashboard
│           ├── app.py             # Flask web app (predict + fairness pages)
│           ├── config.py          # Configuration settings
│           ├── data.py            # Data loading and preprocessing
│           ├── evaluate.py        # Model evaluation
│           ├── fairness.py        # Fairness analysis
│           ├── model.py           # Model definition (Logistic Regression pipeline + bundle persistence)
│           ├── predict_cli.py     # Command-line prediction
│           ├── train.py           # Model training pipeline
│           ├── run_tests.py       # Test runner
│           ├── requirements.txt   # Python dependencies
│           ├── README.md          # Geldium sub-project README
│           ├── models/
│           │   └── delinquency_model_bundle.joblib   # Trained model artifact
│           ├── reports/
│           │   ├── fairness_results.csv
│           │   ├── fairness_report.md
│           │   ├── model_evaluation_report.md
│           │   ├── data_quality_report.md
│           │   ├── experiment_results.csv
│           │   └── experiment_table.md
│           ├── static/
│           ├── templates/
│           │   ├── index.html
│           │   ├── intro.html
│           │   └── fairness.html
│           └── tests/
└── project_archive/
    ├── audit_run_outputs/
    ├── code_and_models_pycache/
    ├── geldium_outputs/
    ├── modelplan_task/
    ├── FAIRNESS_AUDIT_REPORT.md
    ├── FINAL_QA_AUDIT.md
    ├── MODEL_EVALUATION_REPORT.md
    ├── AUDIT_REPORT.md
    ├── CHANGES_AND_RATIONALE.md
    └── ...                        # additional archived reports and CSVs
```

## 🧪 Test-Set Results (lr_f1_pipeline.py)

| Metric     | Result  |
|------------|---------|
| F1 Score   | 0.2821  |
| Precision  | 16.67%  |
| Recall     | 91.67%  |
| Accuracy   | 25.33%  |
| ROC-AUC    | 0.5040  |
| PR-AUC     | 0.2093  |

Tuned threshold: **0.2400** (selected on validation data, test set untouched)  
All-positive baseline F1: **0.2759** (prevalence = 0.1600)  
Model F1 vs baseline: **+0.0062 (+2.24%)**

The F1 score is below the all-positive baseline. These results show that the model is **not reliable enough for customer decisions**.

## ⚠️ Main Challenge

- The dataset has only **500 records** and **80 delinquent accounts**.
- The total missed-payment count disagrees with monthly payment history in **428 records**.
- Fairness estimates are uncertain because customer groups in the test set are small.

## 🎓 What We Learned

- Data quality and feature timing matter as much as model choice.
- Accuracy alone can hide weak performance on delinquent accounts.
- Fairness metrics need enough examples in each customer group.
- A model score is an estimate, not a confirmed outcome.

## 🚀 How to Run

All Python dependencies (pandas, numpy, scikit-learn, openpyxl, Flask, joblib) are pre-installed in this environment.

### Option 1 — Run the Logistic Regression pipeline (command line)

From the `code_and_models/` directory:

```bash
cd code_and_models
python lr_f1_pipeline.py
```

This loads `data/Delinquency_prediction_dataset.xlsx`, trains a Logistic Regression model with train/validation/test splitting (70/15/15, stratified), tunes the decision threshold on validation data, and evaluates on the held-out test set.

### Option 2 — Run the Flask web dashboard (browser UI)

From the `code_and_models/candidate_model_audit/delinquency_model_project/` directory:

```bash
cd code_and_models/candidate_model_audit/delinquency_model_project
python app.py
```

Then open **http://127.0.0.1:5000/** in your browser.



Bootstrap styling loads from a CDN, so an internet connection is needed. The dashboard loads the saved model bundle (`models/delinquency_model_bundle.joblib`) and lets an analyst enter customer details to see a delinquency risk estimate, with top drivers and a fairness audit page.

### Option 3 — Run the full experiment script

From the `code_and_models/` directory:

```bash
cd code_and_models
python final_logistic_regression_model.py
```

### Option 4 — Run the controlled complete-case comparison

From the `code_and_models/` directory:

```bash
cd code_and_models
python compare_complete_case.py
```

### Retraining

To retrain, place `Delinquency_prediction_dataset.xlsx` in the `data/` folder (already present), then run `train.py` from the Geldium sub-project directory:

```bash
cd code_and_models/candidate_model_audit/delinquency_model_project
python train.py
```

## 🛠️ Tools

Python · pandas · scikit-learn · Flask · Bootstrap · Excel · Jupyter

## 📄 License

This project is for learning and demonstration purposes only.

---
