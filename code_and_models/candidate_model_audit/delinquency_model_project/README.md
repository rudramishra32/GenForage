<div align="center">

# GELDIUM

### Customer Delinquency Prediction

An explainable **Logistic Regression** prototype with data checks, fairness review, and a simple web dashboard.

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Model-Logistic%20Regression-0D8588)
![Flask](https://img.shields.io/badge/UI-Flask-102B46)
![Bootstrap](https://img.shields.io/badge/Style-Bootstrap%205-7952B3?logo=bootstrap&logoColor=white)

**For learning and demonstration only - not for real credit decisions.**

</div>

---

## Project overview

Geldium explores whether customer account information can help identify delinquency. The project uses one predictive algorithm: Logistic Regression.

## What we completed

| Part | Work completed |
|---|---|
| **1. Data review** | Checked 500 records, missing values, unusual values, duplicates, and payment-history consistency. |
| **2. Model development** | Built a repeatable Logistic Regression pipeline with preprocessing and a validation-selected threshold. |
| **3. Evaluation and fairness** | Measured test performance and reviewed errors across customer groups. |
| **4. Web interface** | Built a Flask form with Bootstrap styling and dropdowns based on the saved model's categories. |

## Test-set results

| Metric | Result |
|---|---:|
| F1 score | 0.217 |
| Precision | 13.2% |
| Recall | 62.5% |
| Accuracy | 28% |
| ROC-AUC | 0.434 |

The F1 score is below the all-positive baseline of **0.276**. These results show that the model is not reliable enough for customer decisions.

## Main challenge

The dataset has only **500 records** and **80 delinquent accounts**. The total missed-payment count disagrees with monthly payment history in **428 records**. Fairness estimates are also uncertain because customer groups in the test set are small.

## What we learned

- Data quality and feature timing matter as much as model choice.
- Accuracy alone can hide weak performance on delinquent accounts.
- Fairness metrics need enough examples in each customer group.
- A model score is an estimate, not a confirmed outcome.

## Run the web dashboard

Install the requirements:

```bash
pip install -r requirements.txt
```

Start the app:

```bash
python app.py
```

Open **http://127.0.0.1:5000** in your browser. Bootstrap styling loads from a CDN, so an internet connection is needed. Choose a supported city manually; GPS auto-fill is not included.

To retrain, place `Delinquency_prediction_dataset.xlsx` one folder above this project, then run:

```bash
python train.py
```

## Tools

Python · pandas · scikit-learn · Flask · Bootstrap · Excel

---

<div align="center"><sub>GELDIUM | Student project prototype</sub></div>
