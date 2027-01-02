# GenForage | Explainable Delinquency Prediction

**Logistic Regression only · Research prototype · Tata iQ Forage-inspired independent extension**

GenForage investigates whether a supplied Excel workbook contains enough information to predict customer delinquency. The redesigned v2 workflow emphasizes reproducibility, data quality, explainability and honest validation rather than maximizing a score at any cost.

> Educational use only. The current dataset and model do not support real lending, collections, customer targeting or other financial decisions. This project is not an official Tata production service.

## Results

| Evaluation | F1 | Precision | Recall | ROC-AUC |
|---|---:|---:|---:|---:|
| Original v1, reproduced (75 test records) | 0.2821 | 0.1667 | 0.9167 | 0.5040 |
| v2, same historical 75-record split | 0.2759 | 0.1600 | 1.0000 | 0.4444 |
| **v2, three repeated nested CV runs (mean)** | **0.2691** | **0.1569** | **0.9458** | **0.4889** |
| Always predict delinquent (baseline) | 0.2759 | 0.1600 | 1.0000 | 0.5000 |

The v2 ranking assessment is close to chance; its score threshold flags approximately 96.5% of customers. It does not reliably beat the baseline, and the target precision/recall criteria were not met. The historical split was already used in v1. Both evaluations reuse the same workbook and neither is independent external validation. See [metrics](reports/v2/metrics.json) and [evaluation workbook](reports/v2/GenForage_Evaluation.xlsx).

## Workflow

1. Validate the original Excel file: 500 accounts, 80 positive, 64 rows missing core fields and 428 payment-history inconsistencies.
2. Exclude customer identifiers, inconsistent history and demographic/proxy fields from the model. Keep demographic fields only for a descriptive subgroup audit.
3. Fit median imputation, scaling and **Logistic Regression**, comparing only its settings and two transparent financial feature sets within four-fold inner validation.
4. Choose a threshold using inner out-of-fold scores, evaluate on five outer folds, and repeat with three fixed seeds. No outer labels enter tuning.
5. Report precision, recall, F1, ROC-AUC, average precision, confusion matrices, subgroup error rates and limitations. A local dashboard displays results and one fictional example.

## Data-quality and synthetic-data experiment (Forage Tasks 1–2)

[Read the experiment](reports/data_quality/README.md). Run `python -m genforage_v2.data_upgrade` to generate a separately cleaned source workbook (original labels intact), test training-only synthetic augmentation, and create a clearly marked 5,000-account synthetic practice benchmark. Original-data F1 with augmentation is 0.2695 (below baseline); synthetic-only F1 is 0.4966 and **must not be represented as original-data performance**.

## Run

From the repository root:

```bash
python -m pip install -r requirements-v2.txt
python -m genforage_v2.train
python -m unittest discover -s tests_v2 -v
python -m genforage_v2.predict
python -m genforage_v2.app
```

Open http://127.0.0.1:5000/ for the read-only evaluation dashboard. The fitted artifact is generated locally, not committed. Only load model bundles you trained and trust.

- [Model audit and mistakes](reports/v2/technical_review.md)
- [Forage-aligned updated model plan](reports/v2/model_plan.md)
- [Excel evaluation and future data template](reports/v2/GenForage_Evaluation.xlsx)
- [Historical v1 README and experiments](docs/legacy_readme_v1.md)

Portfolio project maintained by Rudra Mishra. v2 was rebuilt with AI assistance and should be independently studied and understood before discussing it in interviews. The original workbook and historical model reports remain unchanged.
