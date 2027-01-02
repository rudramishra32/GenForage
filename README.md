# GenForage | Explainable Delinquency Prediction

**Logistic Regression only · Research prototype · Tata iQ Forage-inspired independent extension**

A reproducible data-quality, model evaluation and synthetic learning project. The original 500-account Excel workbook is retained without changes; generated data and results are explicitly separate.

**[Live interactive website](https://gen-forage-5tuj.vercel.app/)** · [Model plan](reports/v2/model_plan.md) · [Excel evaluation](reports/v2/GenForage_Evaluation.xlsx)

> Educational only. Neither the original-data nor the synthetic-data model is validated for real credit, lending, or collections decisions.

## Evaluation results

| Scope | F1 | Precision | Recall | ROC-AUC |
|---|---:|---:|---:|---:|
| Original workbook, repeated nested LR | 0.2691 | 0.1569 | 0.9458 | 0.4889 |
| Original workbook, training-only synthetic augmentation | 0.2695 | 0.1577 | 0.9250 | 0.4893 |
| Original workbook, all-positive baseline | 0.2759 | 0.1600 | 1.0000 | 0.5000 |
| **Separate synthetic benchmark (5,000 generated accounts)** | **0.4966** | **0.3805** | **0.7150** | **0.7687** |

Original data remains below baseline. The synthetic score measures an invented learning environment, **not a performance improvement on original customer records**. See [dataset research](reports/data_quality/README.md) and [technical review](reports/v2/technical_review.md).

## One current workflow

- Source data: 500 rows, 80 positives, 428 payment-count disagreements. Normalize category aliases and retain original outcomes.
- Train only Logistic Regression; impute and scale within training folds. Use repeated nested validation and train-only augmentation.
- Produce reports, descriptive subgroup checks and a separate timestamped synthetic benchmark.
- The hosted website uses the actual exported synthetic Logistic Regression coefficients and preprocessing for four fictional examples. It never accepts real customer data.

## Run locally

Requires Python 3.12 or compatible supported version.

```bash
python -m pip install -r requirements-ml.txt
python -m genforage_v2.train
python -m genforage_v2.data_upgrade
python -m unittest discover -s tests_v2 -v
python -m genforage_v2.predict
python -m genforage_v2.app
```

Visit http://127.0.0.1:5000/. The website itself requires only `requirements.txt` and the committed aggregate reports and safe synthetic parameter export; it does not train models on requests. The training commands generate local fitted and Excel artifacts. Earlier implementations are removed from the active source tree and remain only in Git history.

Portfolio project maintained by Rudra Mishra. AI assistance was used for the rebuild; study and explain the workflow independently before interviews.
