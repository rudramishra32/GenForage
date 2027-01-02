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

## Security and privacy

- Public dashboard: read-only aggregate reports and four fictional model presets. It does not accept customer data, train or deserialize model artifacts on requests, use accounts, or request camera, microphone, location, payment or USB access.
- Flask applies a restrictive Content Security Policy (no JavaScript, outbound client requests, plug-ins or framing), clickjacking protection, cross-origin resource isolation, MIME-sniffing protection and referrer restrictions to responses, including errors. HTTPS and HSTS are supplied by the hosting platform.
- The original educational workbook remains in this **public repository**, unchanged; the deployment excludes it. It contains customer identifiers and financial/demographic fields; verify that the source is synthetic/de-identified and redistribution is authorized before sharing publicly. Older workbook copies and trained artifacts remain in Git history. Training data and fitted artifacts must never be copied into the public static directory. The local CLI uses joblib only for a locally generated, trusted model; never load downloaded or unverified pickle/joblib files.
- All dynamic routes reject request bodies and oversized query strings; the predictor also rejects unknown or repeated scenario parameters. A bounded, process-local request budget (120 dynamic reads/client/minute) returns HTTP 429 with Retry-After. It is best-effort and is not a distributed firewall; serverless instances maintain separate counters. Vercel-overwritten forwarding information is trusted only in the Vercel runtime.
- No API keys, secret-bearing environment configuration, admin routes, accounts, password storage, databases or cross-origin API access are required by the website. Flask explicitly disables debug mode during app construction. Secret/local files and training-only files are excluded from deployments; never add credentials to the repository.
- GitHub Actions checks known Python dependency vulnerabilities with pip-audit and scans Git history across fetched refs with redacted Gitleaks output on main/review pushes, pull requests and a weekly schedule. The tests verify headers, error responses, fixed presets and denied access to the raw workbook. These checks reduce risk but are not a security certification.
- Report a suspected vulnerability privately to the repository owner; do not publish secrets, exploit details or customer data.

Portfolio project maintained by Rudra Mishra. AI assistance was used for the rebuild; study and explain the workflow independently before interviews.
