# Data Quality Report

**Source:** `Delinquency_prediction_dataset.xlsx` (read-only, not modified).
**Rows:** 500 | **Columns:** 19
**Target:** `Delinquent_Account` — positive (delinquent) = 80 (16.0%), negative = 420 (84.0%)

## Missing values

| Column | Missing | % |
|---|---|---|
| Customer_ID | 0 | 0.0% |
| Age | 0 | 0.0% |
| Income | 39 | 7.8% |
| Credit_Score | 2 | 0.4% |
| Credit_Utilization | 0 | 0.0% |
| Missed_Payments | 0 | 0.0% |
| Delinquent_Account | 0 | 0.0% |
| Loan_Balance | 29 | 5.8% |
| Debt_to_Income_Ratio | 0 | 0.0% |
| Employment_Status | 0 | 0.0% |
| Account_Tenure | 0 | 0.0% |
| Credit_Card_Type | 0 | 0.0% |
| Location | 0 | 0.0% |
| Month_1 | 0 | 0.0% |
| Month_2 | 0 | 0.0% |
| Month_3 | 0 | 0.0% |
| Month_4 | 0 | 0.0% |
| Month_5 | 0 | 0.0% |
| Month_6 | 0 | 0.0% |

## Duplicates
- Duplicate rows: 0
- Duplicate Customer_ID: 0

## Employment status variants (raw, before normalization)

- Employed: 240
- Unemployed: 93
- Retired: 87
- Self-employed: 80

Note: `EMP`, `employed` and `Employed` are normalized to `Employed`; `retired` to `Retired`.

## Out-of-range / unusual values
- Credit_Utilization > 1.0: 4 rows (max 1.0258)
- Credit_Score < 300: 0 | > 850: 0
- Age < 18: 0
- Income <= 0: 0
- Debt_to_Income_Ratio > 1: 0

## Payment-history consistency (Missed_Payments vs Missed counts in Month_1..Month_6)
- Rows where Missed_Payments == sum of 'Missed' across months: 72
- Rows where they DISAGREE: 428 (85.6%)

Conclusion: `Missed_Payments` does **not** match the month-level missed counts for most rows, and its timing relative to the prediction date is unknown. It is therefore **excluded from the default model** and evaluated only in a separate, clearly labelled experiment. See experiment table.

## Complete-case impact
- Rows removed by complete-case filtering on default features: 41 (13.7% of train)
- Positive (delinquent) cases removed: 8

Complete-case and imputation are compared fairly on the same held-out test customers.