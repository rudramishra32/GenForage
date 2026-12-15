# Fairness Report

**Protected/candidate attributes audited:** Age (binned), Location, Employment_Status, Credit_Card_Type.
**Threshold:** 0.3425 (chosen on validation data).
**Test set:** 100 customers, 16 delinquent.

**Disparate impact** = group selection rate / reference-group selection rate (reference = largest group). A value below ~0.8 (the 'four-fifths rule') warrants review; disparity is **not** automatic proof of unlawful discrimination — base rates and small samples must be considered.

## _age_bin

| group_feature | group | n | n_positive_actual | actual_delinquency_rate | selection_rate | fpr | fnr | tpr | disparate_impact_vs_ref | fpr_ci_low | fpr_ci_high | small_sample_flag |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| _age_bin | 31-45 | 29 | 4 | 0.1379 | 0.7931 | 0.84 | 0.5 | 0.5 | 1.0 | 0.6535 | 0.936 | True |
| _age_bin | 61-74 | 29 | 6 | 0.2069 | 0.7241 | 0.7391 | 0.3333 | 0.6667 | 0.913 | 0.5353 | 0.8745 | True |
| _age_bin | 18-30 | 24 | 5 | 0.2083 | 0.7917 | 0.8421 | 0.4 | 0.6 | 0.9982 | 0.6243 | 0.9448 | True |
| _age_bin | 46-60 | 18 | 1 | 0.0556 | 0.7222 | 0.7059 | 0.0 | 1.0 | 0.9106 | 0.4687 | 0.8672 | True |

Small groups flagged (n < 30): 31-45, 61-74, 18-30, 46-60. Interpret their metrics with caution.

## Location

| group_feature | group | n | n_positive_actual | actual_delinquency_rate | selection_rate | fpr | fnr | tpr | disparate_impact_vs_ref | fpr_ci_low | fpr_ci_high | small_sample_flag |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Location | Los Angeles | 26 | 6 | 0.2308 | 0.9231 | 0.95 | 0.1667 | 0.8333 | 1.0 | 0.7639 | 0.9911 | True |
| Location | Phoenix | 23 | 4 | 0.1739 | 0.7391 | 0.7895 | 0.5 | 0.5 | 0.8007 | 0.5667 | 0.9149 | True |
| Location | Chicago | 20 | 2 | 0.1 | 0.7 | 0.7222 | 0.5 | 0.5 | 0.7583 | 0.4913 | 0.875 | True |
| Location | New York | 17 | 2 | 0.1176 | 0.6471 | 0.6667 | 0.5 | 0.5 | 0.701 | 0.4171 | 0.8482 | True |
| Location | Houston | 14 | 2 | 0.1429 | 0.7143 | 0.75 | 0.5 | 0.5 | 0.7738 | 0.4677 | 0.9111 | True |

Small groups flagged (n < 30): Los Angeles, Phoenix, Chicago, New York, Houston. Interpret their metrics with caution.

## Employment_Status

| group_feature | group | n | n_positive_actual | actual_delinquency_rate | selection_rate | fpr | fnr | tpr | disparate_impact_vs_ref | fpr_ci_low | fpr_ci_high | small_sample_flag |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Employment_Status | Employed | 42 | 6 | 0.1429 | 0.881 | 0.8889 | 0.1667 | 0.8333 | 1.0 | 0.7468 | 0.9559 | False |
| Employment_Status | Unemployed | 24 | 6 | 0.25 | 0.7917 | 0.8333 | 0.3333 | 0.6667 | 0.8986 | 0.6078 | 0.9416 | True |
| Employment_Status | Retired | 18 | 0 | 0.0 | 0.6111 | 0.6111 | 0.0 | 0.0 | 0.6937 | 0.3862 | 0.797 | True |
| Employment_Status | Self-employed | 16 | 4 | 0.25 | 0.5625 | 0.6667 | 0.75 | 0.25 | 0.6385 | 0.3906 | 0.8619 | True |

Small groups flagged (n < 30): Unemployed, Retired, Self-employed. Interpret their metrics with caution.

## Credit_Card_Type

| group_feature | group | n | n_positive_actual | actual_delinquency_rate | selection_rate | fpr | fnr | tpr | disparate_impact_vs_ref | fpr_ci_low | fpr_ci_high | small_sample_flag |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Credit_Card_Type | Gold | 27 | 2 | 0.0741 | 0.8889 | 0.92 | 0.5 | 0.5 | 1.0 | 0.7503 | 0.9778 | True |
| Credit_Card_Type | Business | 25 | 4 | 0.16 | 1.0 | 1.0 | 0.0 | 1.0 | 1.125 | 0.8454 | 1.0 | True |
| Credit_Card_Type | Student | 21 | 5 | 0.2381 | 0.9048 | 0.875 | 0.0 | 1.0 | 1.0179 | 0.6398 | 0.965 | True |
| Credit_Card_Type | Standard | 17 | 5 | 0.2941 | 0.0 | 0.0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.2425 | True |
| Credit_Card_Type | Platinum | 10 | 0 | 0.0 | 0.8 | 0.8 | 0.0 | 0.0 | 0.9 | 0.4902 | 0.9433 | True |

Small groups flagged (n < 30): Gold, Business, Student, Standard, Platinum. Interpret their metrics with caution.

## Guidance
- Do not improve fairness by predicting everyone or no one.
- Report subgroup metrics transparently; investigate causes before acting.
- This is a demonstration model on 500 records; fairness findings are not conclusive.