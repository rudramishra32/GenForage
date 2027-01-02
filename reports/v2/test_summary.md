# v2 verification

- Executed the original F1 pipeline unchanged on a copied workbook: F1 0.2821 reproduced.
- Ran the new training entry point twice: produced metrics, 15 outer fold results, 3 repeat results, subgroup audit, Excel workbook and local fitted artifact.
- Executed 11 v2 unittest checks successfully: source labels/data integrity, audit counts, feature exclusion, safe ratios, training-only imputation, sole LR classifier, threshold constraints, baseline, input validation, serialization, outer-label isolation, local Flask GET/read-only response.
- Executed the fictional-example CLI successfully. No real customer inference or external communication.
- Verified both source workbook copies had the same original SHA-256, and the source workbook remained unchanged after training.
- The original legacy dashboard train script failed under pandas 2.2.3 due to its string selector; historical outputs were retained, not regenerated.
- Local Flask route was tested via its HTTP test client, not publicly deployed. Model artifacts must be generated locally with the training command.
