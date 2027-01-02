# v2 verification

- Executed the original F1 pipeline unchanged on a copied workbook: F1 0.2821 reproduced.
- Ran the new training entry point twice: produced metrics, 15 outer fold results, 3 repeat results, subgroup audit, Excel workbook and local fitted artifact.
- Executed 11 v2 unittest checks successfully: source labels/data integrity, audit counts, feature exclusion, safe ratios, training-only imputation, sole LR classifier, threshold constraints, baseline, input validation, serialization, outer-label isolation, local Flask GET/read-only response.
- Executed the fictional-example CLI successfully. No real customer inference or external communication.
- Verified the source workbook SHA-256 remained unchanged after training; the duplicate legacy copy was later removed during consolidation.
- The original legacy dashboard train script failed under pandas 2.2.3 due to its string selector; historical outputs remain in Git history, not regenerated.
- Local Flask route was tested via its HTTP test client, not publicly deployed. Model artifacts must be generated locally with the training command.

- Consolidated release: 21 automated checks passed, including all website routes, synthetic scenario input rejection, source-data isolation and exact exported-score parity against scikit-learn. Obsolete model code removed from the active tree.
