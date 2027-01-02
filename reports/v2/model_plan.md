# Updated predictive model plan | GenForage v2

Independent educational extension of the [Tata iQ GenAI Powered Data Analytics job simulation](https://www.theforage.com/simulations/tata/data-analytics-t3zr). The public course describes exploratory data quality, AI-assisted predictive analytics, business communication and responsible AI. The original model-plan PDF from the repository's Git history confirms that the exercise allows GenAI-assisted model logic/pseudocode with the learner's own analysis, a model-choice justification and an evaluation strategy. This is an extension after completion, not a new official submission or a claim of independent authorship.

## 1. Model logic

Goal: assess whether the original workbook provides meaningful information about the binary target. Use only Logistic Regression. For each outer training subset:

1. Select financial input columns, leaving uncertain payment history out.
2. Split the training subset into four stratified folds. Fit imputer and scaler separately inside each training fold.
3. Compare Logistic Regression regularization C and class-weight settings, with two financial feature specifications (raw core or core plus interpretable ratios/flags). Choose the settings by average precision.
4. Choose a threshold from inner out-of-fold predictions; try 30% precision and 70% recall, and explicitly report when impossible.
5. Refit on the outer training subset, predict the outer test rows, and calculate confusion matrix and metrics. Complete five outer folds, repeat three times, compare to baseline.
6. Produce an audit report and local fictional scoring example. Fit the final demo artifact on all available rows only after evaluation.

## 2. Justification

Logistic Regression is simple, interpretable, relatively easy to reproduce, and appropriate as a baseline for binary labels. Standardization, regularization, missing-value handling and an explainable cutoff are reasonable tools. None guarantee useful predictive discrimination. No tree, ensemble, neural network or alternative classifier is used.

## 3. Evaluation and responsible interpretation

Track precision, recall, F1, ROC-AUC, average precision, confusion counts and calibration error. Compare against the constant and all-positive/all-negative baselines. Repeated nested evaluation estimates the modeling procedure on reused data; it is not an untouched external test. The model fails to beat baseline reliably (mean F1 0.2691 vs 0.2759). Audit group selection and error rates without using age, location, employment or card type as predictors. Small groups and missing observation dates prevent a fairness or accuracy certification.

## 4. Business communication and collections strategy

The appropriate recommendation for the simulated Head of Collections is **do not use the model to target customers or automate interventions**. Correct source-data inconsistencies, obtain permissioned time-stamped historical observations and subsequent outcomes, and repeat validation with a separate future-period test set. Use clear explanations and a human review process for any future validated system, with privacy, correction and appeal safeguards. This prototype is a research demonstration and does not make real financial decisions.
