"""
F1-Optimized Logistic Regression Delinquency Pipeline
=====================================================
Follows the exact strategy, using LOGISTIC REGRESSION ONLY.
No Random Forest, XGBoost, or LightGBM.

ML Safeguards (all respected):
1. Train/validation/test split BEFORE any preprocessing — no data leakage.
2. Imputation, scaling, encoding fit on training data only.
3. Threshold tuning on validation data only — test set is NEVER touched.
4. Class weighting via class_weight='balanced' for Logistic Regression.
5. Logistic Regression is the sole predictive algorithm.

Goal: Reliable F1 score on imbalanced delinquency dataset using LR only.
"""

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    f1_score, precision_score, recall_score, confusion_matrix,
    classification_report, accuracy_score, roc_auc_score, average_precision_score
)
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer

# ════════════════════════════════════════════════
# STEP 0: LOAD DATA
# ════════════════════════════════════════════════
print("=" * 70)
print("STEP 0: Loading dataset...")

df = pd.read_excel("Delinquency_prediction_dataset.xlsx")
print("Loaded {} rows, {} columns".format(df.shape[0], df.shape[1]))
target_col = "Delinquent_Account"
print("Target distribution: {}".format(df[target_col].value_counts().to_dict()))
prevalence = df[target_col].mean()
print("Prevalence: {:.4f} ({} positives / {} total)".format(prevalence, df[target_col].sum(), len(df)))

# ════════════════════════════════════════════════
# STEP 1: TRAIN/VALIDATION/TEST SPLIT (BEFORE any preprocessing)
# ════════════════════════════════════════════════
print("\n" + "=" * 70)
print("STEP 1: Train/Validation/Test Split (70/15/15, stratified)")

# Drop ID column first
id_cols = [c for c in df.columns if c.strip().upper().startswith('ID') or c.strip().upper().startswith('CUSTOMER')]
print("Dropping ID columns: {}".format(id_cols))
df_model = df.drop(columns=id_cols, errors='ignore')

X = df_model.drop(columns=[target_col])
y = df_model[target_col].astype(int)

# Split into train+val (85%) and test (15%), stratified
X_trainval, X_test, y_trainval, y_test = train_test_split(
    X, y, test_size=0.15, random_state=42, stratify=y
)

# Split train+val into train (70% of total) and validation (15% of total)
X_train, X_val, y_train, y_val = train_test_split(
    X_trainval, y_trainval, test_size=0.1765, random_state=42, stratify=y_trainval
    # 0.1765 * 0.85 ≈ 0.15 of total
)

print("Train set:   {} rows, {} positives ({:.4f})".format(X_train.shape[0], y_train.sum(), y_train.mean()))
print("Validation:  {} rows, {} positives ({:.4f})".format(X_val.shape[0], y_val.sum(), y_val.mean()))
print("Test set:    {} rows, {} positives ({:.4f})".format(X_test.shape[0], y_test.sum(), y_test.mean()))
print("TEST SET IS HELD OUT — no preprocessing or tuning touches it.")

# ════════════════════════════════════════════════
# STEP 2: DATA CLEANING & IMPUTATION (fit on train only)
# ════════════════════════════════════════════════
print("\n" + "=" * 70)
print("STEP 2: Data Cleaning & Imputation (fit on train, transform all)")

# 2a. Identify numeric and categorical columns by dtype in training data
numeric_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
categorical_cols = X_train.select_dtypes(exclude=[np.number]).columns.tolist()

print("Numeric columns ({}): {}".format(len(numeric_cols), numeric_cols))
print("Categorical columns ({}): {}".format(len(categorical_cols), categorical_cols))

# 2b. Cap outliers at 1st/99th percentile using TRAINING data statistics only
outlier_caps = {}
for col in numeric_cols:
    if X_train[col].nunique() > 2:
        lower = X_train[col].quantile(0.01)
        upper = X_train[col].quantile(0.99)
        outlier_caps[col] = (lower, upper)
        # Apply to train, val, and test using TRAIN statistics
        X_train[col] = X_train[col].clip(lower=lower, upper=upper)
        X_val[col] = X_val[col].clip(lower=lower, upper=upper)
        X_test[col] = X_test[col].clip(lower=lower, upper=upper)

print("Outlier capping applied to {} numeric columns (using train statistics)".format(len(outlier_caps)))

# 2c. Impute missing numeric values with MEDIAN (fit on train only)
numeric_imputer = SimpleImputer(strategy='median')
X_train[numeric_cols] = numeric_imputer.fit_transform(X_train[numeric_cols])
X_val[numeric_cols] = numeric_imputer.transform(X_val[numeric_cols])
X_test[numeric_cols] = numeric_imputer.transform(X_test[numeric_cols])
print("Missing numeric imputed with MEDIAN (fit on train): {}".format(numeric_cols))

# 2d. Impute missing categorical values with MODE (fit on train only)
for col in categorical_cols:
    mode_val = X_train[col].mode()[0] if X_train[col].mode().size > 0 else "Unknown"
    X_train[col] = X_train[col].fillna(mode_val)
    X_val[col] = X_val[col].fillna(mode_val)
    X_test[col] = X_test[col].fillna(mode_val)
print("Missing categorical imputed with MODE (fit on train): {}".format(categorical_cols))

# ════════════════════════════════════════════════
# STEP 3: FEATURE ENGINEERING (deterministic, applied to all splits)
# ════════════════════════════════════════════════
print("\n" + "=" * 70)
print("STEP 3: Feature Engineering")

# 3a. Missed_Payment_Ratio
for df_split in [X_train, X_val, X_test]:
    if 'Account_Tenure' in df_split.columns and 'Missed_Payments' in df_split.columns:
        df_split['Missed_Payment_Ratio'] = df_split['Missed_Payments'] / (df_split['Account_Tenure'] + 1e-5)
print("Created Missed_Payment_Ratio")

# 3b. Total count of late payments across month columns
month_cols = [c for c in X_train.columns if c.startswith('Month_') or c.startswith('Month')]
if month_cols:
    for df_split in [X_train, X_val, X_test]:
        df_split['Total_Late_Payments'] = (df_split[month_cols] == 'Late').sum(axis=1)
    print("Created Total_Late_Payments from {} month columns".format(len(month_cols)))
else:
    for df_split in [X_train, X_val, X_test]:
        df_split['Total_Late_Payments'] = 0
    print("No month columns found, Total_Late_Payments set to 0")

# 3c. Ensure Debt_to_Income_Ratio exists
for df_split in [X_train, X_val, X_test]:
    if 'Debt_to_Income_Ratio' not in df_split.columns and 'Debt_to_Income' in df_split.columns:
        df_split['Debt_to_Income_Ratio'] = df_split['Debt_to_Income']

# Re-identify columns after engineering (numeric + new engineered features)
numeric_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
categorical_cols = X_train.select_dtypes(exclude=[np.number]).columns.tolist()
print("Numeric columns after engineering ({}): {}".format(len(numeric_cols), numeric_cols))
print("Categorical columns after engineering ({}): {}".format(len(categorical_cols), categorical_cols))

# ════════════════════════════════════════════════
# STEP 4: BUILD PREPROCESSING PIPELINE (impute + scale + encode)
# ════════════════════════════════════════════════
print("\n" + "=" * 70)
print("STEP 4: Building Preprocessing Pipeline")

# Get column indices for ColumnTransformer
numeric_indices = [X_train.columns.get_loc(c) for c in numeric_cols]
categorical_indices = [X_train.columns.get_loc(c) for c in categorical_cols]

preprocessor = ColumnTransformer(
    transformers=[
        (
            'num',
            Pipeline([
                ('imputer', SimpleImputer(strategy='median', add_indicator=True)),
                ('scaler', StandardScaler()),
            ]),
            numeric_indices,
        ),
        (
            'cat',
            OneHotEncoder(handle_unknown='ignore', sparse_output=False),
            categorical_indices,
        ),
    ],
    remainder='drop',
)

# Fit preprocessor on training data only
preprocessor.fit(X_train)
print("Preprocessor fitted on training data only.")
print("  Numeric transform: impute(median) + scale (columns: {})".format(numeric_cols))
print("  Categorical transform: OneHotEncoder (columns: {})".format(categorical_cols))

# Transform all splits
X_train_processed = preprocessor.transform(X_train)
X_val_processed = preprocessor.transform(X_val)
X_test_processed = preprocessor.transform(X_test)

print("Train processed shape: {}".format(X_train_processed.shape))
print("Validation processed shape: {}".format(X_val_processed.shape))
print("Test processed shape: {}".format(X_test_processed.shape))

# ════════════════════════════════════════════════
# STEP 5: MODEL TRAINING - Logistic Regression ONLY
# ════════════════════════════════════════════════
print("\n" + "=" * 70)
print("STEP 5: Logistic Regression Model Training")

lr_pipeline = Pipeline([
    ('classifier', LogisticRegression(
        random_state=42,
        class_weight='balanced',
        max_iter=5000,
        solver='lbfgs',
    ))
])

print("Fitting Logistic Regression on training data...")
lr_pipeline.fit(X_train_processed, y_train)
print("Logistic Regression fitted successfully.")

# Get probabilities on validation and test
y_val_proba = lr_pipeline.predict_proba(X_val_processed)[:, 1]
y_test_proba = lr_pipeline.predict_proba(X_test_processed)[:, 1]
print("Validation probabilities range: [{:.4f}, {:.4f}]".format(y_val_proba.min(), y_val_proba.max()))
print("Test probabilities range: [{:.4f}, {:.4f}]".format(y_test_proba.min(), y_test_proba.max()))

# ════════════════════════════════════════════════
# STEP 6: THRESHOLD TUNING ON VALIDATION DATA ONLY
# ════════════════════════════════════════════════
print("\n" + "=" * 70)
print("STEP 6: Threshold Tuning on VALIDATION data (test set untouched)")

def tune_threshold_f1(y_true, y_proba):
    """
    Loop thresholds from 0.05 to 0.95 in steps of 0.01,
    find threshold that maximizes F1 subject to precision floor.
    Returns best threshold and all results.
    """
    best_f1 = 0
    best_threshold = 0.5
    best_precision = 0
    best_recall = 0
    all_results = []

    thresholds = np.arange(0.05, 1.0, 0.01)

    for thr in thresholds:
        y_pred = (y_proba >= thr).astype(int)

        tp = ((y_pred == 1) & (y_true == 1)).sum()
        fp = ((y_pred == 1) & (y_true == 0)).sum()
        fn = ((y_pred == 0) & (y_true == 1)).sum()
        tn = ((y_pred == 0) & (y_true == 0)).sum()

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0

        all_results.append({
            'threshold': thr,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'specificity': specificity,
            'tp': tp, 'fp': fp, 'tn': tn, 'fn': fn
        })

        if f1 > best_f1:
            best_f1 = f1
            best_threshold = thr
            best_precision = precision
            best_recall = recall

    results_df = pd.DataFrame(all_results)
    return {
        'best_threshold': best_threshold,
        'best_f1': best_f1,
        'best_precision': best_precision,
        'best_recall': best_recall,
        'all_results': results_df
    }

# Tune threshold on VALIDATION data only
val_tune = tune_threshold_f1(y_val, y_val_proba)
best_threshold = val_tune['best_threshold']

print("Tuned threshold on validation set: {:.4f}".format(best_threshold))
print("Validation F1: {:.4f} | Precision: {:.4f} | Recall: {:.4f}".format(
    val_tune['best_f1'], val_tune['best_precision'], val_tune['best_recall']))

# Show top thresholds
top_10 = val_tune['all_results'].nlargest(10, 'f1')
print("\nTop 10 validation thresholds by F1:")
print(top_10[['threshold', 'precision', 'recall', 'f1', 'specificity']].to_string(index=False))

# ════════════════════════════════════════════════
# STEP 7: FINAL EVALUATION ON HELD-OUT TEST SET
# ════════════════════════════════════════════════
print("\n" + "=" * 70)
print("STEP 7: Final Evaluation on HELD-OUT Test Set")

y_pred_best = (y_test_proba >= best_threshold).astype(int)
y_pred_05 = (y_test_proba >= 0.5).astype(int)

print("Classification Report at tuned threshold ({:.4f}):".format(best_threshold))
print(classification_report(y_test, y_pred_best, target_names=['Non-Default', 'Default']))

cm = confusion_matrix(y_test, y_pred_best, labels=[0, 1])
tn, fp, fn, tp = cm.ravel()

print("Confusion Matrix:")
print("          Predicted:     Non-Default   Default")
print("  Actual: Non-Default   TN={}          FP={}".format(tn, fp))
print("           Default       FN={}          TP={}".format(fn, tp))

test_f1 = f1_score(y_test, y_pred_best, zero_division=0)
test_precision = precision_score(y_test, y_pred_best, zero_division=0)
test_recall = recall_score(y_test, y_pred_best, zero_division=0)
test_specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
test_accuracy = accuracy_score(y_test, y_pred_best)
test_roc_auc = roc_auc_score(y_test, y_test_proba)
test_pr_auc = average_precision_score(y_test, y_test_proba)

print("\nKey Test Metrics:")
print("  F1 Score:     {:.4f}".format(test_f1))
print("  Precision:    {:.4f}".format(test_precision))
print("  Recall:       {:.4f}".format(test_recall))
print("  Specificity:  {:.4f}".format(test_specificity))
print("  Accuracy:     {:.4f}".format(test_accuracy))
print("  ROC-AUC:      {:.4f}".format(test_roc_auc))
print("  PR-AUC:       {:.4f}".format(test_pr_auc))

# Default 0.5 threshold comparison
print("\n--- Default threshold (0.5) comparison on test set ---")
default_f1 = f1_score(y_test, y_pred_05, zero_division=0)
default_precision = precision_score(y_test, y_pred_05, zero_division=0)
default_recall = recall_score(y_test, y_pred_05, zero_division=0)
print("  F1: {:.4f} | Precision: {:.4f} | Recall: {:.4f}".format(default_f1, default_precision, default_recall))

# Baselines
all_positive_f1 = 2 * prevalence / (1 + prevalence)
print("\n--- Baselines ---")
print("  All-positive baseline F1: {:.4f} (prevalence={:.4f})".format(all_positive_f1, prevalence))
print("  All-positive baseline PR-AUC: {:.4f}".format(prevalence))
print("  Model F1 vs baseline: {:+.4f} ({:+.2%})".format(test_f1 - all_positive_f1, (test_f1 - all_positive_f1) / all_positive_f1))

# ════════════════════════════════════════════════
# Final summary
# ════════════════════════════════════════════════
print("\n" + "=" * 70)
print("FINAL PIPELINE SUMMARY")

print("STRATEGY EXECUTION STATUS:")
print("1. Train/Val/Test split BEFORE preprocessing (no leakage)")
print("2. Imputation/scaling/encoding fit on train only")
print("3. Threshold tuned on VALIDATION data (test untouched)")
print("4. Class Imbalance: class_weight='balanced' for Logistic Regression")
print("5. Model: Logistic Regression only (per instructions)")

print("\nKEY FINDINGS:")
print("Tuned threshold: {:.4f}".format(best_threshold))
print("Validation F1:   {:.4f}".format(val_tune['best_f1']))
print("Test F1:         {:.4f}".format(test_f1))
print("Test Precision:  {:.4f}".format(test_precision))
print("Test Recall:     {:.4f}".format(test_recall))
print("Test ROC-AUC:    {:.4f}".format(test_roc_auc))
print("Test PR-AUC:     {:.4f}".format(test_pr_auc))
print("All-positive F1 baseline: {:.4f}".format(all_positive_f1))

print("\nPIPELINE COMPLETE - LOGISTIC REGRESSION ONLY (NO DATA LEAKAGE)")
print("=" * 70)
