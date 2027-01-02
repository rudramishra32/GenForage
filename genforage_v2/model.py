"""Read-only data validation, deterministic features and the only classifier: LR."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'Delinquency_prediction_dataset.xlsx'
TARGET = 'Delinquent_Account'
ID = 'Customer_ID'
CORE = ['Income', 'Credit_Score', 'Credit_Utilization', 'Loan_Balance',
        'Debt_to_Income_Ratio', 'Account_Tenure']
MONTHS = [f'Month_{i}' for i in range(1, 7)]
AUDIT = ['Age', 'Employment_Status', 'Location', 'Credit_Card_Type']
REQUIRED = [ID, TARGET, *CORE, *AUDIT, 'Missed_Payments', *MONTHS]
FEATURE_SETS = ('core', 'engineered')
# Only deterministic domain-motivated transformations, no fitting from labels.
EXTRA = ['Loan_to_Income', 'Utilization_over_80pct']


def load_data(path=DATA):
    df = pd.read_excel(path)
    missing = sorted(set(REQUIRED) - set(df.columns))
    if missing: raise ValueError(f'Missing workbook columns: {missing}')
    if df[ID].isna().any() or df[ID].duplicated().any():
        raise ValueError('Customer identifiers must be present and unique.')
    if df[TARGET].isna().any() or set(df[TARGET].unique()) != {0, 1}:
        raise ValueError('Target must contain both 0 and 1 and no missing labels.')
    for name in CORE:
        converted = pd.to_numeric(df[name], errors='coerce')
        if (converted.isna() & df[name].notna()).any() or np.isinf(converted).any():
            raise ValueError(f'Non-numeric or infinite value: {name}')
        df[name] = converted
    return df


def features(df, kind='core'):
    if kind not in FEATURE_SETS: raise ValueError('Unknown feature set')
    x = df.loc[:, CORE].astype(float).copy()
    # A missing measurement remains missing, not zero; input semantics are preserved.
    # A utilization >1 is over-limit, not silently clipped.
    if kind == 'engineered':
        x['Loan_to_Income'] = x.Loan_Balance.div(x.Income.where(x.Income > 0)).replace([np.inf, -np.inf], np.nan)
        x['Utilization_over_80pct'] = (x.Credit_Utilization > .8).astype(float).where(x.Credit_Utilization.notna())
    return x


def pipeline(C=1.0, class_weight=None):
    return Pipeline([
        ('impute', SimpleImputer(strategy='median', add_indicator=True)),
        ('scale', StandardScaler()),
        ('classifier', LogisticRegression(C=C, class_weight=class_weight, solver='lbfgs', max_iter=3000, random_state=42)),
    ])


def workbook_digest(path=DATA):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def quality_summary(df):
    missing = [{'field': c, 'missing': int(df[c].isna().sum()), 'percent': round(100*df[c].isna().mean(), 2)} for c in df]
    missed = df[MONTHS].eq('Missed').sum(axis=1)
    conflicts = int((df['Missed_Payments'] != missed).sum())
    stats = {'rows': len(df), 'columns': len(df.columns), 'positive': int(df[TARGET].sum()),
             'negative': int((df[TARGET] == 0).sum()), 'duplicate_rows': int(df.duplicated().sum()),
             'duplicate_ids': int(df[ID].duplicated().sum()), 'history_disagreements': conflicts,
             'over_limit_utilization': int((df.Credit_Utilization > 1).sum()),
             'missing_income': int(df.Income.isna().sum()), 'missing_credit_score': int(df.Credit_Score.isna().sum()),
             'missing_loan_balance': int(df.Loan_Balance.isna().sum()), 'rows_with_core_missing': int(df[CORE].isna().any(axis=1).sum())}
    return stats, missing
