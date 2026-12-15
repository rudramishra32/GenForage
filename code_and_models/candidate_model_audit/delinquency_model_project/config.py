"""Configuration for the GELDIUM delinquency prediction project.

All paths are relative to this project folder so the project is portable.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT.parent / "Delinquency_prediction_dataset.xlsx"

REPORTS_DIR = PROJECT_ROOT / "reports"
MODELS_DIR = PROJECT_ROOT / "models"
TESTS_DIR = PROJECT_ROOT / "tests"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

BUNDLE_PATH = MODELS_DIR / "delinquency_model_bundle.joblib"

# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------
TARGET = "Delinquent_Account"
ID_COL = "Customer_ID"

# Core credit / bureau features recommended for the default model.
# Payment-history fields (Missed_Payments, Month_1..Month_6) are deliberately
# EXCLUDED from the default model: their timing relative to the prediction
# date is unknown and Missed_Payments disagrees with the month-level fields
# in 428 of 500 rows (see data-quality report).
NUMERIC_FEATURES = [
    "Age",
    "Income",
    "Credit_Score",
    "Credit_Utilization",
    "Loan_Balance",
    "Debt_to_Income_Ratio",
    "Account_Tenure",
]

CATEGORICAL_FEATURES = ["Employment_Status", "Credit_Card_Type", "Location"]

DEFAULT_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Payment-history experiment features (separate, clearly labelled experiment).
PAYMENT_HISTORY_NUMERIC = ["Missed_Payments"]
PAYMENT_HISTORY_CATEGORICAL = [f"Month_{i}" for i in range(1, 7)]

ALL_FEATURES = DEFAULT_FEATURES + PAYMENT_HISTORY_NUMERIC + PAYMENT_HISTORY_CATEGORICAL

# ---------------------------------------------------------------------------
# Employment status normalization (data quality: EMP / employed / Employed)
# ---------------------------------------------------------------------------
EMPLOYMENT_STATUS_MAP = {
    "EMP": "Employed",
    "employed": "Employed",
    "Employed": "Employed",
    "Self-employed": "Self-employed",
    "Unemployed": "Unemployed",
    "retired": "Retired",
}

# ---------------------------------------------------------------------------
# Modelling hyperparameters
# ---------------------------------------------------------------------------
RANDOM_STATE = 42

# Stratified split: train / validation / test
TRAIN_SIZE = 0.60
VAL_SIZE = 0.20
TEST_SIZE = 0.20

# Logistic Regression grid (only algorithm used, per scope).
GRID_C = [0.01, 0.1, 1.0, 10.0]
GRID_CLASS_WEIGHT = [None, "balanced"]
GRID_SOLVER = "lbfgs"
GRID_MAX_ITER = 5000

# CV folds on development (train+val) data.
CV_FOLDS = 5

# Business constraint for threshold selection: minimum recall on validation.
# We catch as many delinquent accounts as possible while keeping precision
# above a floor. If no threshold meets the recall floor, we report the best
# achievable and flag the constraint as unmet.
RECALL_FLOOR = 0.70
PRECISION_FLOOR = 0.30

# Bootstrap resamples for uncertainty on final test metrics.
N_BOOTSTRAP = 2000

# ---------------------------------------------------------------------------
# Threshold
# ---------------------------------------------------------------------------
DEFAULT_THRESHOLD = 0.5
