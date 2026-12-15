"""Modelling: scikit-learn pipeline, training, prediction and bundle persistence.

Only Logistic Regression is used as the predictive algorithm (per scope).
All preprocessing is fit on training data only and applied identically at
inference via a single scikit-learn Pipeline, so train/test skew cannot occur.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import (
    BUNDLE_PATH,
    CATEGORICAL_FEATURES,
    DEFAULT_FEATURES,
    GRID_CLASS_WEIGHT,
    GRID_C,
    GRID_MAX_ITER,
    GRID_SOLVER,
    ID_COL,
    NUMERIC_FEATURES,
    PAYMENT_HISTORY_CATEGORICAL,
    PAYMENT_HISTORY_NUMERIC,
    RANDOM_STATE,
    TARGET,
)


@dataclass
class ModelBundle:
    pipeline: Pipeline
    threshold: float
    numeric_features: list[str]
    categorical_features: list[str]
    feature_names: list[str]
    target: str
    id_col: str
    metadata: dict


class DelinquencyModel:
    """Logistic Regression delinquency model with train-only preprocessing."""

    def __init__(
        self,
        numeric_features: Optional[list[str]] = None,
        categorical_features: Optional[list[str]] = None,
        C: float = 1.0,
        class_weight: Optional[str] = None,
        threshold: float = 0.5,
        random_state: int = RANDOM_STATE,
    ):
        self.numeric_features = list(numeric_features or NUMERIC_FEATURES)
        self.categorical_features = list(categorical_features or CATEGORICAL_FEATURES)
        self.feature_names = self.numeric_features + self.categorical_features
        self.C = C
        self.class_weight = class_weight
        self.threshold = float(threshold)
        self.random_state = random_state
        self.pipeline: Optional[Pipeline] = None
        self.is_fitted = False

    # ------------------------------------------------------------------ build
    def build_pipeline(self) -> Pipeline:
        """Construct the preprocessing + LogisticRegression pipeline.

        Numeric: median impute -> standard scale.
        Categorical: most-frequent impute -> OneHotEncoder (ignore unknown).
        The classifier is fit last, on transformed training data only.
        """
        numeric_transformer = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        categorical_transformer = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "onehot",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ),
            ]
        )

        preprocessor = ColumnTransformer(
            transformers=[
                ("num", numeric_transformer, self.numeric_features),
                ("cat", categorical_transformer, self.categorical_features),
            ],
            remainder="drop",
            sparse_threshold=0,
        )

        clf = LogisticRegression(
            C=self.C,
            class_weight=self.class_weight,
            solver=GRID_SOLVER,
            max_iter=GRID_MAX_ITER,
            random_state=self.random_state,
        )

        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("classifier", clf),
            ]
        )
        return pipeline

    # ------------------------------------------------------------------ fit
    def fit(self, X: pd.DataFrame, y: pd.Series) -> "DelinquencyModel":
        self.pipeline = self.build_pipeline()
        self.pipeline.fit(X[self.feature_names], y)
        self.is_fitted = True
        return self

    # ------------------------------------------------------------------ predict
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("Model is not fitted. Call fit() first.")
        missing = [c for c in self.feature_names if c not in X.columns]
        if missing:
            raise ValueError(f"Missing required features: {missing}")
        proba = self.pipeline.predict_proba(X[self.feature_names])[:, 1]
        proba = np.clip(proba, 0.0, 1.0)
        if not np.all(np.isfinite(proba)):
            raise ValueError("Non-finite probability produced.")
        return proba

    def predict(self, X: pd.DataFrame, threshold: Optional[float] = None) -> np.ndarray:
        thr = self.threshold if threshold is None else float(threshold)
        return (self.predict_proba(X) >= thr).astype(int)

    # ------------------------------------------------------------------ bundle
    def to_bundle(self) -> ModelBundle:
        if not self.is_fitted:
            raise RuntimeError("Model is not fitted.")
        return ModelBundle(
            pipeline=self.pipeline,
            threshold=self.threshold,
            numeric_features=self.numeric_features,
            categorical_features=self.categorical_features,
            feature_names=self.feature_names,
            target=TARGET,
            id_col=ID_COL,
            metadata={
                "C": self.C,
                "class_weight": self.class_weight,
                "algorithm": "LogisticRegression",
                "random_state": self.random_state,
            },
        )

    @classmethod
    def from_bundle(cls, bundle: ModelBundle) -> "DelinquencyModel":
        model = cls(
            numeric_features=bundle.numeric_features,
            categorical_features=bundle.categorical_features,
            threshold=bundle.threshold,
        )
        model.pipeline = bundle.pipeline
        model.feature_names = bundle.feature_names
        model.is_fitted = True
        return model

    def save(self, path=BUNDLE_PATH) -> None:
        import os

        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump(self.to_bundle(), path)

    @classmethod
    def load(cls, path=BUNDLE_PATH) -> "DelinquencyModel":
        bundle = joblib.load(path)
        return cls.from_bundle(bundle)
