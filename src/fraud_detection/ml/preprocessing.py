"""Preprocessing pipeline builders for fraud models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from fraud_detection.config.settings import MLSettings


class IQRWinsorizer(BaseEstimator, TransformerMixin):
    """Clip numeric outliers using the interquartile range rule."""

    def __init__(self, multiplier: float = 1.5) -> None:
        self.multiplier = multiplier

    def fit(self, X: Any, y: Any | None = None) -> "IQRWinsorizer":
        """Learn lower and upper clipping bounds for each numeric feature."""

        array = np.asarray(X, dtype=float)
        q1 = np.nanpercentile(array, 25, axis=0)
        q3 = np.nanpercentile(array, 75, axis=0)
        iqr = q3 - q1
        self.lower_bounds_ = q1 - self.multiplier * iqr
        self.upper_bounds_ = q3 + self.multiplier * iqr
        return self

    def transform(self, X: Any) -> np.ndarray:
        """Clip values to learned IQR bounds."""

        array = np.asarray(X, dtype=float)
        return np.clip(array, self.lower_bounds_, self.upper_bounds_)


@dataclass(frozen=True, slots=True)
class FeatureColumns:
    """Categorized feature columns used by the preprocessing pipeline."""

    numeric: list[str]
    categorical: list[str]


def infer_feature_columns(dataframe: pd.DataFrame) -> FeatureColumns:
    """Infer numeric and categorical columns from a dataframe."""

    numeric = [
        column
        for column in dataframe.columns
        if pd.api.types.is_numeric_dtype(dataframe[column])
        or pd.api.types.is_bool_dtype(dataframe[column])
    ]
    categorical = [column for column in dataframe.columns if column not in numeric]
    return FeatureColumns(numeric=numeric, categorical=categorical)


def build_preprocessor(dataframe: pd.DataFrame, settings: MLSettings) -> ColumnTransformer:
    """Build a sklearn ColumnTransformer for cleaning, scaling, and encoding."""

    columns = infer_feature_columns(dataframe)
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("outliers", IQRWinsorizer(multiplier=settings.outlier_iqr_multiplier)),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    transformers: list[tuple[str, Pipeline, list[str]]] = []
    if columns.numeric:
        transformers.append(("numeric", numeric_pipeline, columns.numeric))
    if columns.categorical:
        transformers.append(("categorical", categorical_pipeline, columns.categorical))
    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )
