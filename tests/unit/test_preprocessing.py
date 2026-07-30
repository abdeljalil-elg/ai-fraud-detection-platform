"""Tests for feature engineering and preprocessing."""

from __future__ import annotations

import numpy as np
import pandas as pd

from fraud_detection.config.settings import MLSettings
from fraud_detection.ml.features import TransactionFeatureEngineer
from fraud_detection.ml.preprocessing import IQRWinsorizer, build_preprocessor, infer_feature_columns


def test_transaction_feature_engineer_adds_expected_features(sample_dataframe: pd.DataFrame) -> None:
    """Feature engineering should add transaction-derived columns."""

    features = sample_dataframe.drop(columns=["is_fraud"])
    transformed = TransactionFeatureEngineer(high_risk_countries=["NG"]).fit_transform(features)

    assert "amount_log" in transformed.columns
    assert "hour_sin" in transformed.columns
    assert "is_high_risk_country" in transformed.columns
    assert transformed["is_high_risk_country"].sum() == 1


def test_iqr_winsorizer_clips_outliers() -> None:
    """Outliers should be clipped to IQR bounds."""

    values = np.array([[1.0], [2.0], [3.0], [1000.0]])
    winsorizer = IQRWinsorizer(multiplier=1.5).fit(values)

    clipped = winsorizer.transform(values)

    assert clipped.max() < 1000.0


def test_build_preprocessor_transforms_mixed_dataframe(sample_dataframe: pd.DataFrame) -> None:
    """The preprocessor should handle numeric and categorical columns."""

    features = sample_dataframe.drop(columns=["is_fraud"])
    engineered = TransactionFeatureEngineer(["NG"]).fit_transform(features)
    preprocessor = build_preprocessor(engineered, MLSettings())
    transformed = preprocessor.fit_transform(engineered)
    columns = infer_feature_columns(engineered)

    assert transformed.shape[0] == len(sample_dataframe)
    assert columns.numeric
    assert columns.categorical
