"""Tests for data validation."""

from __future__ import annotations

import pandas as pd
import pytest

from fraud_detection.common.exceptions import DataValidationError
from fraud_detection.ml.validation import DataValidator


def test_validate_training_data_accepts_valid_dataset(sample_dataframe: pd.DataFrame) -> None:
    """A valid labeled dataframe should produce a report."""

    report = DataValidator(target_column="is_fraud").validate_training_data(sample_dataframe)

    assert report.rows == len(sample_dataframe)
    assert report.columns == len(sample_dataframe.columns)


def test_validate_training_data_rejects_missing_target(sample_dataframe: pd.DataFrame) -> None:
    """Training data without target must be rejected."""

    dataframe = sample_dataframe.drop(columns=["is_fraud"])

    with pytest.raises(DataValidationError):
        DataValidator(target_column="is_fraud").validate_training_data(dataframe)


def test_validate_payload_rejects_empty_payload() -> None:
    """Empty prediction payloads should not pass validation."""

    with pytest.raises(DataValidationError):
        DataValidator(target_column="is_fraud").validate_payload({})
