"""Tests for cross-validation utilities."""

from __future__ import annotations

import pandas as pd
import pytest

from fraud_detection.common.exceptions import DataValidationError
from fraud_detection.config.settings import MLSettings
from fraud_detection.ml.cross_validation import build_stratified_cv


def test_build_stratified_cv_caps_folds_to_minority_class() -> None:
    """CV folds should not exceed the minority class count."""

    target = pd.Series([0, 0, 0, 1, 1])
    cv = build_stratified_cv(MLSettings(cv_folds=5), target)

    assert cv.n_splits == 2


def test_build_stratified_cv_rejects_single_positive_sample() -> None:
    """Cross validation should fail clearly when a class has one sample."""

    target = pd.Series([0, 0, 0, 1])

    with pytest.raises(DataValidationError):
        build_stratified_cv(MLSettings(cv_folds=5), target)
