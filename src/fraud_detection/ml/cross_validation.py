"""Cross-validation utilities shared by training and tuning."""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import StratifiedKFold

from fraud_detection.common.exceptions import DataValidationError
from fraud_detection.config.settings import MLSettings


def build_stratified_cv(settings: MLSettings, target: pd.Series) -> StratifiedKFold:
    """Build a StratifiedKFold object compatible with the target distribution."""

    minimum_class_count = int(target.value_counts().min())
    folds = min(settings.cv_folds, minimum_class_count)
    if folds < 2:
        raise DataValidationError(
            "Cross validation requires at least two samples in each target class"
        )
    return StratifiedKFold(
        n_splits=folds,
        shuffle=True,
        random_state=settings.random_state,
    )
