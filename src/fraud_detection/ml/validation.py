"""Data validation for training and prediction payloads."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from fraud_detection.common.exceptions import DataValidationError


@dataclass(frozen=True, slots=True)
class DataValidationReport:
    """Summary of data validation findings."""

    rows: int
    columns: int
    warnings: list[str] = field(default_factory=list)


class DataValidator:
    """Validate fraud datasets before they enter ML pipelines."""

    def __init__(
        self,
        target_column: str,
        missing_threshold: float = 0.4,
        required_columns: set[str] | None = None,
    ) -> None:
        self._target_column = target_column
        self._missing_threshold = missing_threshold
        self._required_columns = required_columns or set()

    def validate_training_data(self, dataframe: pd.DataFrame) -> DataValidationReport:
        """Validate a labeled training dataframe."""

        self._validate_non_empty(dataframe)
        self._validate_duplicate_columns(dataframe)
        self._validate_required_columns(dataframe, required={self._target_column, *self._required_columns})
        self._validate_binary_target(dataframe)
        warnings = self._missing_value_warnings(dataframe)
        return DataValidationReport(rows=len(dataframe), columns=len(dataframe.columns), warnings=warnings)

    def validate_prediction_data(
        self,
        dataframe: pd.DataFrame,
        expected_features: list[str] | None = None,
    ) -> DataValidationReport:
        """Validate an unlabeled prediction dataframe."""

        self._validate_non_empty(dataframe)
        self._validate_duplicate_columns(dataframe)
        self._validate_required_columns(dataframe, required=self._required_columns)
        if expected_features:
            missing = sorted(set(expected_features) - set(dataframe.columns))
            if missing:
                msg = f"Prediction payload is missing required features: {missing}"
                raise DataValidationError(msg)
        warnings = self._missing_value_warnings(dataframe)
        return DataValidationReport(rows=len(dataframe), columns=len(dataframe.columns), warnings=warnings)

    def validate_payload(self, payload: dict[str, Any]) -> None:
        """Validate a single prediction payload."""

        if not payload:
            raise DataValidationError("Prediction payload must not be empty")
        missing = sorted(self._required_columns - set(payload))
        if missing:
            msg = f"Prediction payload is missing required features: {missing}"
            raise DataValidationError(msg)

    def _validate_non_empty(self, dataframe: pd.DataFrame) -> None:
        """Ensure a dataframe has rows and columns."""

        if dataframe.empty or len(dataframe.columns) == 0:
            raise DataValidationError("Dataframe must contain rows and columns")

    def _validate_duplicate_columns(self, dataframe: pd.DataFrame) -> None:
        """Reject duplicate column names because they make pipelines ambiguous."""

        duplicates = dataframe.columns[dataframe.columns.duplicated()].tolist()
        if duplicates:
            msg = f"Duplicate columns found: {duplicates}"
            raise DataValidationError(msg)

    def _validate_required_columns(self, dataframe: pd.DataFrame, required: set[str]) -> None:
        """Ensure required columns exist."""

        missing = sorted(required - set(dataframe.columns))
        if missing:
            msg = f"Missing required columns: {missing}"
            raise DataValidationError(msg)

    def _validate_binary_target(self, dataframe: pd.DataFrame) -> None:
        """Ensure the target column is binary."""

        values = set(dataframe[self._target_column].dropna().astype(int).unique().tolist())
        if not values.issubset({0, 1}) or len(values) < 2:
            msg = f"Target '{self._target_column}' must contain both 0 and 1 labels"
            raise DataValidationError(msg)

    def _missing_value_warnings(self, dataframe: pd.DataFrame) -> list[str]:
        """Return warnings for columns whose missing ratio exceeds the configured threshold."""

        warnings: list[str] = []
        ratios = dataframe.isna().mean()
        for column, ratio in ratios.items():
            if ratio > self._missing_threshold:
                warnings.append(
                    f"Column '{column}' has {ratio:.1%} missing values, above threshold "
                    f"{self._missing_threshold:.1%}"
                )
        return warnings
