"""Data ingestion utilities for model training."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from fraud_detection.common.exceptions import DataValidationError


class DataIngestionPipeline:
    """Read tabular fraud data from supported file formats."""

    SUPPORTED_SUFFIXES = {".csv", ".parquet", ".json", ".jsonl"}

    def read(self, path: Path | str) -> pd.DataFrame:
        """Load a dataframe from CSV, Parquet, JSON, or JSON Lines."""

        data_path = Path(path)
        if not data_path.exists():
            msg = f"Training data not found: {data_path}"
            raise FileNotFoundError(msg)
        suffix = data_path.suffix.lower()
        if suffix == ".csv":
            return pd.read_csv(data_path)
        if suffix == ".parquet":
            return pd.read_parquet(data_path)
        if suffix == ".json":
            return pd.read_json(data_path)
        if suffix == ".jsonl":
            return pd.read_json(data_path, lines=True)
        msg = f"Unsupported data format {suffix}. Supported: {sorted(self.SUPPORTED_SUFFIXES)}"
        raise DataValidationError(msg)

    def split_features_target(
        self,
        dataframe: pd.DataFrame,
        target_column: str,
    ) -> tuple[pd.DataFrame, pd.Series]:
        """Split a dataframe into features and target."""

        if target_column not in dataframe.columns:
            msg = f"Target column '{target_column}' is missing"
            raise DataValidationError(msg)
        return dataframe.drop(columns=[target_column]), dataframe[target_column].astype(int)
