"""Tests for data ingestion."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from fraud_detection.common.exceptions import DataValidationError
from fraud_detection.ml.data import DataIngestionPipeline


def test_data_ingestion_reads_csv_and_splits_target(
    tmp_path: Path,
    sample_dataframe: pd.DataFrame,
) -> None:
    """CSV ingestion should return features and a binary target series."""

    path = tmp_path / "transactions.csv"
    sample_dataframe.to_csv(path, index=False)
    ingestion = DataIngestionPipeline()

    dataframe = ingestion.read(path)
    features, target = ingestion.split_features_target(dataframe, "is_fraud")

    assert len(dataframe) == len(sample_dataframe)
    assert "is_fraud" not in features.columns
    assert target.tolist() == sample_dataframe["is_fraud"].tolist()


def test_data_ingestion_rejects_unknown_suffix(tmp_path: Path) -> None:
    """Unsupported file formats should fail with a validation error."""

    path = tmp_path / "transactions.txt"
    path.write_text("not,a,dataset", encoding="utf-8")

    with pytest.raises(DataValidationError):
        DataIngestionPipeline().read(path)
