"""Tests for data cleaning."""

from __future__ import annotations

import pandas as pd

from fraud_detection.ml.cleaning import DataCleaner


def test_data_cleaner_normalizes_columns_and_values() -> None:
    """The cleaner should trim column names, values, and duplicate rows."""

    dataframe = pd.DataFrame({" amount ": [" 10 ", " 10 "], "country": [" US ", " US "]})

    cleaned = DataCleaner().clean(dataframe)

    assert list(cleaned.columns) == ["amount", "country"]
    assert len(cleaned) == 1
    assert cleaned.loc[0, "country"] == "US"
