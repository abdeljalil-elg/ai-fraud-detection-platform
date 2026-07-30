"""Data cleaning utilities used before validation and model training."""

from __future__ import annotations

import pandas as pd


class DataCleaner:
    """Apply deterministic, auditable cleaning to raw transaction data."""

    def clean(self, dataframe: pd.DataFrame) -> pd.DataFrame:
        """Return a cleaned dataframe without mutating the input."""

        cleaned = dataframe.copy()
        cleaned.columns = [str(column).strip() for column in cleaned.columns]
        cleaned = cleaned.drop_duplicates().reset_index(drop=True)
        cleaned = cleaned.replace(r"^\s*$", pd.NA, regex=True)
        for column in cleaned.select_dtypes(include=["object", "string"]).columns:
            cleaned[column] = cleaned[column].astype("string").str.strip()
        return cleaned
