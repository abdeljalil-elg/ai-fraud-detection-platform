"""Feature engineering transformers."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class TransactionFeatureEngineer(BaseEstimator, TransformerMixin):
    """Create robust fraud-oriented features from common transaction columns."""

    def __init__(self, high_risk_countries: list[str] | None = None) -> None:
        self.high_risk_countries = high_risk_countries or []

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "TransactionFeatureEngineer":
        """Fit the transformer; no state is learned."""

        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Add deterministic engineered features while preserving input columns."""

        dataframe = _ensure_dataframe(X).copy()
        amount_column = _first_existing(dataframe, ["amount", "transaction_amount", "txn_amount"])
        hour_column = _first_existing(dataframe, ["hour", "transaction_hour"])
        day_column = _first_existing(dataframe, ["day_of_week", "weekday"])
        country_column = _first_existing(dataframe, ["country", "merchant_country", "billing_country"])

        if amount_column is not None:
            amount = pd.to_numeric(dataframe[amount_column], errors="coerce").clip(lower=0)
            dataframe["amount_log"] = np.log1p(amount)
            dataframe["amount_is_round"] = (amount.mod(10).fillna(1) == 0).astype(int)

        if hour_column is not None:
            hour = pd.to_numeric(dataframe[hour_column], errors="coerce").fillna(0) % 24
            dataframe["hour_sin"] = np.sin(2 * np.pi * hour / 24)
            dataframe["hour_cos"] = np.cos(2 * np.pi * hour / 24)
            dataframe["is_night_transaction"] = hour.isin([0, 1, 2, 3, 4, 5]).astype(int)

        if day_column is not None:
            day = pd.to_numeric(dataframe[day_column], errors="coerce").fillna(0) % 7
            dataframe["day_of_week_sin"] = np.sin(2 * np.pi * day / 7)
            dataframe["day_of_week_cos"] = np.cos(2 * np.pi * day / 7)
            dataframe["is_weekend"] = day.isin([5, 6]).astype(int)

        if country_column is not None:
            countries = dataframe[country_column].astype(str).str.upper()
            high_risk = {country.upper() for country in self.high_risk_countries}
            dataframe["is_high_risk_country"] = countries.isin(high_risk).astype(int)

        return dataframe


def _ensure_dataframe(value: Any) -> pd.DataFrame:
    """Convert a supported tabular value into a dataframe."""

    if isinstance(value, pd.DataFrame):
        return value
    return pd.DataFrame(value)


def _first_existing(dataframe: pd.DataFrame, candidates: list[str]) -> str | None:
    """Return the first candidate column present in the dataframe."""

    for candidate in candidates:
        if candidate in dataframe.columns:
            return candidate
    return None
