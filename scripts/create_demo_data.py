"""Create a realistic synthetic fraud dataset for local development."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def create_demo_data(rows: int, output: Path, seed: int = 42) -> pd.DataFrame:
    """Generate a synthetic transaction dataset with fraud labels."""

    rng = np.random.default_rng(seed)
    amount = rng.gamma(shape=2.0, scale=65.0, size=rows).round(2)
    hour = rng.integers(0, 24, size=rows)
    day_of_week = rng.integers(0, 7, size=rows)
    country = rng.choice(["US", "GB", "CA", "FR", "DE", "NG", "RU", "IR"], size=rows)
    merchant_category = rng.choice(
        ["grocery", "electronics", "travel", "gaming", "luxury", "fuel"],
        size=rows,
    )
    device_type = rng.choice(["desktop", "mobile", "tablet"], size=rows, p=[0.45, 0.45, 0.10])
    account_age_days = rng.integers(1, 3000, size=rows)
    transactions_last_24h = rng.poisson(lam=2.2, size=rows)

    high_risk_country = np.isin(country, ["NG", "RU", "IR"]).astype(int)
    night = np.isin(hour, [0, 1, 2, 3, 4, 5]).astype(int)
    expensive = (amount > np.quantile(amount, 0.92)).astype(int)
    new_account = (account_age_days < 30).astype(int)
    velocity = (transactions_last_24h >= 6).astype(int)
    risky_category = np.isin(merchant_category, ["gaming", "luxury", "travel"]).astype(int)
    mobile = (device_type == "mobile").astype(int)

    logits = (
        -4.0
        + 1.1 * high_risk_country
        + 0.8 * night
        + 1.0 * expensive
        + 1.2 * new_account
        + 1.3 * velocity
        + 0.5 * risky_category
        + 0.2 * mobile
    )
    probabilities = 1 / (1 + np.exp(-logits))
    is_fraud = rng.binomial(1, probabilities)

    dataframe = pd.DataFrame(
        {
            "amount": amount,
            "hour": hour,
            "day_of_week": day_of_week,
            "country": country,
            "merchant_category": merchant_category,
            "device_type": device_type,
            "account_age_days": account_age_days,
            "transactions_last_24h": transactions_last_24h,
            "is_fraud": is_fraud,
        }
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    dataframe.to_csv(output, index=False)
    return dataframe


def main() -> None:
    """Run the demo data generator."""

    parser = argparse.ArgumentParser(description="Create synthetic fraud training data")
    parser.add_argument("--rows", type=int, default=5000)
    parser.add_argument("--output", type=Path, default=Path("data/raw/transactions.csv"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    dataframe = create_demo_data(rows=args.rows, output=args.output, seed=args.seed)
    fraud_rate = dataframe["is_fraud"].mean()
    print(f"Wrote {len(dataframe):,} rows to {args.output} with fraud rate {fraud_rate:.2%}")


if __name__ == "__main__":
    main()
