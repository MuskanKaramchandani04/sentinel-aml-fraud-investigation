"""Generate reproducible synthetic retail-banking transactions.

The labels are injected from known scenarios, making this safe for a public
portfolio while still supporting measurable model evaluation.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd


COUNTRIES = ["AE", "IN", "GB", "US", "SA", "PK", "SG", "DE"]
CHANNELS = ["mobile", "web", "atm", "branch", "api"]
TYPES = ["transfer", "card", "cash_withdrawal", "cash_deposit", "bill_payment"]


def generate_transactions(
    n_rows: int = 12_000, seed: int = 42, output_path: str | None = None
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    account_ids = [f"ACC-{i:05d}" for i in range(1, 1001)]
    beneficiary_ids = [f"BEN-{i:05d}" for i in range(1, 1601)]
    start = datetime.now(timezone.utc) - timedelta(days=90)

    timestamps = [start + timedelta(seconds=int(x)) for x in rng.integers(0, 90 * 86400, n_rows)]
    amounts = np.round(rng.lognormal(mean=6.2, sigma=1.0, size=n_rows), 2)
    amounts = np.clip(amounts, 5, 80_000)

    df = pd.DataFrame(
        {
            "transaction_id": [f"TXN-{i:07d}" for i in range(1, n_rows + 1)],
            "timestamp": timestamps,
            "account_id": rng.choice(account_ids, n_rows),
            "beneficiary_id": rng.choice(beneficiary_ids, n_rows),
            "amount": amounts,
            "currency": "AED",
            "transaction_type": rng.choice(TYPES, n_rows, p=[0.47, 0.25, 0.10, 0.08, 0.10]),
            "channel": rng.choice(CHANNELS, n_rows, p=[0.48, 0.25, 0.09, 0.08, 0.10]),
            "country": rng.choice(COUNTRIES, n_rows, p=[0.68, 0.08, 0.05, 0.05, 0.05, 0.04, 0.03, 0.02]),
            "is_new_beneficiary": rng.binomial(1, 0.11, n_rows),
            "device_age_days": rng.integers(0, 1500, n_rows),
            "transactions_1h": np.maximum(1, rng.poisson(1.4, n_rows)),
            "transactions_24h": np.maximum(1, rng.poisson(5.5, n_rows)),
            "avg_amount_30d": np.round(rng.lognormal(5.9, 0.65, n_rows), 2),
            "account_age_days": rng.integers(10, 5000, n_rows),
            "label": 0,
            "scenario": "normal",
        }
    )

    # Inject five interpretable suspicious scenarios (about 5% total).
    scenarios = {
        "structuring": 0.012,
        "rapid_velocity": 0.012,
        "new_beneficiary_large_value": 0.010,
        "high_risk_corridor": 0.008,
        "account_takeover": 0.008,
    }
    remaining = np.arange(n_rows)
    for name, fraction in scenarios.items():
        size = int(n_rows * fraction)
        idx = rng.choice(remaining, size=size, replace=False)
        remaining = np.setdiff1d(remaining, idx)
        df.loc[idx, ["label", "scenario"]] = [1, name]
        if name == "structuring":
            df.loc[idx, "amount"] = rng.uniform(8_500, 9_999, size)
            df.loc[idx, "transactions_24h"] = rng.integers(7, 20, size)
            df.loc[idx, "transaction_type"] = "transfer"
        elif name == "rapid_velocity":
            df.loc[idx, "transactions_1h"] = rng.integers(8, 25, size)
            df.loc[idx, "transactions_24h"] = rng.integers(20, 70, size)
        elif name == "new_beneficiary_large_value":
            df.loc[idx, "amount"] = rng.uniform(18_000, 75_000, size)
            df.loc[idx, "is_new_beneficiary"] = 1
        elif name == "high_risk_corridor":
            df.loc[idx, "country"] = rng.choice(["IR", "KP", "SY"], size)
            df.loc[idx, "amount"] = rng.uniform(12_000, 60_000, size)
        elif name == "account_takeover":
            df.loc[idx, "device_age_days"] = rng.integers(0, 3, size)
            df.loc[idx, "is_new_beneficiary"] = 1
            df.loc[idx, "channel"] = "web"
            df.loc[idx, "amount"] = rng.uniform(10_000, 50_000, size)

    # Add benign lookalikes so the model cannot simply memorize the injected
    # thresholds. These represent legitimate travel, payroll and business use.
    lookalike_size = int(n_rows * 0.035)
    lookalikes = rng.choice(remaining, size=lookalike_size, replace=False)
    groups = np.array_split(lookalikes, 3)
    df.loc[groups[0], "amount"] = rng.uniform(14_000, 55_000, len(groups[0]))
    df.loc[groups[0], "is_new_beneficiary"] = 1
    df.loc[groups[1], "transactions_1h"] = rng.integers(7, 18, len(groups[1]))
    df.loc[groups[1], "transactions_24h"] = rng.integers(18, 50, len(groups[1]))
    df.loc[groups[2], "device_age_days"] = rng.integers(0, 4, len(groups[2]))
    df.loc[groups[2], "amount"] = rng.uniform(9_000, 35_000, len(groups[2]))

    # Small label uncertainty mirrors reviewed cases where the visible fields
    # do not contain the complete analyst context.
    uncertain = rng.choice(np.arange(n_rows), size=int(n_rows * 0.006), replace=False)
    df.loc[uncertain, "label"] = 1 - df.loc[uncertain, "label"]
    df.loc[uncertain, "scenario"] = "analyst_context_uncertainty"

    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df["hour"] = df["timestamp"].dt.hour
    df["amount_to_average"] = (df["amount"] / df["avg_amount_30d"].clip(lower=1)).round(3)
    df = df.sort_values("timestamp").reset_index(drop=True)

    if output_path:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
    return df


if __name__ == "__main__":
    generate_transactions(output_path="data/generated/transactions.csv")
