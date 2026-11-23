"""Write a deterministic synthetic contract chain for integration testing."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def synthetic_chain() -> pd.DataFrame:
    rng = np.random.default_rng(2718)
    dates = pd.bdate_range("2024-10-01", periods=245)
    expiries = pd.to_datetime([
        "2024-10-29", "2024-11-26", "2024-12-27", "2025-01-29", "2025-02-26",
        "2025-03-27", "2025-04-28", "2025-05-28", "2025-06-26", "2025-07-29",
        "2025-08-27", "2025-09-26", "2025-10-29", "2025-11-25", "2025-12-29",
    ])
    rows = []
    slope = 0.0
    spot = 2200.0
    for i, date in enumerate(dates):
        scale = [0.3, 0.8, 2.0][(i // 30) % 3]
        slope = 0.75 * slope + rng.normal(scale=scale)
        spot += rng.normal()
        for month, expiry in enumerate(expiries):
            days = (expiry - date).days
            if 0 <= days <= 150:
                price = spot + (month + 1) * (1.2 + slope) + 0.03 * month ** 2
                rows.append((date, "GC", expiry, "SYN-GC-" + expiry.strftime("%Y%m"), round(price, 2), 100))
    return pd.DataFrame(rows, columns=["date", "symbol", "contract_expiry", "contract", "close", "contract_multiplier"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    path = parser.parse_args().path
    synthetic_chain().to_csv(path, index=False)
