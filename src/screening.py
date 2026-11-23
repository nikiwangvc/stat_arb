"""Summarize frozen training fits and collect comparable pairs into one CSV."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def screen_pair(training_legs: pd.DataFrame, training_spread: pd.Series, spread_fit: dict, ar: dict) -> dict:
    if not training_legs.index.equals(training_spread.index):
        raise ValueError("Training legs and spread must cover identical sessions")
    midpoint = len(training_spread) // 2
    early, late = training_spread.iloc[:midpoint], training_spread.iloc[midpoint:]
    correlation = training_legs.close_a.corr(training_legs.close_b)
    phi = ar["phi"]
    return {
        "method": spread_fit["method"], "sessions": len(training_spread),
        "level_correlation": float(correlation) if np.isfinite(correlation) else None,
        "hedge_ratio_model": spread_fit["hedge_ratio"],
        "engle_granger_p": spread_fit.get("training_engle_granger_pvalue"),
        "spread_adf_p": spread_fit["training_adf"]["pvalue"], "ar_phi": phi,
        "half_life_sessions": float(-np.log(2) / np.log(phi)) if 0 < phi < 1 else None,
        "first_half_mean": float(early.mean()), "second_half_mean": float(late.mean()),
        "first_half_sd": float(early.std()), "second_half_sd": float(late.std()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, default=Path("results/pair_comparison.csv"))
    args = parser.parse_args()
    rows = []
    for directory in args.directories:
        meta = json.loads((directory / "model_metadata.json").read_text())
        rows.append({"pair": meta["pair"], "training_first": meta["training_first"],
                     "training_last": meta["training_last"], **meta["screening"]})
    table = pd.DataFrame(rows)
    if table.pair.duplicated().any() or table[["training_first", "training_last"]].drop_duplicates().shape[0] != 1:
        raise ValueError("Compare distinct pairs over the same training period")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False, na_rep="NaN")
    print(table[["pair", "engle_granger_p", "ar_phi", "half_life_sessions"]].to_string(index=False))


if __name__ == "__main__":
    main()
