"""Default offline two-pair research signals. No broker connectivity or model fitting."""
import argparse
import json
from pathlib import Path

import pandas as pd
import pandas_market_calendars as calendars

from backtest.reversal import reversal_direction
from src.data import align_pair, load_prices
from src.spreads import linked_spread, rolling_zscore

CALENDARS = {"HO_HO2": "CMEGlobex_HO", "ZW_ZS": "CMEGlobex_Grains"}
PAIRS = tuple(CALENDARS)
SOURCE = Path("results/futures_2026-11-23")
WALK = Path("backtest/output_walkforward/signals")
OUT = Path("research/two_pair_audit")


def candidate_folds(pair, schedule):
    archive = SOURCE / pair
    if schedule == "annual":
        metadata = sorted((WALK / pair).glob("*/model_metadata.json"))
    elif schedule == "frozen":
        metadata = [archive / "model_metadata.json"]
    else:
        raise ValueError(f"Unknown evaluation schedule {schedule}")
    if not metadata:
        raise FileNotFoundError(f"Missing fitted hedge metadata for {pair}")

    quotes = None
    for path in metadata:
        m = json.loads(path.read_text())
        legs = [m["legs"][m["pair_config"][key]] for key in ("leg_a", "leg_b")]
        if quotes is None:
            quotes = load_prices(archive / "leg_prices.csv", legs)
        if m["training_last"] >= m["evaluation_first"]:
            raise ValueError("Hedge training overlaps evaluation")
        in_fold = quotes.date.between(m["training_first"], m["evaluation_last"])
        bars = align_pair(quotes.loc[in_fold], legs)
        f = linked_spread(bars, legs[0]["price_factor"], legs[1]["price_factor"], m["spread"]["hedge_ratio"])
        f["z_score"], _ = rolling_zscore(f.spread, m["settings"]["z_window"])
        f = f.join(bars[["contract_a", "contract_b"]]).loc[m["evaluation_first"]:]
        f["direction"], _, _ = reversal_direction(f, confirm_before_exit=True)
        f["target"] = f.direction
        if schedule == "annual":
            year = f.index[0].year
            sessions = calendars.get_calendar(CALENDARS[pair]).valid_days(f"{year}-12-20", f"{year}-12-31")
            f.loc[f.index >= sessions[-2].tz_localize(None), "target"] = 0
        f["same_side_hedge"] = f.hedge_ratio < 0
        yield f, bars, quotes, legs, m, path.parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--schedule", choices=["annual", "frozen"], default="annual")
    parser.add_argument("--pairs", choices=PAIRS, nargs="+", default=PAIRS)
    parser.add_argument("--output", type=Path, default=OUT / "signals")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for pair in args.pairs:
        blocks = []
        for frame, _, _, _, meta, _ in candidate_folds(pair, args.schedule):
            frame = frame.assign(known_at_utc=(frame.index + pd.Timedelta(days=1)).tz_localize("UTC"),
                                 trained_through=meta["training_last"])
            blocks.append(frame)
        pd.concat(blocks).to_csv(args.output / f"{pair}_{args.schedule}.csv", index_label="bar_date")


if __name__ == "__main__":
    main()
