"""Estimate an expiry-specific futures import and optionally confirm its cost."""
from __future__ import annotations

import argparse
import os
from datetime import date
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import yaml

from src.data import align_pair, load_prices

# The GLBX feed's native quote convention and outright tick size for these products.
# Cash per native price point = definition quantity times dollars per quote unit.
TERMS = {
    "GC": ("USD/troy_oz", 0.1), "SI": ("USD/troy_oz", 0.005),
    "CL": ("USD/bbl", 0.01), "HO": ("USD/gal", 0.0001),
    "ZW": ("UScent/bu", 0.25), "ZS": ("UScent/bu", 0.25),
}
SCHEMAS = ("definition", "ohlcv-1d")


def acquire(client, request, directory, download, confirm=input):
    missing = [s for s in SCHEMAS if not (directory / f"{s}.dbn.zst").is_file()]
    costs = []
    for schema in missing:
        try:
            cost = Decimal(str(client.metadata.get_cost(**request, schema=schema)))
            if not cost.is_finite() or cost < 0:
                raise ValueError("invalid estimate")
        except Exception as exc:
            raise ValueError(f"Reliable Databento estimate unavailable for {schema}. Download stopped.") from exc
        costs.append(cost)
        print(f"{schema} estimate: USD {cost}")
    print(f"{request['symbols']} {request['start']} through {request['end']} (exclusive), "
          f"GLBX.MDP3. Total estimated incremental cost: USD {sum(costs)}")
    if not download:
        return False
    if missing and confirm("Type DOWNLOAD to authorize these requests at the displayed estimate: ") != "DOWNLOAD":
        return False
    directory.mkdir(parents=True, exist_ok=True)
    for schema in missing:
        # Keep complete vendor files so an interrupted import can resume without rebuying them.
        with TemporaryDirectory(dir=directory) as temp:
            part = Path(temp) / f"{schema}.dbn.zst"
            client.timeseries.get_range(**request, schema=schema, path=part)
            part.replace(directory / part.name)
    return True


def normalize_contracts(definitions, bars, legs):
    unknown = pd.Index(bars.instrument_id.unique()).difference(definitions.instrument_id.unique())
    if len(unknown):
        raise ValueError(f"Missing instrument definitions for IDs {unknown[:5].tolist()}")
    roots = {leg["symbol"]: leg for leg in legs}
    cols = ["instrument_id", "raw_symbol", "expiration", "unit_of_measure_qty", "currency", "min_price_increment"]
    terms = definitions.loc[definitions.instrument_class.eq("F"), cols].copy()
    terms["symbol"] = terms.raw_symbol.str.extract(r"^([A-Z]+)[FGHJKMNQUVXZ]\d{1,4}$", expand=False)
    terms = terms.loc[terms.symbol.isin(roots)]
    if terms[cols].isna().any().any() or set(terms.symbol) != set(roots):
        raise ValueError("Incomplete outright definitions for the requested roots")
    terms["first_seen"] = terms.index
    terms["first_seen"] = terms.groupby("instrument_id").first_seen.transform("min")
    terms = terms.drop_duplicates()
    if terms.instrument_id.duplicated().any():
        raise ValueError("Instrument terms or identity changed. Use a narrower verified interval.")
    terms["contract_expiry"] = pd.to_datetime(terms.expiration, utc=True).dt.strftime("%Y-%m-%d")
    terms["contract"] = terms.raw_symbol + "@" + terms.contract_expiry
    for root, leg in roots.items():
        group = terms.loc[terms.symbol == root]
        unit, tick = TERMS[root]
        dollars = 0.01 if unit.startswith("UScent/") else 1.0
        if (leg["quote_unit"] != unit or group.currency.ne("USD").any()
                or not np.allclose(group.min_price_increment, tick)
                or not np.allclose(group.unit_of_measure_qty * dollars, leg["multiplier"])):
            raise ValueError(f"Verify the quote units, contract size and native tick for {root}")
    terms["contract_multiplier"] = terms.symbol.map({r: leg["multiplier"] for r, leg in roots.items()})
    if terms.duplicated(["symbol", "contract_expiry"]).any():
        raise ValueError("Ambiguous contract for a root and expiry")
    output = bars.rename_axis("bar_start").reset_index().merge(terms, on="instrument_id", validate="many_to_one")
    if output.empty or (output.first_seen >= output.bar_start + pd.Timedelta(days=1)).any():
        raise ValueError("Missing contemporaneous definitions for the daily bars")
    output["date"] = output.bar_start.dt.strftime("%Y-%m-%d")
    columns = ["date", "symbol", "contract", "raw_symbol", "instrument_id", "contract_expiry",
               "contract_multiplier", "open", "high", "low", "close", "volume"]
    if not np.isfinite(output[["open", "high", "low", "close", "volume"]]).all().all():
        raise ValueError("Missing or invalid futures OHLCV")
    rosters = {r: sorted(terms.loc[terms.symbol == r, "contract_expiry"]) for r in roots}
    return output[columns].sort_values(["date", "symbol", "contract_expiry"]), rosters


def prepare(directory, definitions, bars, config, pair_name):
    pair = config["pairs"][pair_name]
    legs = [config["legs"][pair[k]] for k in ("leg_a", "leg_b")]
    quotes, rosters = normalize_contracts(definitions, bars, legs)
    for leg in legs:
        leg["expiries"] = rosters[leg["symbol"]]
    with TemporaryDirectory(dir=directory) as temp:
        stage = Path(temp)
        quotes.to_csv(stage / "prices.csv", index=False)
        aligned = align_pair(load_prices(stage / "prices.csv", legs), legs)
        ids = aligned[["contract_a", "contract_b"]]
        changes = ids.join(ids.shift().add_prefix("previous_"))
        changes.loc[aligned.roll_a | aligned.roll_b].to_csv(stage / "rolls.csv", index_label="date")
        (stage / "pairs.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
        for name in ("prices.csv", "rolls.csv", "pairs.yaml"):
            (stage / name).replace(directory / name)


def databento_key(env_file):
    key = os.environ.get("DATABENTO_API_KEY")
    if key or not env_file.is_file():
        return key
    for line in env_file.read_text().splitlines():
        name, sep, value = line.partition("=")
        if sep and name.strip() == "DATABENTO_API_KEY":
            return value.strip().strip("\"'")
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", required=True, choices=("GC_GC2", "HO_HO2", "CL_HO", "GC_SI", "ZW_ZS"))
    parser.add_argument("--start", type=date.fromisoformat, required=True)
    parser.add_argument("--end", type=date.fromisoformat, required=True, help="Exclusive UTC date")
    parser.add_argument("--config", type=Path, default=Path("config/pairs.yaml"))
    parser.add_argument("--download", action="store_true", help="Prompt for approval after displaying the cost")
    args = parser.parse_args()
    if not args.start < args.end <= pd.Timestamp.now(tz="UTC").date():
        parser.error("Choose a nonempty interval of completed UTC days")
    config = yaml.safe_load(args.config.read_text())
    pair = config["pairs"][args.pair]
    roots = sorted({config["legs"][pair[k]]["symbol"] for k in ("leg_a", "leg_b")})
    directory = Path("data/databento") / f"{args.pair}_{args.start}_{args.end}"
    key = databento_key(Path(__file__).resolve().parents[1] / ".env")
    if not key:
        parser.exit(2, "Set DATABENTO_API_KEY in the project .env or environment for an account-specific estimate.\n")
    import databento as db

    client = db.Historical(key=key)
    request = dict(dataset="GLBX.MDP3", start=str(args.start), end=str(args.end),
                   symbols=[r + ".FUT" for r in roots], stype_in="parent")
    if acquire(client, request, directory, args.download):
        definitions, bars = [db.DBNStore.from_file(directory / f"{s}.dbn.zst").to_df(map_symbols=False)
                             for s in SCHEMAS]
        prepare(directory, definitions, bars, config, args.pair)
        print(f"Verified contracts, roll overlaps and dates in {directory}")


if __name__ == "__main__":
    main()
