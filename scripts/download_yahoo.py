"""Download completed US sessions and retain execution and total-return price bases."""
from __future__ import annotations

import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pandas_market_calendars as calendars
import yfinance as yf

PAIRS = ("XOM_CVX", "KO_PEP", "GLD_IAU")
START = "2016-01-01"
OHLC = ["open", "high", "low", "close"]


def completed_sessions(now: pd.Timestamp) -> pd.DatetimeIndex:
    schedule = calendars.get_calendar("NYSE").schedule(START, now.tz_convert("America/New_York").date())
    return schedule.index[schedule.market_close <= now]


def validated_values(history, symbol):
    required = OHLC + ["adj_close", "volume", "stock_splits", "dividends"]
    values = history[required].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(values).all().all() or (values[OHLC + ["adj_close"]] <= 0).any().any():
        raise ValueError(f"Missing or invalid daily prices/actions for {symbol}")
    if (values[["volume", "stock_splits", "dividends"]] < 0).any().any():
        raise ValueError(f"Invalid volume or corporate action for {symbol}")
    if (values.high.lt(values[["open", "close"]].max(axis=1)).any()
            or values.low.gt(values[["open", "close"]].min(axis=1)).any()):
        raise ValueError(f"OHLC bounds inconsistent for {symbol}")
    return values


def normalize_history(history: pd.DataFrame, symbol: str, sessions: pd.DatetimeIndex) -> pd.DataFrame:
    history = history.rename(columns=lambda name: name.lower().replace(" ", "_")).copy()
    if history.empty:
        raise ValueError(f"No Yahoo history for {symbol}")
    dates = pd.DatetimeIndex(history.index)
    if dates.tz is not None:
        dates = dates.tz_convert("America/New_York").tz_localize(None)
    history.index = dates.normalize()
    if history.index.has_duplicates:
        raise ValueError(f"Duplicate session for {symbol}")
    missing, extra = sessions.difference(history.index), history.index.difference(sessions)
    if len(missing) or len(extra):
        raise ValueError(f"{symbol} last supplied date {history.index.max().date()}. "
                         f"Missing sessions {missing[:4].date}, unexpected sessions {extra[:4].date}")
    history = history.loc[sessions]
    values = validated_values(history, symbol)
    # Yahoo expresses past OHLC and dividends in the latest split's share units.
    splits = values.stock_splits.replace(0, 1)
    after = splits.iloc[::-1].cumprod().iloc[::-1] / splits
    output = values[OHLC].mul(after, axis=0)
    output["volume"] = values.volume / after
    output["adj_close"] = values.adj_close
    output["research_close"] = 100 * values.adj_close / values.adj_close.iloc[0]
    output["stock_splits"] = values.stock_splits
    output["dividends"] = values.dividends * after
    gains = history.get("capital_gains", pd.Series(0., index=sessions))
    if not np.isfinite(gains).all() or (gains < 0).any():
        raise ValueError(f"Invalid capital gains for {symbol}")
    output["capital_gains"] = gains * after
    output["yahoo_split_factor"] = after
    output.insert(0, "symbol", symbol)
    return output.rename_axis("date").reset_index()


def update_symbol(cached, symbol, sessions, history):
    """Fetch runs of missing sessions and stitch Yahoo adjustment vintages."""
    if not cached.index.is_unique or len(cached.index.difference(sessions)):
        raise ValueError(f"Duplicate or unexpected cached session for {symbol}")
    if not cached.empty:
        validated_values(cached, symbol)
        extra = cached[["research_close", "yahoo_split_factor", "capital_gains"]]
        if (not np.isfinite(extra).all().all() or (extra[["research_close", "yahoo_split_factor"]] <= 0).any().any()
                or (extra.capital_gains < 0).any()):
            raise ValueError(f"Invalid cached research prices or actions for {symbol}")
    missing = sessions.difference(cached.index)
    if missing.empty:
        return cached
    positions = sessions.get_indexer(missing)
    parts = []
    for run in np.split(positions, np.flatnonzero(np.diff(positions) > 1) + 1):
        start = sessions[run[0]].date()
        end = (sessions[run[-1]] + pd.Timedelta(days=1)).date()
        parts.append(history(start=str(start), end=str(end), interval="1d", auto_adjust=False,
                             actions=True, keepna=True, raise_errors=True))
    new = normalize_history(pd.concat(parts), symbol, missing).set_index("date")
    if cached.empty:
        return new

    full = pd.concat([cached, new]).loc[sessions]
    splits = full.stock_splits.replace(0, 1)
    after = splits.iloc[::-1].cumprod().iloc[::-1] / splits
    # Fetched gap prices also reflect later splits already present in the cache.
    factor = after.loc[missing] / new.yahoo_split_factor
    native = OHLC + ["dividends", "capital_gains"]
    full.loc[missing, native] = new[native].mul(factor, axis=0)
    full.loc[missing, "volume"] = new.volume / factor
    full["yahoo_split_factor"] = after

    # Across each cache/vendor boundary, express yesterday's close in today's
    # share units and remove today's cash distribution to recover its adjusted close.
    prior = (full.close.shift() / splits - full.dividends - full.capital_gains) * (full.adj_close / full.close)
    old = pd.Series(sessions.isin(cached.index), index=sessions)
    bridge = prior / full.adj_close.shift()
    scales = pd.concat([bridge[old.shift(fill_value=False) & ~old],
                        1 / bridge[~old.shift(fill_value=True) & old]])
    scale = scales.iloc[0]
    if scale <= 0 or not np.isfinite(scales).all() or not np.allclose(scales, scale, rtol=5e-5, atol=0):
        raise ValueError(f"Inconsistent Yahoo adjustment vintages at a data boundary for {symbol}")
    full.loc[cached.index, "adj_close"] *= scale
    full["research_close"] = 100 * full.adj_close / full.adj_close.iloc[0]
    if sessions[0] in cached.index:
        # Keep the exact original research vintage, including floating-point precision.
        if not np.allclose(full.loc[cached.index, "research_close"], cached.research_close):
            raise ValueError(f"Inconsistent cached research basis for {symbol}")
        full.loc[cached.index, "research_close"] = cached.research_close
    return full


def refresh_pair(path, sessions):
    symbols = path.stem.split("_")
    cached = pd.DataFrame(index=pd.DatetimeIndex([], name="date"), columns=["symbol"])
    initial = path.read_bytes() if path.exists() else None
    if initial is not None:
        cached = pd.read_csv(BytesIO(initial), parse_dates=["date"], float_precision="round_trip").set_index("date")
        if not cached.symbol.isin(symbols).all():
            raise ValueError(f"Unexpected symbol in {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp:
        yf.set_tz_cache_location(temp)
        frames = [update_symbol(cached.loc[cached.symbol == s], s, sessions, yf.Ticker(s).history)
                  for s in symbols]
        combined = pd.concat(frames).rename_axis("date").reset_index().sort_values(["date", "symbol"])
        if len(combined) == len(cached):
            return
        staged = Path(temp) / path.name
        combined.to_csv(staged, index=False)
        if initial is not None:
            archive = path.parent / "archive" / sha256(initial).hexdigest() / path.name
            archive.parent.mkdir(parents=True, exist_ok=True)
            previous = Path(temp) / "previous.csv"
            previous.write_bytes(initial)
            previous.replace(archive)
        if (path.read_bytes() if path.exists() else None) != initial:
            raise ValueError(f"{path} changed during the download. Retry using the updated cache.")
        staged.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", choices=PAIRS, required=True)
    args = parser.parse_args()
    sessions = completed_sessions(pd.Timestamp.now(tz="UTC"))
    path = Path("data") / f"{args.pair}.csv"
    refresh_pair(path, sessions)
    print(f"{path}: {len(sessions)} aligned sessions, {sessions[0].date()} through {sessions[-1].date()}")


if __name__ == "__main__":
    main()
