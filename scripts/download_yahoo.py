"""Download completed US sessions and retain execution and total-return price bases."""
from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pandas_market_calendars as calendars
import yfinance as yf

PAIRS = ("XOM_CVX", "KO_PEP", "GLD_IAU")
START = "2016-01-01"


def completed_sessions(now: pd.Timestamp) -> pd.DatetimeIndex:
    schedule = calendars.get_calendar("NYSE").schedule(START, now.tz_convert("America/New_York").date())
    return schedule.index[schedule.market_close <= now]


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
    prices = ["open", "high", "low", "close"]
    required = prices + ["adj_close", "volume", "stock_splits", "dividends"]
    values = history[required].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(values).all().all() or (values[prices + ["adj_close"]] <= 0).any().any():
        raise ValueError(f"Missing or invalid daily prices/actions for {symbol}")
    if (values[["volume", "stock_splits", "dividends"]] < 0).any().any():
        raise ValueError(f"Invalid volume or corporate action for {symbol}")
    if (values.high.lt(values[["open", "close"]].max(axis=1)).any()
            or values.low.gt(values[["open", "close"]].min(axis=1)).any()):
        raise ValueError(f"OHLC bounds inconsistent for {symbol}")
    # Yahoo expresses past OHLC and dividends in the latest split's share units.
    splits = values.stock_splits.replace(0, 1)
    after = splits.iloc[::-1].cumprod().iloc[::-1] / splits
    output = values[prices].mul(after, axis=0)
    output["volume"] = values.volume / after
    output["adj_close"] = values.adj_close
    output["research_close"] = 100 * values.adj_close / values.adj_close.iloc[0]
    output["stock_splits"] = values.stock_splits
    output["dividends"] = values.dividends * after
    gains = history.get("capital_gains", pd.Series(0., index=sessions))
    if not np.isfinite(gains).all():
        raise ValueError(f"Invalid capital gains for {symbol}")
    output["capital_gains"] = gains * after
    output["yahoo_split_factor"] = after
    output.insert(0, "symbol", symbol)
    return output.rename_axis("date").reset_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", choices=PAIRS, required=True)
    args = parser.parse_args()
    sessions = completed_sessions(pd.Timestamp.now(tz="UTC"))
    end = (sessions[-1] + pd.Timedelta(days=1)).date().isoformat()
    path = Path("data") / f"{args.pair}.csv"
    path.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp:
        yf.set_tz_cache_location(temp)
        frames = []
        for symbol in args.pair.split("_"):
            history = yf.Ticker(symbol).history(start=START, end=end, interval="1d", auto_adjust=False,
                                                actions=True, keepna=True, raise_errors=True)
            frames.append(normalize_history(history, symbol, sessions))
        combined = pd.concat(frames).sort_values(["date", "symbol"])
        staged = Path(temp) / path.name
        combined.to_csv(staged, index=False)
        staged.replace(path)
    print(f"{path}: {len(sessions)} aligned sessions, {sessions[0].date()} through {sessions[-1].date()}")


if __name__ == "__main__":
    main()
