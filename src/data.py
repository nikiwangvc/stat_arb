from __future__ import annotations

import numpy as np
import pandas as pd


def _dates(values: pd.Series, name: str) -> pd.Series:
    if not values.astype("string").str.fullmatch(r"\d{4}-\d{2}-\d{2}").fillna(False).all():
        raise ValueError(f"{name} must contain ISO dates (YYYY-MM-DD)")
    return pd.to_datetime(values, format="%Y-%m-%d", errors="raise")


def _number(values: pd.Series, name: str, positive: bool = False) -> pd.Series:
    values = pd.to_numeric(values, errors="raise")
    if not np.isfinite(values).all() or (positive and values.le(0).any()):
        raise ValueError(f"Invalid {name}: expected finite" + (" positive values" if positive else " values"))
    return values


def _identify_contracts(frame: pd.DataFrame, symbol: str, kind: str) -> pd.DataFrame:
    if kind == "future":
        if "contract_expiry" not in frame:
            raise ValueError(f"Expiry-specific prices require contract_expiry for {symbol}")
        frame["contract_expiry"] = _dates(frame.contract_expiry, "contract_expiry")
        if frame.date.gt(frame.contract_expiry).any():
            raise ValueError(f"Post-expiry quote for {symbol}")
        fallback = symbol + "@" + frame.contract_expiry.dt.strftime("%Y-%m-%d")
        contract = frame.get("contract", fallback).fillna(fallback)
        if contract.str.strip().eq("").any():
            raise ValueError(f"Empty contract ID for {symbol}")
        frame["contract"] = contract
        if (frame.groupby("contract_expiry").contract.nunique().gt(1).any()
                or frame.groupby("contract").contract_expiry.nunique().gt(1).any()):
            raise ValueError(f"Inconsistent contract identity for {symbol}")
    else:
        if "contract_expiry" in frame and frame.contract_expiry.notna().any():
            raise ValueError(f"Expiry supplied for {kind} symbol {symbol}")
        if "contract" in frame and frame.contract.notna().any():
            if kind == "continuous" or frame.contract.dropna().ne(symbol).any():
                raise ValueError(f"Unexpected contract identity for {kind} symbol {symbol}")
        frame["contract_expiry"] = pd.NaT
        frame["contract"] = symbol if kind in {"etf", "equity"} else pd.NA
    if frame.duplicated(["date", "contract_expiry"]).any():
        raise ValueError(f"Duplicate quote for {symbol} on the same date and expiry")
    if frame.groupby("contract", dropna=False).contract_multiplier.nunique().gt(1).any():
        raise ValueError(f"Inconsistent contract multiplier for {symbol}")
    return frame


def load_prices(path, legs: list[dict]) -> pd.DataFrame:
    raw = pd.read_csv(path, dtype={"symbol": "string", "contract": "string"})
    missing = {"date", "symbol", "close"} - set(raw)
    if missing:
        raise ValueError(f"Missing CSV columns: {sorted(missing)}")
    if raw.symbol.isna().any() or raw.symbol.str.strip().eq("").any():
        raise ValueError("Missing symbol")
    frames = []
    for symbol, leg in {leg["symbol"]: leg for leg in legs}.items():
        frame = raw.loc[raw.symbol == symbol].copy()
        if frame.empty:
            raise ValueError(f"No data for symbol {symbol}")
        frame["date"] = _dates(frame.date, "date")
        kind = leg["kind"]
        if kind not in {"future", "etf", "equity", "continuous"}:
            raise ValueError(f"Unknown instrument kind: {kind}")
        for col in ("close", "open", "high", "low"):
            if col in frame:
                rows = frame.index if col == "close" else frame.index[frame[col].notna()]
                frame.loc[rows, col] = _number(frame.loc[rows, col], col, not leg.get("allow_nonpositive", False))
                frame[col] = pd.to_numeric(frame[col])
        if {"high", "low"} <= set(frame) and frame.high.lt(frame.low).any():
            raise ValueError(f"High below low for {symbol}")
        if "volume" in frame and _number(frame.volume.dropna(), "volume").lt(0).any():
            raise ValueError("Negative volume")
        default = float(leg["multiplier"])
        if not np.isfinite(default) or default <= 0:
            raise ValueError(f"Invalid default multiplier for {symbol}")
        supplied = frame.get("contract_multiplier", pd.Series(np.nan, index=frame.index))
        frame["contract_multiplier"] = _number(supplied.fillna(default), "contract_multiplier", True)
        if "research_close" in frame:
            if kind not in {"etf", "equity"}:
                raise ValueError("research_close is supported for equity and ETF inputs")
            frame["research_close"] = _number(frame.research_close, "research_close", True)
        frame["kind"] = kind
        frames.append(_identify_contracts(frame, symbol, kind))
    columns = ["date", "symbol", "kind", "contract", "contract_expiry", "close",
               "contract_multiplier", "open", "high", "low", "volume"]
    if "research_close" in raw:
        columns.append("research_close")
    return (pd.concat(frames, ignore_index=True).reindex(columns=columns)
            .sort_values(["date", "symbol", "contract_expiry"]).reset_index(drop=True))


def select_leg(prices: pd.DataFrame, dates: pd.DatetimeIndex, leg: dict) -> pd.DataFrame:
    """Select the scheduled contract even if its quote is missing."""
    quotes = prices.loc[prices.symbol == leg["symbol"]]
    if leg["kind"] == "future":
        expiries = pd.DatetimeIndex(pd.to_datetime(leg["expiries"]))
        rank, buffer = leg["rank"], leg["roll_days"]
        if (len(expiries) == 0 or expiries.hasnans or not expiries.is_monotonic_increasing
                or not expiries.is_unique or type(rank) is not int or rank < 1
                or type(buffer) is not int or buffer < 0):
            raise ValueError("Require sorted unique expiries, positive integer rank and nonnegative roll_days")
        slots = expiries.searchsorted(dates + pd.Timedelta(days=buffer), side="right") + rank - 1
        if (slots >= len(expiries)).any():
            raise ValueError(f"Extend the expiry roster for {leg['symbol']} rank {rank}")
        keys = pd.MultiIndex.from_arrays([dates, expiries[slots]], names=["date", "contract_expiry"])
        selected = quotes.set_index(["date", "contract_expiry"]).reindex(keys)
        selected.index = dates
    else:
        selected = quotes.set_index("date").reindex(dates)
    missing = selected.close.isna()
    if missing.any():
        raise ValueError(f"Missing aligned {leg['symbol']} quote on {dates[missing][0].date()}")
    return selected


def align_pair(prices: pd.DataFrame, legs: list[dict]) -> pd.DataFrame:
    dates = pd.DatetimeIndex(prices.date.unique(), name="date").sort_values()
    aligned = pd.DataFrame(index=dates)
    for side, leg in zip(("a", "b"), legs):
        selected = select_leg(prices, dates, leg)
        aligned[f"contract_{side}"] = selected.contract
        model_close = selected.get("research_close", selected.close)
        aligned[f"close_{side}"] = model_close
        if "research_close" in selected:
            aligned[f"basis_{side}"] = model_close / selected.close
        # Link a roll using the incoming contract's own previous close.
        previous = model_close.shift()
        if leg["kind"] == "future":
            rolled = selected.contract.ne(selected.contract.shift()).fillna(True)
            rolled.iloc[0] = False
            keys = pd.MultiIndex.from_arrays([dates.to_series().shift()[rolled], selected.contract[rolled]])
            lookup = prices.loc[prices.symbol == leg["symbol"]].set_index(["date", "contract"]).close
            previous.loc[rolled] = lookup.reindex(keys).to_numpy()
            if previous[rolled].isna().any():
                raise ValueError(f"Missing prior-session overlap quote for incoming {leg['symbol']} contract")
        else:
            rolled = pd.Series(False, index=dates)
        aligned[f"previous_{side}"] = previous
        aligned[f"roll_{side}"] = rolled
    return aligned
