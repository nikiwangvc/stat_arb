from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from statsmodels.tsa.stattools import adfuller, coint


def build_spread(aligned: pd.DataFrame, legs: list[dict], pair: dict,
                 train_end: pd.Timestamp) -> tuple[pd.DataFrame, dict]:
    a, b = legs
    method = pair["method"]
    if method == "calendar":
        if (a["kind"] != "future" or b["kind"] != "future" or a["symbol"] != b["symbol"]
                or a["rank"] >= b["rank"] or a["expiries"] != b["expiries"]
                or a["roll_days"] != b["roll_days"]):
            raise ValueError("A calendar spread requires near/far ranks of the same expiry chain and roll rule")
    if method in {"calendar", "unit"} and a["model_unit"] != b["model_unit"]:
        raise ValueError("Convert both legs to the same model_unit for this spread")
    fa, fb = float(a["price_factor"]), float(b["price_factor"])
    if not np.isfinite([fa, fb]).all() or min(fa, fb) <= 0:
        raise ValueError("price_factor must be finite and positive")
    pa, pb = fa * aligned.close_a, fb * aligned.close_b
    train = aligned.index <= train_end
    if train.sum() < 30 or train.all():
        raise ValueError("Require at least 30 training closes and a later evaluation period")
    meta = {"method": method}
    if method == "ols":
        if pb[train].nunique() < 2 or pa[train].nunique() < 2:
            raise ValueError("OLS hedge fit requires variation in both training legs")
        x = pb[train].to_numpy().reshape(-1, 1)
        fit = LinearRegression().fit(x, pa[train])
        beta = float(fit.coef_[0])
        meta["ols_intercept"] = float(fit.intercept_)
        _, pvalue, _ = coint(pa[train], pb[train], trend="c", autolag="aic")
        meta["training_engle_granger_pvalue"] = float(pvalue)
    elif method in {"calendar", "unit"}:
        beta = float(pair["hedge_ratio"])
    else:
        raise ValueError(f"Unknown spread method: {method}")
    if not np.isfinite(beta) or beta == 0:
        raise ValueError("Require a finite, nonzero hedge ratio")
    frame = linked_spread(aligned, fa, fb, beta)
    training_spread = frame.spread[train]
    if training_spread.nunique() < 3:
        raise ValueError("Training spread has insufficient variation")
    adf = adfuller(training_spread, regression="c", autolag="AIC")
    meta.update(hedge_ratio=beta, training_adf={"statistic": float(adf[0]),
                "pvalue": float(adf[1]), "lags": int(adf[2]), "nobs": int(adf[3])})
    return frame, meta


def linked_spread(aligned, fa, fb, beta):
    """Construct the roll-linked spread with a supplied, already-known hedge."""
    pa, pb = fa * aligned.close_a, fb * aligned.close_b
    raw = pa - beta * pb
    roll = aligned.roll_a | aligned.roll_b
    incoming_previous = fa * aligned.previous_a - beta * fb * aligned.previous_b
    adjustment = (raw.shift() - incoming_previous).where(roll, 0.0).cumsum()
    return pd.DataFrame({"spread": raw + adjustment, "raw_spread": raw,
                          "roll_adjustment": adjustment, "roll": roll, "hedge_ratio": beta})


def rolling_zscore(spread: pd.Series, window: int) -> tuple[pd.Series, pd.Series]:
    if type(window) is not int or window < 2:
        raise ValueError("z_window must be an integer of at least two closes")
    history = spread.rolling(window, min_periods=window)
    mean, scale = history.mean(), history.std(ddof=1)
    return (spread - mean) / scale.where(scale > 0), mean
