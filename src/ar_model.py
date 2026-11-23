import numpy as np
import pandas as pd
from statsmodels.tsa.ar_model import AutoReg


def fit_ar1(training: pd.Series) -> dict:
    fit = AutoReg(training.to_numpy(), lags=1, trend="c", old_names=False).fit()
    intercept, phi = map(float, fit.params)
    return {"intercept": intercept, "phi": phi, "nobs": int(fit.nobs),
            "residual_sd": float(np.sqrt(fit.sigma2)), "aic": float(fit.aic),
            "bic": float(fit.bic), "stationary": abs(phi) < 1,
            "long_run_mean": intercept / (1 - phi) if abs(phi) < 1 else None}


def forecast_ar1(spread: pd.Series, params: dict) -> pd.DataFrame:
    forecast = params["intercept"] + params["phi"] * spread
    return pd.DataFrame({"ar_pred_next_spread": forecast, "ar_pred_change": forecast - spread})
