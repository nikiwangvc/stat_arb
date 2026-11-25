from __future__ import annotations

import numpy as np
import pandas as pd
from hmmlearn import _hmmc
from hmmlearn.hmm import GaussianHMM
from scipy.special import softmax
from sklearn.preprocessing import StandardScaler
from statsmodels.regression.linear_model import OLS


DEFAULT_RISK_WEIGHTS = {"low": 1.0, "medium": 0.5, "high": 0.0}


def spread_features(spread: pd.Series, window: int) -> pd.DataFrame:
    if type(window) is not int or window < 2:
        raise ValueError("volatility_window must be an integer of at least two changes")
    change = spread.diff()
    return pd.DataFrame({"change": change, "volatility": change.rolling(window).std(ddof=1)})


def filtered_probabilities(model: GaussianHMM, observations: np.ndarray,
                           previous: np.ndarray | None = None) -> np.ndarray:
    """Normalize hmmlearn's native log-forward lattice at each observation."""
    prior = model.startprob_ if previous is None else previous @ model.transmat_
    likelihood = model._compute_log_likelihood(observations)
    _, forward = _hmmc.forward_log(prior, model.transmat_, likelihood)
    probabilities = softmax(forward, axis=1)
    if not np.isfinite(probabilities).all():
        raise ValueError("Nonfinite HMM filter output. Inspect input scale and fitted variances.")
    return probabilities


def _characterize(probs, features, spread, mean, settings, converged):
    # Outcomes end inside training. Compare tomorrow's level to today's frozen mean.
    level = spread.reindex(features.index)
    deviation = level - mean.reindex(level.index)
    next_change = level.shift(-1) - level
    signed_distance_change = (deviation + next_change).abs() - deviation.abs()
    states = []
    for state in range(3):
        confident = probs[:, state] >= settings["state_confidence"]
        valid = confident & signed_distance_change.notna() & signed_distance_change.ne(0)
        inward = signed_distance_change[valid].lt(0)
        products = (features.change * next_change)[valid].dropna()
        continuation = products[products != 0].gt(0)
        states.append({
            "state": state, "confident_days": int(confident.sum()), "outcome_days": int(valid.sum()),
            "filtered_occupancy": float(probs[:, state].mean()),
            "mean_trailing_volatility": float(features.volatility[confident].mean()) if confident.any() else None,
            "inward_rate": float(inward.mean()) if len(inward) else None,
            "continuation_days": len(continuation),
            "continuation_rate": float(continuation.mean()) if len(continuation) else None,
        })

    if not converged:
        return states, {}, "EM did not reach its likelihood tolerance"
    if min(s["outcome_days"] for s in states) < settings["min_state_days"]:
        return states, {}, "Too few confident training outcomes in at least one state"
    low, mid, high = sorted(states, key=lambda s: s["mean_trailing_volatility"])
    if high["mean_trailing_volatility"] <= settings["volatility_ratio"] * mid["mean_trailing_volatility"]:
        return states, {}, "Highest-volatility state is insufficiently separated"
    labels = {"unstable": high["state"]}
    favorable, trending = sorted([low, mid], key=lambda s: s["inward_rate"], reverse=True)
    hit = settings["min_hit_rate"]
    if (favorable["inward_rate"] >= hit and trending["inward_rate"] <= 1 - hit
            and trending["continuation_days"] >= settings["min_state_days"] and trending["continuation_rate"] >= hit):
        labels.update(favorable=favorable["state"], trending=trending["state"])
        return states, labels, "All three training criteria met"
    return states, labels, "Training outcomes do not distinguish favorable and trending states"


def volatility_ranking(states, train_prob, train_volatility, settings, converged):
    weights = settings.get("hmm_risk_weights", DEFAULT_RISK_WEIGHTS)
    if (not isinstance(weights, dict) or weights.keys() != DEFAULT_RISK_WEIGHTS.keys()
            or not all(type(w) in (float, int) and np.isfinite(w) and w >= 0 for w in weights.values())):
        raise ValueError("hmm_risk_weights requires finite nonnegative low, medium and high weights")
    ranking = {"state_by_rank": {}, "weights": weights, "status": "unavailable",
               "metric": "mean_trailing_volatility on confident training days",
               "interval_method": "Bartlett HAC, 95% family coverage using three Bonferroni contrasts",
               "comparisons": {}}
    if not converged:
        ranking["reason"] = "EM did not reach its likelihood tolerance"
        return ranking
    if min(s["confident_days"] for s in states) < settings["min_state_days"]:
        ranking["reason"] = "At least one state has too few confident training days"
        return ranking
    ordered = sorted(states, key=lambda s: s["mean_trailing_volatility"])
    means = [s["mean_trailing_volatility"] for s in ordered]
    if np.isclose(means[:-1], means[1:], rtol=1e-12, atol=0).any():
        ranking["reason"] = "Training volatility means are tied to numerical precision"
        return ranking
    rank = dict(zip(DEFAULT_RISK_WEIGHTS, [s["state"] for s in ordered]))
    ranking["state_by_rank"] = rank

    # Indicator coefficients equal the confident-day means. Keep zero-indicator days
    # in chronological order for HAC covariance across overlapping volatility windows.
    confident = (train_prob >= settings["state_confidence"]).astype(float)
    lags = min(settings["volatility_window"] - 1, len(train_volatility) - 1)
    fit = OLS(train_volatility, confident).fit(cov_type="HAC", cov_kwds={"maxlags": lags}, use_t=False)
    ranking["hac_lags"] = lags
    weak = []
    for i, (lower, upper) in enumerate((("low", "medium"), ("medium", "high"))):
        contrast = np.eye(3)[rank[upper]] - np.eye(3)[rank[lower]]
        # Account for all three possible pairwise comparisons before sorting the states.
        lo, hi = fit.t_test(contrast).conf_int(alpha=0.05 / 3)[0]
        gap_ok = means[i + 1] > settings["volatility_ratio"] * means[i]
        comparison = f"{lower}/{upper}"
        interval = [float(lo), float(hi)] if np.isfinite([lo, hi]).all() else None
        ranking["comparisons"][comparison] = {"difference_ci": interval, "passes_volatility_ratio": bool(gap_ok)}
        if interval is None or lo <= 0:
            weak.append(f"{comparison} has no statistically resolved difference")
        if not gap_ok:
            weak.append(f"{comparison} fails the configured volatility ratio")
    ranking["status"] = "provisional" if weak else "separated"
    ranking["reason"] = ", ".join(weak) if weak else "Both adjacent training contrasts pass the interval and ratio checks"
    return ranking


def risk_multiplier(probabilities, ranking):
    mapping = ranking["state_by_rank"]
    if not mapping:
        return np.full(len(probabilities), np.nan)
    return probabilities[:, list(mapping.values())] @ [ranking["weights"][rank] for rank in mapping]


def fit_regimes(features: pd.DataFrame, spread: pd.Series, mean: pd.Series,
                train_end: pd.Timestamp, settings: dict) -> tuple[pd.DataFrame, dict]:
    complete = features.dropna()
    train, evaluation = complete.loc[:train_end], complete.loc[complete.index > train_end]
    if len(train) < 60 or train.nunique().min() < 2:
        raise ValueError("HMM requires at least 60 complete training rows and variation in both features")
    if evaluation.empty:
        raise ValueError("No evaluation features")
    scaler = StandardScaler().fit(train)
    x = scaler.transform(train)
    model = GaussianHMM(n_components=3, covariance_type="diag", random_state=settings["seed"],
                        n_iter=settings["hmm_iterations"], tol=settings["hmm_tolerance"],
                        transmat_prior=1.01, implementation="log").fit(x)
    history = list(map(float, model.monitor_.history))
    gain = history[-1] - history[-2] if len(history) >= 2 else None
    converged = gain is not None and -1e-8 <= gain < model.tol
    train_prob = filtered_probabilities(model, x)
    states, labels, reason = _characterize(train_prob, train, spread, mean, settings, converged)
    ranking = volatility_ranking(states, train_prob, train.volatility, settings, converged)
    test_prob = filtered_probabilities(model, scaler.transform(evaluation), train_prob[-1])
    output = pd.DataFrame(test_prob, columns=[f"hmm_p_state_{i}" for i in range(3)], index=evaluation.index)
    for label in ("favorable", "trending", "unstable"):
        output[f"hmm_p_{label}"] = test_prob[:, labels[label]] if label in labels else np.nan
    output["hmm_risk_multiplier"] = risk_multiplier(test_prob, ranking)
    meta = {
        "training_observations": len(train), "features": list(train.columns),
        "scaler_mean": scaler.mean_.tolist(), "scaler_scale": scaler.scale_.tolist(),
        "iterations": model.monitor_.iter, "converged_to_tolerance": converged,
        "hit_iteration_limit": model.monitor_.iter == model.n_iter, "last_gain": gain,
        "log_likelihood_history": history, "startprob": model.startprob_.tolist(),
        "transmat": model.transmat_.tolist(), "means": model.means_.tolist(),
        "diagonal_variances": np.diagonal(model.covars_, axis1=1, axis2=2).tolist(),
        "last_training_posterior": train_prob[-1].tolist(),
        "state_diagnostics": states, "labels": labels, "classification": reason, "risk_sizing": ranking,
    }
    return output, meta
