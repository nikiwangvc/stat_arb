import json

import numpy as np
import pandas as pd
import pytest
from hmmlearn.hmm import GaussianHMM

from scripts.run_pipeline import run_pipeline
from src.hmm_model import _characterize, filtered_probabilities, risk_multiplier, volatility_ranking
from src.signals import generate_signals


def test_positions_gates_crossings_and_roll(config):
    z = [2, 2.1, 1.1, -2.3, -2.1, -1.2, -0.1, 2.5, 2.4, 2.5, np.nan]
    forecast = [0, 2.2, 0, 0, 0, 0, 0, -4, 0, 0, np.nan]
    p = [1, .9, 0, .9, .7, .1, .1, np.nan, .8, .9, np.nan]
    roll = [False] * len(z)
    roll[8] = True
    frame = pd.DataFrame({"z_score": z, "spread": z, "rolling_mean": 0., "ar_pred_next_spread": forecast,
                          "hmm_p_favorable": p, "hmm_risk_multiplier": [1, .4, .8, .3, .7, .5, .1, .2, 1, .6, 1],
                          "roll": roll})
    result = generate_signals(frame, config["settings"])
    assert result.signal_baseline.tolist() == [0, -1, -1, 0, 1, 1, 0, -1, 0, -1, 0]
    assert result.signal_ar.tolist() == [0, 0, 0, 1, 1, 1, 0, 0, 0, -1, 0]
    np.testing.assert_array_equal(result.signal_hmm, result.signal_baseline)
    np.testing.assert_array_equal(result.signal_combined, result.signal_ar)
    np.testing.assert_allclose(result.target_weight_hmm, result.signal_baseline * frame.hmm_risk_multiplier)
    np.testing.assert_allclose(result.target_weight_combined, result.signal_ar * frame.hmm_risk_multiplier)


def test_zero_or_missing_risk_requires_a_new_entry_before_reopening(config):
    z = [-1., -2.5, -1.4, -1.3, -2.3, -1.5, -1., -0.1]
    frame = pd.DataFrame({"z_score": z, "spread": z, "rolling_mean": 0., "ar_pred_next_spread": 0.,
                          "hmm_p_favorable": np.nan, "roll": False,
                          "hmm_risk_multiplier": [1., .8, 0., .6, .4, np.nan, 1., 1.]})
    result = generate_signals(frame, config["settings"])
    assert result.signal_baseline.tolist() == [0, 1, 1, 1, 1, 1, 1, 0]
    for col in ("target_weight_hmm", "target_weight_combined"):
        np.testing.assert_allclose(result[col], [0, .8, 0, 0, .4, 0, 0, 0])
    legacy = generate_signals(frame.drop(columns="hmm_risk_multiplier"), config["settings"])
    assert legacy[["target_weight_hmm", "target_weight_combined"]].eq(0).all().all()


def test_forward_filter_matches_public_prefix_endpoints_and_chunked_updates():
    model = GaussianHMM(n_components=3, covariance_type="diag")
    model.startprob_ = np.array([.8, .15, .05])
    model.transmat_ = np.array([[.8, .1, .1], [.1, .65, .25], [.2, .1, .7]])
    model.means_ = np.array([[0, 1], [1, -1], [2, 2.]])
    model.covars_ = np.array([[1, 2], [.5, .9], [1.5, .7]])
    x = np.random.default_rng(14).normal(size=(28, 2))
    expected = np.array([model.predict_proba(x[:i])[-1] for i in range(1, len(x) + 1)])
    actual = filtered_probabilities(model, x)
    assert np.all(actual >= 0)
    np.testing.assert_allclose(actual.sum(axis=1), 1, rtol=0, atol=1e-14)
    np.testing.assert_allclose(actual, expected, atol=1e-12)
    np.testing.assert_allclose(filtered_probabilities(model, x[12:], actual[11]), expected[12:], atol=1e-12)
    assert not np.allclose(actual[:-1], model.predict_proba(x)[:-1])


def test_labels_follow_training_behavior_and_can_abstain(config):
    settings = config["settings"]
    n = 40
    level = pd.Series(np.r_[np.arange(n, 0, -1), np.arange(1, n + 1), np.ones(n)])
    mean = pd.Series(0., index=level.index)
    features = pd.DataFrame({"change": level.diff(), "volatility": np.repeat([1., 1.1, 3.], n)})
    # Oscillations in the volatile segment provide classifiable next-day outcomes.
    level.iloc[2 * n:] = np.tile([1., 4.], n // 2)
    features["change"] = level.diff()
    probs = np.eye(3)[np.repeat([2, 0, 1], n)]
    _, labels, _ = _characterize(probs, features, level, mean, settings, True)
    assert labels == {"favorable": 2, "trending": 0, "unstable": 1}
    features["volatility"] = 1.
    assert _characterize(probs, features, level, mean, settings, True)[1] == {}


def test_volatility_ranking_and_configurable_probability_weighting(config):
    settings = config["settings"]
    state_ids = np.repeat([2, 0, 1], 60)
    probs = np.eye(3)[state_ids]
    noise = np.tile(np.linspace(-0.2, 0.2, 60), 3)
    volatility = np.choose(state_ids, [1.0, 2.0, 0.5]) + noise
    states = [{"state": i, "confident_days": 60, "mean_trailing_volatility": volatility[state_ids == i].mean()}
              for i in (1, 2, 0)]
    ranking = volatility_ranking(states, probs, volatility, settings, True)
    assert ranking["status"] == "separated"
    assert ranking["state_by_rank"] == {"low": 2, "medium": 0, "high": 1}
    posteriors = np.vstack([np.eye(3), [.2, .1, .7]])
    np.testing.assert_allclose(risk_multiplier(posteriors, ranking), [.5, 0, 1, .8])
    custom = dict(settings, hmm_risk_weights={"medium": .3, "high": .1, "low": .8})
    ranking = volatility_ranking(states, probs, volatility, custom, True)
    np.testing.assert_allclose(risk_multiplier(posteriors, ranking), [.3, .1, .8, .63])
    with pytest.raises(ValueError, match="hmm_risk_weights"):
        volatility_ranking(states, probs, volatility, dict(settings, hmm_risk_weights={"low": -1}), True)

    volatility[state_ids == 0] -= .49
    states[-1]["mean_trailing_volatility"] = volatility[state_ids == 0].mean()
    weak = volatility_ranking(states, probs, volatility, settings, True)
    assert weak["status"] == "provisional"
    assert weak["comparisons"]["low/medium"]["difference_ci"][0] < 0
    assert weak["state_by_rank"] == ranking["state_by_rank"]
    assert volatility_ranking(states, probs, volatility, settings, False)["status"] == "unavailable"
    sparse = dict(settings, min_state_days=61)
    assert volatility_ranking(states, probs, volatility, sparse, True)["status"] == "unavailable"
    states[-1]["mean_trailing_volatility"] = states[1]["mean_trailing_volatility"]
    unavailable = volatility_ranking(states, probs, volatility, settings, True)
    assert unavailable["status"] == "unavailable" and not unavailable["state_by_rank"]
    assert np.isnan(risk_multiplier(posteriors, unavailable)).all()


def test_future_price_shock_leaves_fits_filtered_probabilities_and_earlier_targets_intact(config_path, tmp_path):
    rng = np.random.default_rng(123)
    n_train = 400
    dates = pd.bdate_range("2024-01-02", periods=n_train + 100)
    shock_start = dates[n_train + 65]
    x = 45 + rng.normal(0, .3, len(dates)).cumsum()
    noise = rng.normal(size=len(x)) * np.tile(np.repeat([.2, .8, 1.8, .6, .3], 50), 2)
    y = 8 + 3 * x + noise
    y[n_train + 16] += 8
    y[n_train + 30] -= 8
    prices = pd.concat([pd.DataFrame({"date": dates, "symbol": symbol, "close": close})
                        for symbol, close in (("GLD", y), ("IAU", x))])
    path, out = tmp_path / "synthetic_etfs.csv", tmp_path / "out"
    prices.to_csv(path, index=False)
    cutoff = str(dates[n_train - 1].date())
    meta = run_pipeline(path, config_path, "GLD_IAU", cutoff, out)
    before = pd.read_csv(out / "signals.csv", parse_dates=["date"])
    assert before.date.min() == dates[n_train]
    assert set(before.signal_baseline) >= {-1, 1}
    assert before.hmm_risk_multiplier.nunique() > 1
    assert before.loc[before.date < shock_start, "target_weight_hmm"].abs().gt(0).any()
    assert np.isclose(meta["spread"]["hedge_ratio"], np.polyfit(x[:n_train], y[:n_train], 1)[0])
    assert (~before.contains_continuous).all()
    assert (before.contract_a == "GLD").all()
    prices.loc[(prices.symbol == "GLD") & (prices.date >= shock_start), "close"] += 12
    prices.to_csv(path, index=False)
    run_pipeline(path, config_path, "GLD_IAU", cutoff, out)
    after = pd.read_csv(out / "signals.csv", parse_dates=["date"])
    updated = json.loads((out / "model_metadata.json").read_text())
    for section in ("spread", "ar", "hmm", "screening"):
        assert updated[section] == meta[section]
    pd.testing.assert_frame_equal(after[after.date < shock_start], before[before.date < shock_start])
    assert not np.allclose(before.spread, after.spread)
    np.testing.assert_allclose(before.filter(regex=r"^hmm_p_state_").sum(axis=1), 1)

    # Identical research observations in different execution units preserve forecasts.
    prices["research_close"] = prices.close
    prices.loc[prices.symbol == "GLD", "close"] /= 2
    prices.to_csv(path, index=False)
    adjusted = run_pipeline(path, config_path, "GLD_IAU", cutoff, out)
    converted = pd.read_csv(out / "signals.csv")
    assert adjusted["model_price_column"] == "research_close"
    np.testing.assert_allclose(converted.hedge_ratio, after.hedge_ratio / 2)
    np.testing.assert_allclose(converted.ar_pred_next_spread, after.ar_pred_next_spread)
    executions = pd.read_csv(out / "leg_prices.csv")
    np.testing.assert_allclose(executions.loc[executions.symbol == "GLD", "close"], y / 2 +
                               np.where(dates >= shock_start, 6, 0))
