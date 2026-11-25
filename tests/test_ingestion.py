from hashlib import sha256
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from scripts.download_databento import acquire, prepare
from scripts.download_yahoo import completed_sessions, normalize_history, refresh_pair, update_symbol
from src.screening import screen_pair


def test_split_adjusted_research_and_as_traded_prices():
    dates = pd.bdate_range("2021-05-21", periods=3)
    data = pd.DataFrame({"Open": [40., 42., 44.], "High": [41., 43., 45.], "Low": [39., 41., 43.],
                         "Close": [40., 42., 44.], "Adj Close": [39., 41., 44.], "Volume": [100, 105, 110],
                         "Stock Splits": [0, 0.5, 0], "Dividends": [2., 0., 0.]}, index=dates)
    actual = normalize_history(data, "TEST", dates)
    np.testing.assert_allclose(actual.close, [20, 42, 44])
    np.testing.assert_allclose(actual.volume, [200, 105, 110])
    np.testing.assert_allclose(actual.dividends, [1, 0, 0])
    np.testing.assert_allclose(actual.research_close, 100 * data["Adj Close"] / 39)
    revised = data.assign(**{"Adj Close": data["Adj Close"] * 0.98})
    np.testing.assert_allclose(normalize_history(revised, "TEST", dates).research_close, actual.research_close)
    with pytest.raises(ValueError, match="Missing sessions"):
        normalize_history(data.iloc[1:], "TEST", dates)
    with pytest.raises(ValueError, match="Duplicate"):
        normalize_history(pd.concat([data, data.iloc[:1]]), "TEST", dates)
    with pytest.raises(ValueError, match="invalid"):
        normalize_history(data.assign(Close=np.nan), "TEST", dates)


def test_completed_sessions_respects_early_close_and_holiday():
    # Thanksgiving Thursday is closed and the Friday session ends at 18:00 UTC.
    assert completed_sessions(pd.Timestamp("2025-11-28T17:59Z"))[-1] == pd.Timestamp("2025-11-26")
    assert completed_sessions(pd.Timestamp("2025-11-28T18:01Z"))[-1] == pd.Timestamp("2025-11-28")


def test_incremental_history_bridges_gaps_dividends_and_split_vintages():
    dates = pd.bdate_range("2024-01-02", periods=6)
    # The cache predates a 2:1 split and a $1 distribution on the same session.
    close = np.array([48., 49., 50., 51., 50., 52.])
    vendor = pd.DataFrame({"Open": close, "High": close + 1, "Low": close - 1,
                           "Close": close, "Adj Close": close.copy(),
                           "Volume": 200., "Stock Splits": [0, 0, 0, 0, 2, 0],
                           "Dividends": [0, 0, 0, 0, 1, 0]}, index=dates)
    vendor.loc[dates[:4], "Adj Close"] *= 50 / 51
    original = vendor.iloc[:4].copy()
    original[["Open", "High", "Low", "Close"]] *= 2
    original["Adj Close"] = original.Close
    original["Volume"] /= 2
    cache = normalize_history(original, "A", dates[:4]).set_index("date").drop(dates[1])
    fetch = Mock(side_effect=lambda start, end, **kw: vendor.loc[
        (vendor.index >= pd.Timestamp(start)) & (vendor.index < pd.Timestamp(end))])
    updated = update_symbol(cache, "A", dates, fetch)
    assert [(c.kwargs["start"], c.kwargs["end"]) for c in fetch.call_args_list] == [
        ("2024-01-03", "2024-01-04"), ("2024-01-08", "2024-01-10")]
    expected = normalize_history(vendor, "A", dates).set_index("date")
    pd.testing.assert_frame_equal(updated, expected, check_names=False, check_freq=False)
    pd.testing.assert_frame_equal(update_symbol(updated, "A", dates, fetch), updated)
    assert fetch.call_count == 2


def test_pair_refresh_preserves_vintage_on_failure_and_archives_on_success(tmp_path, monkeypatch):
    dates = pd.bdate_range("2024-01-02", periods=2)
    raw = pd.DataFrame({"Open": 10., "High": 11., "Low": 9., "Close": 10., "Adj Close": 10.,
                        "Volume": 50., "Stock Splits": 0., "Dividends": 0.}, index=dates)
    path = tmp_path / "KO_PEP.csv"
    fetch = Mock(side_effect=[raw.iloc[:1], raw.iloc[:1], raw.iloc[1:], OSError("vendor unavailable"),
                              raw.iloc[1:], raw.iloc[1:]])
    monkeypatch.setattr("scripts.download_yahoo.yf.Ticker", lambda _: Mock(history=fetch))
    monkeypatch.setattr("scripts.download_yahoo.yf.set_tz_cache_location", lambda _: None)
    refresh_pair(path, dates[:1])
    previous = path.read_bytes()
    with pytest.raises(OSError, match="unavailable"):
        refresh_pair(path, dates)
    assert path.read_bytes() == previous
    refresh_pair(path, dates)
    archive = tmp_path / "archive" / sha256(previous).hexdigest() / path.name
    assert archive.read_bytes() == previous
    assert len(pd.read_csv(path)) == 4
    refresh_pair(path, dates)
    assert fetch.call_count == 6


def test_futures_estimate_and_consent_precede_all_paid_requests(tmp_path):
    request = dict(start="2025-01-01", end="2025-02-01", dataset="GLBX.MDP3", symbols=["GC.FUT"], stype_in="parent")
    api = Mock()
    api.metadata.get_cost.return_value = 0.12
    assert not acquire(api, request, tmp_path, False)
    assert not acquire(api, request, tmp_path, True, lambda _: "no")
    api.metadata.get_cost.side_effect = [0.12, np.nan]
    with pytest.raises(ValueError, match="estimate unavailable"):
        acquire(api, request, tmp_path, True, lambda _: "DOWNLOAD")
    api.timeseries.get_range.assert_not_called()
    api.metadata.get_cost.side_effect = None
    api.metadata.get_cost.reset_mock()
    api.timeseries.get_range.side_effect = lambda path, **kwargs: path.write_bytes(b"fixture")
    assert acquire(api, request, tmp_path, True, lambda _: "DOWNLOAD")
    for quote, transfer in zip(api.metadata.get_cost.call_args_list, api.timeseries.get_range.call_args_list):
        assert quote.kwargs == {k: v for k, v in transfer.kwargs.items() if k != "path"}
    assert acquire(api, request, tmp_path, True, lambda _: pytest.fail("unexpected prompt"))
    assert api.timeseries.get_range.call_count == 2


def test_expiry_definitions_roll_audit_and_units(tmp_path, config):
    ids = [21, 22, 23, 24]
    definitions = pd.DataFrame({
        "instrument_id": ids, "raw_symbol": ["GCG5", "GCH5", "GCJ5", "GCG5-GCH5"],
        "instrument_class": ["F", "F", "F", "S"], "currency": "USD", "min_price_increment": .1,
        "unit_of_measure_qty": 100., "expiration": pd.to_datetime(["2025-02-26", "2025-03-27",
                                                                    "2025-04-28", "2025-02-26"], utc=True),
    }, index=pd.DatetimeIndex(["2025-01-20T00:00Z"] * 4))
    dates = pd.DatetimeIndex(["2025-01-21T00:00Z", "2025-01-22T00:00Z"]).repeat(4)
    bars = pd.DataFrame({"instrument_id": ids * 2, "open": 98, "close": 99,
                         "high": 101, "low": 96, "volume": 10}, index=dates)
    prepare(tmp_path, definitions, bars, config, "GC_GC2")
    prices = pd.read_csv(tmp_path / "prices.csv")
    assert set(prices.instrument_id) == {21, 22, 23}
    assert prices.contract_multiplier.eq(100).all()
    roll = pd.read_csv(tmp_path / "rolls.csv")
    assert roll[["date", "previous_contract_a", "contract_a", "contract_b"]].values.tolist() == [
        ["2025-01-22", "GCG5@2025-02-26", "GCH5@2025-03-27", "GCJ5@2025-04-28"]]
    with pytest.raises(ValueError, match="quote units"):
        prepare(tmp_path, definitions.assign(min_price_increment=10), bars, config, "GC_GC2")


def test_half_life_and_economic_spread_screen():
    legs = pd.DataFrame({"close_a": [10., 13., 14., 16.], "close_b": [8., 9., 10., 11.]})
    spread = legs.close_a - legs.close_b
    fit = {"method": "unit", "hedge_ratio": 1, "training_adf": {"pvalue": .15}}
    summary = screen_pair(legs, spread, fit, {"phi": .5})
    assert summary["half_life_sessions"] == 1
    assert summary["engle_granger_p"] is None
    assert summary["first_half_mean"] == 3 and summary["second_half_mean"] == 4.5
    for phi in (-0.5, 0., 1., 1.1):
        assert screen_pair(legs, spread, fit, {"phi": phi})["half_life_sessions"] is None
