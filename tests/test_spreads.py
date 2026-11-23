import numpy as np
import pandas as pd
import pytest

from src.data import align_pair, load_prices
from src.spreads import build_spread, rolling_zscore
from tests.make_fixture import synthetic_chain


def test_unit_conversion_before_subtraction():
    dates = pd.bdate_range("2025-01-01", periods=60)
    rng = np.random.default_rng(42)
    aligned = pd.DataFrame({"close_a": rng.normal(75, 1, len(dates)),
                            "close_b": rng.normal(2, 0.05, len(dates)),
                            "roll_a": False, "roll_b": False}, index=dates)
    aligned["previous_a"] = aligned.close_a.shift()
    aligned["previous_b"] = aligned.close_b.shift()
    legs = [{"model_unit": "USD/bbl", "price_factor": factor} for factor in (1, 42)]
    pair = {"method": "unit", "hedge_ratio": 1}
    frame, _ = build_spread(aligned, legs, pair, dates[39])
    np.testing.assert_allclose(frame.spread, aligned.close_a - 42 * aligned.close_b)
    legs[1]["model_unit"] = "USD/gal"
    with pytest.raises(ValueError, match="model_unit"):
        build_spread(aligned, legs, pair, dates[39])


def test_calendar_ranks_roll_link_and_missing_quote(config, tmp_path):
    data = synthetic_chain()
    legs = [config["legs"][key] for key in ("GC", "GC2")]
    path = tmp_path / "chain.csv"
    data.to_csv(path, index=False)
    quotes = load_prices(path, legs)
    aligned = align_pair(quotes, legs)
    frame, _ = build_spread(aligned, legs, config["pairs"]["GC_GC2"], pd.Timestamp("2025-06-30"))
    assert tuple(aligned.iloc[0][["contract_a", "contract_b"]]) == ("SYN-GC-202411", "SYN-GC-202412")
    date = frame.index[frame["roll"]][0]
    i = frame.index.get_loc(date)
    old_date = frame.index[i - 1]
    new_a, new_b = aligned.loc[date, ["contract_a", "contract_b"]]
    close = quotes.set_index(["date", "contract"]).close
    expected = (close[date, new_a] - close[old_date, new_a]) - (close[date, new_b] - close[old_date, new_b])
    assert frame.spread.diff()[date] == pytest.approx(expected)
    assert frame.raw_spread.diff()[date] != pytest.approx(expected)
    without_overlap = quotes.loc[~((quotes.date == old_date) & (quotes.contract == new_b))]
    with pytest.raises(ValueError, match="overlap"):
        align_pair(without_overlap, legs)
    without_selected = quotes.loc[~((quotes.date == date) & (quotes.contract == new_a))]
    with pytest.raises(ValueError, match="Missing aligned"):
        align_pair(without_selected, legs)


def test_date_alignment_duplicate_and_invalid_price(config, tmp_path):
    legs = [config["legs"][name] for name in ("GLD", "IAU")]
    path = tmp_path / "two.csv"
    rows = pd.DataFrame({"date": ["2025-01-02", "2025-01-02", "2025-01-03"],
                         "symbol": ["GLD", "IAU", "GLD"], "close": [200., 50., 201.]})
    rows.to_csv(path, index=False)
    with pytest.raises(ValueError, match="Missing aligned IAU quote on 2025-01-03"):
        align_pair(load_prices(path, legs), legs)
    pd.concat([rows, rows.iloc[:1]]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="Duplicate"):
        load_prices(path, legs)
    for invalid in (np.nan, np.inf, -1.0):
        rows.loc[0, "close"] = invalid
        rows.to_csv(path, index=False)
        with pytest.raises(ValueError, match="Invalid close"):
            load_prices(path, legs)


def test_trailing_zscore_uses_only_observed_closes():
    spread = pd.Series([1., 1., 1., 4., 5., 6.])
    z, mean = rolling_zscore(spread, 3)
    assert z.iloc[:3].isna().all()
    assert mean[3] == 2
    assert z[3] == pytest.approx((4 - 2) / np.std([1, 1, 4], ddof=1))
    spread.iloc[4:] = 100
    pd.testing.assert_series_equal(rolling_zscore(spread, 3)[0][:4], z[:4])


def test_price_export_preserves_contracts_multipliers_and_research_identity(config, tmp_path):
    path = tmp_path / "synthetic.csv"
    legs = [config["legs"]["GC"], {**config["legs"]["GLD"], "kind": "continuous", "symbol": "GC_INDEX"}]
    pd.DataFrame([
        {"date": "2024-10-01", "symbol": "GC", "contract_expiry": "2024-11-26",
         "close": 2100., "open": 2098., "contract_multiplier": 50},
        {"date": "2024-10-01", "symbol": "GC_INDEX", "close": 2110., "volume": 30},
    ]).to_csv(path, index=False)
    quotes = load_prices(path, legs)
    actual, research = quotes.iloc[0], quotes.iloc[1]
    assert (actual.contract, actual.contract_multiplier, actual.open) == ("GC@2024-11-26", 50, 2098)
    assert pd.isna(research.contract) and pd.isna(research.contract_expiry)
    assert research.volume == 30 and pd.isna(research.open)
    aligned = align_pair(quotes, legs)
    assert aligned.contract_b.isna().all()
