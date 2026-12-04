import pytest

from scripts.ibkr_dry_run import validate_quote, validate_specs


def live_quote():
    return dict(snapshot_complete=True, mode="live", bid_feed="live", ask_feed="live",
                last_feed="live", time_feed="live", bid=3., ask=3.01, last=3.,
                last_time=990, bbo=[995, 3., 3.01])


def test_quote_uses_exchange_timestamps():
    assert validate_quote(live_quote(), 1000) == [990, 995]


def test_demo_entry_budgets_and_grain_account_scope():
    from time import time
    from scripts.ibkr_demo_plan import plans

    stamp = int(time())
    def snapshot(bid, ask):
        return dict(live_quote(), bid=bid, ask=ask, last=bid, last_time=stamp,
                    bbo=[stamp, bid, ask])

    # December 3 sizing inputs. The planner has no broker connection.
    signal = dict(action="enter", side=1, beta=.582453811171546, research_lots=[151, -88],
                  covariance=[[191619.65460526, 121597.86184211], [121597.86184211, 448406.25]])
    data = dict(pair="ZW_ZS", verified_account="DUR408573", nav=1_000_093.23, funds=1_000_000.,
                signals={"ZW_ZS": signal}, quotes={"ZW": snapshot(588.75, 589.), "ZS": snapshot(1261.25, 1261.5)})
    grain = plans(data)["ZW_ZS"]
    assert grain["risk_usd"] == 1_000 and grain["lots"] == [2, -1]
    assert grain["cap_usd"] == pytest.approx(240_022.3752)
    for account in (None, "DU006", "DUR408573,U123"):
        assert plans(dict(data, verified_account=account))["ZW_ZS"]["action"] == "blocked"

    oil = dict(data, pair="HO_HO2", signals={"HO_HO2": dict(signal, beta=1., research_lots=[4, -4])},
               quotes={"HO": snapshot(3., 3.01), "HO2": snapshot(3., 3.01)})
    assert plans(oil)["HO_HO2"]["risk_usd"] == pytest.approx(.001 * .7 * data["nav"])


@pytest.mark.parametrize("change", [
    {"last_time": 800}, {"last_time": 1001}, {"bbo": None}, {"last_feed": "delayed"},
    {"last_time": None}, {"ask": None}, {"bbo": [995, 2.9, 3.01]}, {"snapshot_error": True},
])
def test_quote_rejects_unverified_input(change):
    with pytest.raises(ValueError):
        validate_quote(dict(live_quote(), **change), 1000)


def test_grain_cash_tick_uses_ibkr_price_magnifier():
    q = dict(symbol="ZW", conId=123, magnifier=100, multiplier="5000", tick=.0025)
    leg = dict(symbol="ZW", multiplier=50)
    validate_specs(q, leg)
    with pytest.raises(ValueError):
        validate_specs(dict(q, tick=.25), leg)


def test_completed_bar_reversal_states_survive_missing_and_delayed_quotes(tmp_path, monkeypatch):
    import json

    import pandas as pd

    from scripts import ibkr_dry_run as monitor

    dates = pd.bdate_range("2026-02-02", periods=25)
    spread = pd.Series(([0., 1., -1., 1.] * 5) + [-20., -19., -18., -17., 2.], index=dates)
    expiry = "2026-06-30"
    bars = pd.DataFrame(dict(close_a=100+spread, close_b=100., previous_a=100+spread.shift(),
                             previous_b=100., roll_a=False, roll_b=False,
                             contract_a="HON6@"+expiry, contract_b="HOQ6@2026-07-31"), index=dates)
    pair = "HO_HO2"
    leg = dict(symbol="HO", roll_days=7, price_factor=42, multiplier=42000)
    legs = {"HO": dict(leg, rank=1), "HO2": dict(leg, rank=2)}
    definition = dict(leg_a="HO", leg_b="HO2")
    config = dict(legs=legs, pairs={pair: definition})
    folder = tmp_path / pair / "2026"
    folder.mkdir(parents=True)
    meta = dict(legs=legs, pair_config=definition, evaluation_first=str(dates[10].date()),
                training_last=str(dates[9].date()), settings=dict(z_window=10), spread=dict(hedge_ratio=1.))
    (folder / "model_metadata.json").write_text(json.dumps(meta))
    z, _ = monitor.rolling_zscore(42*spread, 10)
    z.iloc[10:].rename("z_score").to_csv(folder / "signals.csv", index_label="date")
    monkeypatch.setattr(monitor, "WALK", tmp_path)
    monkeypatch.setattr(monitor, "completed_history", lambda path, legs, meta, selected, end, **kw: bars.loc[:end])
    for i, state in enumerate(["PENDING ENTRY", "PENDING ENTRY", "CONFIRMED ENTRY", "OPEN MODEL POSITION", "NO SIGNAL"]):
        now = (dates[20+i] + pd.Timedelta(days=1)).tz_localize("UTC")
        quotes = {alias: dict(live_quote(), local=local, expiry=exp, symbol="HO", conId=id_,
                              magnifier=1, multiplier=42000, tick=.0001, last_time=now.timestamp(),
                              bbo=[now.timestamp(), 3., 3.01])
                  for id_, (alias, local, exp) in enumerate([("HO","HON6",expiry),
                                                             ("HO2","HOQ6","2026-07-31")], 1)}
        live = {}
        monitor.preview(pair, config, quotes, tmp_path, now, decision=live)
        assert live["state"] == state and live["action"] != "blocked"
        quotes["HO"].update(mode="delayed", snapshot_complete=False)
        del quotes["HO2"]
        blocked = {}
        monitor.preview(pair, config, quotes, tmp_path, now, decision=blocked)
        assert blocked["state"] == state and blocked["z"] == live["z"]
        assert blocked["action"] == "blocked" and len(blocked["execution_blocks"]) == 2

    day = str(dates[-1].date())
    monitor.preview(pair, config, quotes, tmp_path, now, signal_only=True, scheduled_date=day)
    for invalid in (bars.iloc[:-1], bars.assign(close_a=float("nan")), bars.assign(close_b=float("nan"))):
        monkeypatch.setattr(monitor, "completed_history", lambda *args, **kwargs: invalid)
        with pytest.raises(ValueError, match="missing completed leg closes"):
            monitor.preview(pair, config, quotes, tmp_path, now, signal_only=True, scheduled_date=day)


@pytest.mark.parametrize("stale_leg", [0, 1])
def test_scheduled_history_requires_final_intraday_trade_on_each_leg(monkeypatch, stale_leg):
    import pandas as pd
    from scripts import ibkr_dry_run as monitor

    end = pd.Timestamp("2026-12-01")
    tail = end - pd.Timedelta(days=1)
    contracts = ["HOF7", "HOG7"]
    prices = pd.DataFrame([dict(date=tail, symbol="HO", contract=c + "@2027-01-01",
                                close=3., contract_multiplier=42000) for c in contracts])
    monkeypatch.setattr(monitor, "load_prices", lambda path, legs: prices)
    legs = [dict(symbol="HO", multiplier=42000)] * 2
    meta = dict(pair="HO_HO2", training_first=tail, evaluation_first=end + pd.Timedelta(days=65))
    selected = []
    for i, contract in enumerate(contracts):
        close_time = "21:30" if i == stale_leg else "23:30"
        times = ["2026-11-30 23:30", f"2026-12-01 {close_time}"]
        selected.append(dict(local=contract, expiry="2027-01-01", history_complete=True, symbol="HO",
                             bars={int(pd.Timestamp(t, tz="UTC").timestamp()): 3. for t in times}))
    with pytest.raises(ValueError, match=contracts[stale_leg] + ".*missing final 30-minute"):
        monitor.completed_history(None, legs, meta, selected, end, scheduled=True)


@pytest.mark.parametrize("pair", ["HO_HO2", "ZW_ZS"])
def test_scheduled_market_session_at_nine_pm_new_york(pair):
    from datetime import datetime
    from scripts.ibkr_demo_plan import session_open

    assert session_open(pair, datetime.fromisoformat("2026-12-01T21:00:00-05:00"))
    assert not session_open(pair, datetime.fromisoformat("2026-12-04T21:00:00-05:00"))


def test_delayed_grain_snapshot_keeps_valid_last_and_marks_invalid_sides_unavailable():
    from scripts.ibkr_checks import observation

    q = dict(live_quote(), mode="delayed", bid=-100, ask=-100, last=1273.25)
    result = observation("ZS", q)
    assert result["bid"] is None and result["ask"] is None
    assert result["last"] == 1273.25 and result["mode"] == "delayed" and not result["complete"]
