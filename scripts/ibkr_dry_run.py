"""Read-only close-time target preview. From repo root: .venv/bin/python -m scripts.ibkr_dry_run"""
import argparse
import json
import math
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pandas_market_calendars as calendars
import yaml

from backtest.candidates import CALENDARS, PAIRS, SOURCE, WALK
from backtest.prepare_futures import ACTIVE_MONTHS
from backtest.reversal import reversal_direction
from backtest.run_futures_backtest import CAPITAL, TICK
from scripts.ibkr_checks import observation, print_monitor, validate_quote
from src.data import align_pair, load_prices
from src.spreads import linked_spread, rolling_zscore

ROOT = Path(__file__).resolve().parents[1]
MONTH_CODES = "FGHJKMNQUVXZ"


def active_months():
    return {root: [f"{i:02}" for i, code in enumerate(MONTH_CODES, 1) if code in active]
              for root, active in ACTIVE_MONTHS.items()}


def collect(legs):
    months = active_months()
    result = subprocess.run(
        [ROOT / ".venv/ibkr/bin/python", ROOT / "scripts/ibkr_dry_data.py"],
        input=json.dumps({"legs": legs, "months": months}, default=str),
        text=True, stdout=subprocess.PIPE, check=True, timeout=60,
    )
    return json.loads(result.stdout)


def validate_specs(q, leg):
    root = leg["symbol"]
    # IBKR grain multiplier is bushels. Native grain prices are cents/bushel.
    magnifier = q["magnifier"]
    if magnifier != (1 if root == "HO" else 100):
        raise ValueError(f"{root}: unexpected price magnifier {magnifier}")
    cash = float(q["multiplier"]) / magnifier
    tick = q["tick"] * magnifier
    if (q["symbol"] != root or int(q["conId"]) <= 0 or cash != leg["multiplier"]
            or not math.isclose(tick, TICK[root])
            or not math.isclose(tick * cash, 4.20 if root == "HO" else 12.50)):
        raise ValueError(f"{root}: inconsistent IBKR multiplier/tick {q['multiplier']}/{q['tick']}")


def completed_history(path, legs, meta, selected, end, *, scheduled=False):
    prices = load_prices(path, legs)
    prices = prices[prices.date.between(meta["training_first"], end)].copy()
    if prices.empty or prices.date.min() > pd.Timestamp(meta["evaluation_first"]) - pd.Timedelta(days=60):
        raise ValueError("insufficient training warm-up or evaluation history")
    for leg in legs:
        native = prices.loc[prices.symbol == leg["symbol"], "contract_multiplier"]
        if native.empty or native.ne(leg["multiplier"]).any():
            raise ValueError("historical native cash multiplier mismatch")
    tail = prices.date.max()
    if tail < end:
        additions = []
        if scheduled:
            midnight = end.tz_localize("UTC") + pd.Timedelta(days=1)
            sessions = calendars.get_calendar(CALENDARS[meta["pair"]]).schedule(end, end + pd.Timedelta(days=1))
            closes_before_midnight = sessions.loc[sessions.market_open < midnight, "market_close"]
            if closes_before_midnight.empty:
                raise ValueError(f"no scheduled market session for {end.date()}")
            cutoff = min(midnight, closes_before_midnight.max())
        for q, leg in zip(selected, legs):
            if not q:
                raise ValueError(f"{leg['symbol']}: verified contract history unavailable after {tail.date()}")
            key = f"{q['local']}@{q['expiry']}"
            previous = prices[(prices.date == tail) & (prices.contract == key)]
            if not q.get("history_complete") or previous.empty:
                raise ValueError(f"{key}: historical TRADES or archive overlap unavailable after {tail.date()}")
            times = pd.to_datetime([int(t) for t in q["bars"]], unit="s", utc=True)
            bars = pd.Series(list(q["bars"].values()), index=times).sort_index()
            if bars.empty or not np.isfinite(bars).all() or (times.minute % 30 != 0).any():
                raise ValueError(f"{key}: missing or invalid UTC intraday trade bars")
            if scheduled and not ((times < cutoff) & (times >= cutoff - pd.Timedelta(minutes=30))).any():
                raise ValueError(f"{key}: missing final 30-minute trade bar through {cutoff}")
            closes = bars.groupby(bars.index.tz_localize(None).normalize()).last()
            if not math.isclose(closes.get(tail, np.nan), previous.close.iloc[0], abs_tol=1e-8):
                raise ValueError(f"{key}: TWS and archive closing trades disagree or lack overlap on {tail.date()}")
            for date, close in closes.items():
                if tail < date <= end and date.weekday() < 5:
                    additions.append(dict(date=date, symbol=q["symbol"], contract=key, close=close,
                                          contract_expiry=pd.Timestamp(q["expiry"])))
        prices = pd.concat([prices, pd.DataFrame(additions)], ignore_index=True)
    # Session labels can differ from UTC bar dates (especially for overnight HO).
    # Check all weekday UTC intervals touched by scheduled trading after the archive.
    start = pd.Timestamp(meta["evaluation_last"]) + pd.Timedelta(days=1)
    if start <= end:
        calendar = calendars.get_calendar(CALENDARS[meta["pair"]])
        schedule = calendar.schedule(start, end + pd.Timedelta(days=4))
        observed = set(prices.date)
        for day in pd.bdate_range(start, end, tz="UTC"):
            active = (schedule.market_open < day + pd.Timedelta(days=1)) & (schedule.market_close > day)
            if active.any() and day.tz_localize(None) not in observed:
                raise ValueError(f"missing completed UTC bar on {day.date()}")
    return align_pair(prices, legs)


def preview(pair, config, quotes, history, now, *, decision=None, verified_account=None, signal_only=False, scheduled_date=None):
    end = (pd.Timestamp(now).tz_convert("UTC").normalize().tz_localize(None) - pd.Timedelta(days=1))
    end -= pd.Timedelta(days=max(0, end.weekday()-4))
    if scheduled_date and (scheduled_date != str(end.date()) or
                           calendars.get_calendar(CALENDARS[pair]).valid_days(end, end).empty):
        raise ValueError(f"{scheduled_date} is not the current completed trading day for {pair}")
    meta = json.loads((ROOT / WALK / pair / str(end.year) / "model_metadata.json").read_text())
    aliases = [config["pairs"][pair][k] for k in ("leg_a", "leg_b")]
    legs = [meta["legs"][a] for a in aliases]
    if meta["pair_config"] != config["pairs"][pair] or meta["training_last"] >= meta["evaluation_first"]:
        raise ValueError("annual hedge metadata/configuration mismatch")
    decision = {} if decision is None else decision
    issues = decision["execution_blocks"] = []
    decision["action"] = "blocked"
    selected, stamps = [], []
    for alias, leg in zip(aliases, legs):
        if any(leg[k] != config["legs"][alias][k] for k in ("symbol","rank","roll_days","price_factor","multiplier")):
            raise ValueError(f"{alias}: configured contract or price convention differs from fitted hedge")
        q = quotes.get(alias)
        try:
            if not q:
                raise ValueError("contract discovery unavailable")
            validate_specs(q, leg)
        except (ValueError, KeyError) as exc:
            issues.append(f"{alias}: {exc}")
            selected.append(None)
            continue
        selected.append(q)
        if signal_only:
            continue
        try:
            stamps.extend(validate_quote(q, now.timestamp(), verified_account=verified_account))
        except ValueError as exc:
            issues.append(f"{alias}: {exc}")
    if all(selected):
        if selected[0].get("mode") != selected[1].get("mode"):
            issues.append("leg feeds differ")
        if selected[0]["conId"] == selected[1]["conId"]:
            issues.append("both legs resolved to the same conId")
            selected = [None, None]  # Only independently complete local history can be used.
    if stamps and max(stamps) - min(stamps) > 60:
        issues.append("observation timestamps exceed 60s skew")
    beta = float(meta["spread"]["hedge_ratio"])
    if not math.isfinite(beta) or beta <= 0 or (pair == "HO_HO2" and beta != 1):
        raise ValueError(f"invalid opposite-leg hedge {beta}")
    bars = completed_history(history / pair / "leg_prices.csv", legs, meta, selected, end,
                             scheduled=bool(scheduled_date))
    if scheduled_date and (bars.empty or bars.index[-1] != end or
                           not np.isfinite(bars.iloc[-1][["close_a", "close_b"]].to_numpy(dtype=float)).all()):
        raise ValueError(f"missing completed leg closes for scheduled bar {scheduled_date}")
    end = bars.index[-1]
    a, b = legs
    sig = linked_spread(bars, a["price_factor"], b["price_factor"], beta)
    sig["z_score"], _ = rolling_zscore(sig.spread, meta["settings"]["z_window"])
    sig = sig.join(bars[["contract_a","contract_b"]]).loc[meta["evaluation_first"]:]
    if sig.empty or not np.isfinite(sig.z_score).all():
        raise ValueError("insufficient completed closes for rolling z-score and reversal state")
    archived = pd.read_csv(ROOT / WALK / pair / str(end.year) / "signals.csv",
                           index_col="date", parse_dates=["date"], usecols=["date", "z_score"])
    benchmark = archived.loc[:end]
    replay = sig.z_score.reindex(benchmark.index)
    if benchmark.empty or not np.allclose(replay, benchmark.z_score, atol=1e-7, rtol=1e-7):
        raise ValueError("historical replay differs from archived annual z-scores")
    print(f"{pair} history: {len(sig)} completed evaluation bars through {end.date()}, "
          f"roll-linked spread={sig.spread.iloc[-1]:.6f}, z={sig.z_score.iloc[-1]:.4f}, hedge={beta:.6f}")
    changes = pd.DataFrame({side: (bars["close_"+side] - bars["previous_"+side]) * leg["multiplier"]
                            for side, leg in zip(("a", "b"), legs)})
    contracts = [str(bars.iloc[-1]["contract_"+side]) for side in ("a", "b")]
    decision.update(bar=str(end.date()), known_at=str((end + pd.Timedelta(days=1)).tz_localize("UTC")),
                    historical_contracts=contracts, z=float(sig.z_score.iloc[-1]), beta=beta,
                    covariance=changes.tail(20).cov(min_periods=20).to_numpy().tolist())
    for contract, q in zip(contracts, selected):
        if q and contract != f"{q['local']}@{q['expiry']}":
            issues.append("selected contract changed since the completed close (roll guard)")

    direction, entries, events = reversal_direction(sig, confirm_before_exit=True)
    sessions = calendars.get_calendar(CALENDARS[pair]).valid_days(f"{end.year}-12-20", f"{end.year}-12-31")
    side = int(direction.iloc[-1])
    action = "flat"
    if end >= sessions[-2].tz_localize(None):
        state, reason = "NO SIGNAL", "annual year-end flat target"
    elif side:
        at = sig.index[np.flatnonzero(entries)[-1]]
        state = "CONFIRMED ENTRY" if entries[-1] else "OPEN MODEL POSITION"
        action = "enter" if entries[-1] else "hold"
        reason = f"{'long' if side > 0 else 'short'} spread, confirmed {at.date()}"
        decision.update(side=side, confirmed_on=str(at.date()))
        ratio = -beta * b["price_factor"]/a["price_factor"] * a["multiplier"]/b["multiplier"]
        value = bars.at[at,"close_a"]*a["multiplier"] + abs(ratio)*bars.at[at,"close_b"]*b["multiplier"]
        if not math.isfinite(value) or value <= 0:
            issues.append("invalid two-leg gross notional")
        else:
            n = side * CAPITAL/value
            lots = round(n), round(ratio*n)
            decision["research_lots"] = lots
            if lots[0]*lots[1] >= 0 or (pair == "HO_HO2" and sum(lots) != 0):
                issues.append(f"infeasible whole-contract hedge {lots}")
    elif not events.empty and pd.isna(events.iloc[-1].resolved):
        event = events.iloc[-1]
        state = "PENDING ENTRY"
        reason = (f"{'long' if event.side > 0 else 'short'} spread candidate from {event.candidate.date()}, "
                  f"{int(event.wait_closes)} subsequent closes; awaiting two-close confirmation")
    else:
        state, reason = "NO SIGNAL", "flat model target"
        if sig.roll.iloc[-1]:
            reason = "roll reset"
        elif len(direction) > 1 and direction.iloc[-2]:
            reason = "exit boundary reached"
    if action == "flat" and len(direction) > 1 and direction.iloc[-2] and sig.index[-2] < sessions[-2].tz_localize(None):
        action = "exit"
    decision.update(state=state, signal_reason=reason, action="blocked" if issues else action)
    return f"{state} — {reason}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, default=ROOT/SOURCE,
                        help="directory containing native UTC leg_prices.csv under each pair")
    args = parser.parse_args()
    config = yaml.safe_load((ROOT/"config/pairs.yaml").read_text())
    try:
        quotes = collect(config["legs"])
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        print(f"TWS collector unavailable: {exc}")
        quotes = {}
    now = datetime.now(timezone.utc)
    log = ROOT / "results/ibkr_demo/monitor.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    failed = False
    with log.open("a") as stream:
        for pair in PAIRS:
            record = {}
            aliases = [config["pairs"][pair][k] for k in ("leg_a", "leg_b")]
            legs = [observation(alias, quotes.get(alias, {})) for alias in aliases]
            try:
                preview(pair, config, quotes, args.history, now, decision=record)
            except (ValueError, OSError, KeyError) as exc:
                record.update(state="DATA UNAVAILABLE", signal_reason=str(exc), action="blocked")
                record.setdefault("execution_blocks", []).append(str(exc))
                failed = True
            record.pop("covariance", None)
            print_monitor(pair, record, legs)
            stream.write(json.dumps(dict(time=now.isoformat(), pair=pair, contracts=legs, **record),
                                    allow_nan=False) + "\n")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
