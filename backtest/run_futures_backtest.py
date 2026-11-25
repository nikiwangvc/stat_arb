"""Costed backtest of strategies A-D and exposure-matched controls for the futures pairs.

    python3 -m backtest.run_futures_backtest --pairs GC_GC2 GC_SI ZW_ZS CL_HO HO_HO2

Execution rules (fixed before looking at results)
  * Databento daily bars use UTC days, so a close for day t is known only at 00:00 UTC on t+1.
    Orders decided at close t fill at the CLOSE of the next observed session (conservative).
  * Positions are held in actual contract IDs (signals.csv contract_a / contract_b) and marked with
    those contracts' own prices from leg_prices.csv. The pipeline flattens on every roll, so a roll
    is a close of the old contracts and a fresh entry needs a new signal.
  * One full unit = gross notional equal to capital ($10m per pair):
    n_A = w*K / (P_A*m_A + |q_B|*P_B*m_B), q_B = -hedge_ratio*(f_B/f_A)*(m_A/m_B) contracts of B per A,
    rounded to whole contracts, recomputed only when the target weight changes.
  * Costs: $2.50 commission per contract per side plus 1 tick slippage per contract per side.
    No financing or margin model. Fixed capital, no compounding.
  * Exposure-matched controls use constants computed exactly as the repository does for the
    equity pairs: sum |HMM target| / sum |direction| over the validation period, frozen for the test.

翻译：期货配对的带成本回测。Databento 日线按 UTC 计日，所以第 t 天收盘后才知道信号，在下一个交易日收盘成交；
仓位按真实合约持有并用该合约自己的价格结算；换月时流水线会平仓；满仓 = 总名义金额等于资本（每对 1000 万美元）；
成本：每张合约每边 2.5 美元佣金 + 1 个最小跳动的滑点；对照组常数用验证期计算并在测试期冻结。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from backtest.run_backtest import DAYS

CAPITAL = 10_000_000.0
COMMISSION = 2.50
TICK = {"GC": 0.1, "SI": 0.005, "CL": 0.01, "HO": 0.0001, "ZW": 0.25, "ZS": 0.25}  # native quote units
STRATEGIES = {
    "A. Z-score": ("signal_baseline", None),
    "B. Z-score + AR(1)": ("signal_ar", None),
    "C. Z-score + HMM sizing": ("target_weight_hmm", None),
    "D. Z-score + AR(1) + HMM sizing": ("target_weight_combined", None),
    "C-control. Z-score x matched constant": ("signal_baseline", "target_weight_hmm"),
    "D-control. Z-score + AR(1) x matched constant": ("signal_ar", "target_weight_combined"),
}


def simulate(sig, prices, la, lb, weight):
    f_a, f_b, m_a, m_b, sym_a, sym_b = la["price_factor"], lb["price_factor"], la["multiplier"], lb["multiplier"], la["symbol"], lb["symbol"]
    tick_cost = {sym_a: TICK[sym_a] * m_a, sym_b: TICK[sym_b] * m_b}
    held = {}                        # contract -> (symbol, qty)
    last = {}                        # contract -> last close
    pending = None
    held_w = 0.0
    rows, trades, open_trade = [], [], None
    for t in sig.index:
        day = prices.get(t, {})
        pnl = 0.0
        # mark held contracts close-to-close
        for c, (s, q) in held.items():
            p = day.get(c, last.get(c))
            pnl += q * (p - last[c]) * (m_a if s == sym_a else m_b)
            last[c] = p
        if open_trade is not None:
            open_trade["pnl"] += pnl
        commission = slippage = traded = 0.0
        if pending is not None:
            target, tw = pending
            closing = open_trade is not None and (not target or np.sign(next(iter(target.values()))[1]) != open_trade["side"]
                                                  or set(target) != set(held))
            fillable = all(c in day for c in set(held) | set(target))
            if fillable:
                old_cost = new_cost = 0.0
                for c in set(held) | set(target):
                    s = (target.get(c) or held.get(c))[0]
                    q0 = held.get(c, (s, 0))[1]
                    q1 = target.get(c, (s, 0))[1]
                    d = q1 - q0
                    if d == 0:
                        continue
                    cost = abs(d) * (COMMISSION + tick_cost[s])
                    commission += abs(d) * COMMISSION
                    slippage += abs(d) * tick_cost[s]
                    traded += abs(d) * day[c] * (m_a if s == sym_a else m_b)
                    if closing and c in held and c not in target:
                        old_cost += cost
                    elif closing and c in held and c in target:
                        old_cost += abs(q0) * (COMMISSION + tick_cost[s]); new_cost += abs(q1) * (COMMISSION + tick_cost[s])
                    elif closing or open_trade is None:
                        new_cost += cost
                    else:
                        old_cost += cost
                if open_trade is not None:
                    open_trade["pnl"] -= old_cost
                if closing:
                    open_trade["exit"] = t
                    trades.append(open_trade)
                    open_trade = None
                held = {c: v for c, v in target.items() if v[1] != 0}
                for c in held:
                    last[c] = day[c]
                held_w = tw
                if held and open_trade is None:
                    open_trade = {"entry": t, "side": int(np.sign(next(iter(held.values()))[1])), "pnl": -new_cost}
                elif open_trade is not None:
                    open_trade["pnl"] -= new_cost
                pending = None
        net = pnl - commission - slippage
        gross_exp = sum(abs(q) * last[c] * (m_a if s == sym_a else m_b) for c, (s, q) in held.items())
        rows.append(dict(date=t, pnl=net, gross_exposure=gross_exp, traded=traded, commission=commission,
                         slippage=slippage, borrow=0.0, dividend=0.0))
        # new order from this close
        w = float(weight.get(t, 0.0))
        w = w if np.isfinite(w) else 0.0
        ca, cb = sig.at[t, "contract_a"], sig.at[t, "contract_b"]
        if w != held_w or (held and set(held) != {ca, cb} and w != 0):
            if w == 0:
                pending = ({}, 0.0)
            else:
                pa, pb = day[ca], day[cb]
                q_b = -float(sig.at[t, "hedge_ratio"]) * (f_b / f_a) * (m_a / m_b)
                n = w * CAPITAL / (pa * m_a + abs(q_b) * pb * m_b)
                na, nb = round(n), round(q_b * n)
                pending = ({ca: (sym_a, na), cb: (sym_b, nb)} if na or nb else {}, w)
    if open_trade is not None:
        open_trade["exit"] = pd.NaT
        trades.append(open_trade)
    return {"daily": pd.DataFrame(rows).set_index("date"),
            "trades": pd.DataFrame(trades, columns=["entry", "exit", "side", "pnl"])}


def metrics(daily, trades, start, end):
    from backtest import run_backtest as rb
    old = rb.CAPITAL
    rb.CAPITAL = CAPITAL
    try:
        return rb.metrics(daily, trades, start, end)
    finally:
        rb.CAPITAL = old


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/futures_2026-11-23")
    ap.add_argument("--pairs", nargs="+", default=["GC_GC2", "GC_SI", "ZW_ZS", "CL_HO", "HO_HO2"])
    ap.add_argument("--validation-end", default="2024-12-31")
    ap.add_argument("--out", default="backtest/output_futures")
    args = ap.parse_args()
    results, out = Path(args.results), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, curves = [], {}
    for pair in args.pairs:
        if not (results / pair / "signals.csv").exists():
            print(f"{pair}: no signals yet, skipped")
            continue
        sig = pd.read_csv(results / pair / "signals.csv", parse_dates=["date"]).set_index("date")
        meta = json.loads((results / pair / "model_metadata.json").read_text())
        la, lb = (meta["legs"][meta["pair_config"][k]] for k in ("leg_a", "leg_b"))
        lp = pd.read_csv(results / pair / "leg_prices.csv", parse_dates=["date"])
        lp = lp[lp.date >= sig.index[0] - pd.Timedelta(days=10)]
        prices = {d: dict(zip(g.contract, g.close)) for d, g in lp.groupby("date")}
        val_end = pd.Timestamp(args.validation_end)
        val = sig.index <= val_end
        periods = {"validation": (sig.index[0], val_end), "test": (sig.index[~val][0], sig.index[-1]),
                   "full": (sig.index[0], sig.index[-1])}
        curves[pair] = {}
        for name, (col, match) in STRATEGIES.items():
            k = 1.0
            if match:
                denom = sig.loc[val, col].abs().sum()
                k = float(sig.loc[val, match].abs().sum() / denom) if denom else 0.0
            weight = sig[col].astype(float).fillna(0.0) * k
            res = simulate(sig, prices, la, lb, weight)
            code = name.split(".")[0]
            res["daily"].assign(equity=CAPITAL + res["daily"].pnl.cumsum()).to_csv(out / f"{pair}_{code}_daily.csv")
            res["trades"].to_csv(out / f"{pair}_{code}_trades.csv", index=False)
            curves[pair][name] = res["daily"].pnl.cumsum() / CAPITAL
            for period, (s, e) in periods.items():
                rows.append({"pair": pair, "strategy": name, "period": period, "start": s.date(), "end": e.date(),
                             "scale": k, "hmm_ranking": meta["hmm"]["risk_sizing"]["status"],
                             **metrics(res["daily"], res["trades"], s, e)})
    table = pd.DataFrame(rows)
    table.to_csv(out / "backtest_summary.csv", index=False)
    pd.to_pickle(curves, out / "curves.pkl")
    pd.set_option("display.width", 220)
    print(table[table.period == "test"][["pair", "strategy", "net_return", "sharpe", "max_drawdown", "trade_count",
                                         "win_rate", "avg_gross_exposure"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
