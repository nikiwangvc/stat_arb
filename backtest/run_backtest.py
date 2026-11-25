"""Costed backtest of the four signal strategies (A-D) plus exposure-matched controls.

Reads the pipeline exports (signals.csv, model_metadata.json) and the input price CSV, and
simulates trading without changing any pipeline code.

    python3 -m backtest.run_backtest --results results/real_2026-11-23 --pairs KO_PEP XOM_CVX GLD_IAU

Execution rules (fixed before looking at results)
  * Signal at close t is known only after both closes; it is executed at the OPEN of session t+1.
  * Raw (unadjusted) native share prices from the input CSV; splits carried by share count,
    cash dividends credited / debited on the ex-date to the shares held at the prior close.
  * One "full unit" = gross notional equal to the pair's capital (1x gross): long w*K/(P_A+h*P_B)
    shares of A and short h times that of B, where h = signals.csv hedge_ratio (shares of B per A).
    Shares are rounded to whole shares and recomputed only when the target weight changes.
  * Costs: commission $0.005/share (min $1 per order), slippage 2 bp of traded notional,
    short borrow 0.5%/year on short notional. No interest on cash. Fixed capital, no compounding.
  * The final target is left pending if its fill would fall after the last session.

翻译：读取信号文件和价格文件做带成本的回测，不修改原流水线代码。收盘出信号，下一交易日开盘成交；
用原始价格，拆股调整股数，分红按除息日计入；一个"满仓单位"= 总名义金额等于资本；
成本：每股 0.005 美元（每单最低 1 美元）、2 个基点滑点、空头借券年费 0.5%；不计现金利息，不复利。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

CAPITAL = 1_000_000.0
COMMISSION_PER_SHARE = 0.005
COMMISSION_MIN = 1.0
SLIPPAGE = 0.0002
BORROW_ANNUAL = 0.005
DAYS = 252

STRATEGIES = {
    "A. Z-score": ("signal_baseline", 1.0),
    "B. Z-score + AR(1)": ("signal_ar", 1.0),
    "C. Z-score + HMM sizing": ("target_weight_hmm", 1.0),
    "D. Z-score + AR(1) + HMM sizing": ("target_weight_combined", 1.0),
    # exposure-matched controls: direction x constant fixed on validation (strategy_summary.csv)
    "C-control. Z-score x matched constant": ("signal_baseline", "C. Z-score + HMM sizing"),
    "D-control. Z-score + AR(1) x matched constant": ("signal_ar", "D. Z-score + AR(1) + HMM sizing"),
}


def load(results: Path, repo: Path, pair: str):
    sig = pd.read_csv(results / pair / "signals.csv", parse_dates=["date"]).set_index("date")
    meta = json.loads((results / pair / "model_metadata.json").read_text())
    a, b = meta["pair_config"]["leg_a"], meta["pair_config"]["leg_b"]
    sym = {leg: meta["legs"][leg]["symbol"] for leg in (a, b)}
    px = pd.read_csv(repo / "data" / Path(meta["input_file"]).name, parse_dates=["date"])
    legs = {}
    for leg in (a, b):
        legs[leg] = px[px.symbol == sym[leg]].set_index("date").sort_index()
    return sig, meta, a, b, legs


def simulate(sig: pd.DataFrame, legs: dict, a: str, b: str, weight: pd.Series) -> dict:
    """Daily ledger. Returns daily P&L, exposure, trades and cost totals."""
    pa, pb = legs[a], legs[b]
    dates = sig.index.intersection(pa.index).intersection(pb.index)
    sa = sb = 0.0                      # held shares
    held_w = 0.0                       # weight behind current shares
    pending = None                     # (target shares A, B, weight) to fill at next open
    prev_close = None
    rows, trades = [], []
    open_trade = None
    open_cost = 0.0
    for t in dates:
        oa, ob, ca, cb = pa.at[t, "open"], pb.at[t, "open"], pa.at[t, "close"], pb.at[t, "close"]
        pnl = commission = slippage = borrow = dividend = 0.0
        traded = 0.0
        # corporate actions at the start of the day (prices are in session units)
        for leg, px in ((a, pa), (b, pb)):
            r = px.at[t, "stock_splits"]
            if r and r > 0:
                if leg == a:
                    sa *= r
                else:
                    sb *= r
        dividend = sa * pa.at[t, "dividends"] + sb * pb.at[t, "dividends"]
        # overnight move from previous close to open on existing shares
        if prev_close is not None:
            pnl += sa * (oa - prev_close[0]) + sb * (ob - prev_close[1])
        if open_trade is not None:          # overnight P&L and dividend belong to the trade held overnight
            open_trade["pnl"] += pnl + dividend
        # fill pending order at the open
        if pending is not None:
            ta, tb, tw = pending
            before = np.sign(sa)
            after = np.sign(ta)
            closing = open_trade is not None and (after == 0 or after != before)
            for d0, d1, p in ((sa, ta, oa), (sb, tb, ob)):
                if d1 == d0:
                    continue
                if closing and after != 0:   # flip: split into a close order and an open order
                    legs_orders = [(-d0, True), (d1, False)]
                else:
                    legs_orders = [(d1 - d0, closing)]
                for d, to_old in legs_orders:
                    if d == 0:
                        continue
                    c = max(abs(d) * COMMISSION_PER_SHARE, COMMISSION_MIN)
                    s_ = abs(d) * p * SLIPPAGE
                    commission += c
                    slippage += s_
                    traded += abs(d) * p
                    if to_old or (open_trade is not None and not closing):
                        open_trade["pnl"] -= c + s_
                    else:
                        open_cost += c + s_
            sa, sb, held_w = ta, tb, tw
            if closing:
                open_trade["exit"] = t
                trades.append(open_trade)
                open_trade = None
            if open_trade is None and after != 0:
                open_trade = {"entry": t, "side": int(after), "pnl": -open_cost}
            open_cost = 0.0
            pending = None
        # intraday move open -> close
        intraday = sa * (ca - oa) + sb * (cb - ob)
        pnl += intraday
        borrow = BORROW_ANNUAL / DAYS * (abs(min(sa, 0)) * ca + abs(min(sb, 0)) * cb)
        net = pnl + dividend - commission - slippage - borrow
        if open_trade is not None:
            open_trade["pnl"] += intraday - borrow
        rows.append(dict(date=t, pnl=net, gross_exposure=abs(sa) * ca + abs(sb) * cb, traded=traded,
                         commission=commission, slippage=slippage, borrow=borrow, dividend=dividend))
        # signal at this close -> order for the next open (only if the weight changes)
        w = float(weight.get(t, 0.0)) if np.isfinite(weight.get(t, 0.0)) else 0.0
        if w != held_w:
            h = float(sig.at[t, "hedge_ratio"])
            n = w * CAPITAL / (ca + abs(h) * cb)
            pending = (float(round(n)), float(round(-h * n)), w)
        prev_close = (ca, cb)
    if open_trade is not None:
        open_trade["exit"] = pd.NaT
        trades.append(open_trade)
    daily = pd.DataFrame(rows).set_index("date")
    return {"daily": daily, "trades": pd.DataFrame(trades, columns=["entry", "exit", "side", "pnl"])}


def metrics(daily: pd.DataFrame, trades: pd.DataFrame, start, end) -> dict:
    d = daily.loc[start:end]
    t = trades[(trades.entry >= start) & (trades.entry <= end)]
    equity = CAPITAL + d.pnl.cumsum()
    dd = (equity / equity.cummax() - 1).min()
    sd = d.pnl.std()
    years = len(d) / DAYS
    in_mkt = d.gross_exposure > 0
    return {
        "net_return": d.pnl.sum() / CAPITAL,
        "gross_return_before_costs": (d.pnl + d.commission + d.slippage + d.borrow).sum() / CAPITAL,
        "annualized_return": d.pnl.sum() / CAPITAL / years,
        "sharpe": d.pnl.mean() / sd * np.sqrt(DAYS) if sd > 0 else np.nan,
        "max_drawdown": dd,
        "trade_count": len(t),
        "win_rate": (t.pnl > 0).mean() if len(t) else np.nan,
        "avg_pnl_per_trade_usd": t.pnl.mean() if len(t) else np.nan,
        "transaction_costs_usd": d.commission.sum() + d.slippage.sum(),
        "borrow_costs_usd": d.borrow.sum(),
        "turnover_annual": d.traded.sum() / CAPITAL / years,
        "avg_gross_exposure": d.gross_exposure.mean() / CAPITAL,
        "avg_exposure_when_invested": d.gross_exposure[in_mkt].mean() / CAPITAL if in_mkt.any() else 0.0,
        "days_invested_pct": in_mkt.mean(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=".")
    ap.add_argument("--results", default="results/real_2026-11-23")
    ap.add_argument("--pairs", nargs="+", default=["KO_PEP", "XOM_CVX", "GLD_IAU"])
    ap.add_argument("--validation-end", default="2024-12-31")
    ap.add_argument("--out", default="backtest/output")
    args = ap.parse_args()
    repo, results, out = Path(args.repo), Path(args.repo) / args.results, Path(args.repo) / args.out
    out.mkdir(parents=True, exist_ok=True)
    summary = pd.read_csv(results / "strategy_summary.csv")
    rows, curves = [], {}
    for pair in args.pairs:
        sig, meta, a, b, legs = load(results, repo, pair)
        scales = summary[summary.pair == pair].set_index("strategy").validation_matched_target_scale
        val_end = pd.Timestamp(args.validation_end)
        periods = {"validation": (sig.index[0], val_end),
                   "test": (sig.index[sig.index > val_end][0], sig.index[-1]),
                   "full": (sig.index[0], sig.index[-1])}
        curves[pair] = {}
        for name, (col, scale) in STRATEGIES.items():
            k = float(scales[scale]) if isinstance(scale, str) else scale
            weight = sig[col].astype(float).fillna(0.0) * k
            res = simulate(sig, legs, a, b, weight)
            res["daily"].assign(equity=CAPITAL + res["daily"].pnl.cumsum()).to_csv(
                out / f"{pair}_{name.split('.')[0]}_daily.csv")
            res["trades"].to_csv(out / f"{pair}_{name.split('.')[0]}_trades.csv", index=False)
            curves[pair][name] = res["daily"].pnl.cumsum() / CAPITAL
            for period, (s, e) in periods.items():
                rows.append({"pair": pair, "strategy": name, "period": period, "start": s.date(), "end": e.date(),
                             "scale": k, **metrics(res["daily"], res["trades"], s, e)})
    table = pd.DataFrame(rows)
    table.to_csv(out / "backtest_summary.csv", index=False)
    pd.to_pickle(curves, out / "curves.pkl")
    show = table[table.period == "test"][["pair", "strategy", "net_return", "sharpe", "max_drawdown",
                                          "trade_count", "win_rate", "avg_gross_exposure"]]
    pd.set_option("display.width", 200)
    print(show.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
