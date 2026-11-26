"""Walk-forward (sliding five-year window) backtest of strategies A-D. Rules: backtest/WALK_FORWARD.md.

For each pair and each test year 2021-2026:
  1. cut the input prices to [first training day, last test day];
  2. call the repository's run_pipeline() unchanged with train_end = last training day;
  3. trade the test-year signals with the same execution and cost rules as the single-split backtest,
     flattening on the last session of the year;
  4. build exposure-matched controls on the same year.

    python3 -m backtest.walk_forward                        # all pairs whose inputs exist locally
    python3 -m backtest.walk_forward --pairs CL_HO HO_HO2   # selected pairs
    python3 -m backtest.walk_forward --summarize            # pooled tests and figures from saved results

Futures inputs come from backtest/prepare_futures.py (data/databento/<pair>_2016-01-01_2026-11-24/).
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from backtest import run_backtest as eq
from backtest import run_futures_backtest as fu
from scripts.run_pipeline import run_pipeline

EQUITY = ["KO_PEP", "XOM_CVX", "GLD_IAU"]
FUTURES = ["GC_GC2", "GC_SI", "ZW_ZS", "CL_HO", "HO_HO2"]
FUTURES_DIR = "data/databento/{pair}_2016-01-01_2026-11-24"
YEARS = range(2021, 2027)
TRAIN_YEARS = 5
OUT = Path("backtest/output_walkforward")
STRATS = {"A": "signal_baseline", "B": "signal_ar", "C": "target_weight_hmm", "D": "target_weight_combined"}
CONTROLS = {"C-control": ("signal_baseline", "target_weight_hmm"), "D-control": ("signal_ar", "target_weight_combined")}


def inputs(pair):
    if pair in EQUITY:
        return Path(f"data/{pair}.csv"), Path("config/pairs.yaml")
    d = Path(FUTURES_DIR.format(pair=pair))
    return d / "prices.csv", d / "pairs.yaml"


def fold_dates(year):
    return f"{year - TRAIN_YEARS}-01-01", f"{year - 1}-12-31", f"{year}-12-31"


def run_fold(pair, year, stage: Path):
    """Cut the input to the fold window and run the repository pipeline. Returns (signals, meta, input csv)."""
    src, config = inputs(pair)
    start, train_end, end = fold_dates(year)
    raw = pd.read_csv(src, dtype=str)
    cut = raw[(raw.date >= start) & (raw.date <= end)]
    cut_path = stage / src.name
    cut.to_csv(cut_path, index=False)
    out = stage / "pipeline"
    meta = run_pipeline(cut_path, config, pair, train_end, out)
    sig = pd.read_csv(out / "signals.csv", parse_dates=["date"]).set_index("date")
    return sig, meta, cut_path, out


def year_end_flat(weight: pd.Series) -> pd.Series:
    """Target zero from the second-to-last close, so the last session's fill closes everything."""
    w = weight.astype(float).fillna(0.0).copy()
    w.iloc[-2:] = 0.0
    return w


def weights(sig):
    w = {k: sig[c].astype(float).fillna(0.0) for k, c in STRATS.items()}
    scale = {}
    for name, (direction, target) in CONTROLS.items():
        denom = sig[direction].abs().sum()
        k = float(sig[target].abs().sum() / denom) if denom else 0.0
        scale[name] = k
        w[name] = sig[direction].astype(float).fillna(0.0) * k
    return {k: year_end_flat(v) for k, v in w.items()}, scale


def backtest_fold(pair, sig, meta, cut_path, out):
    a, b = meta["pair_config"]["leg_a"], meta["pair_config"]["leg_b"]
    if pair in EQUITY:
        px = pd.read_csv(cut_path, parse_dates=["date"])
        legs = {leg: px[px.symbol == meta["legs"][leg]["symbol"]].set_index("date").sort_index() for leg in (a, b)}
        run = lambda w: eq.simulate(sig, legs, a, b, w)
        metric = eq.metrics
    else:
        lp = pd.read_csv(out / "leg_prices.csv", parse_dates=["date"])
        lp = lp[lp.date >= sig.index[0] - pd.Timedelta(days=10)]
        prices = {d: dict(zip(g.contract, g.close)) for d, g in lp.groupby("date")}
        la, lb = meta["legs"][a], meta["legs"][b]
        run = lambda w: fu.simulate(sig, prices, la, lb, w)
        metric = fu.metrics
    w, scale = weights(sig)
    results = {}
    for name, weight in w.items():
        res = run(weight)
        m = metric(res["daily"], res["trades"], sig.index[0], sig.index[-1])
        results[name] = (res, m, scale.get(name, 1.0))
    return results


def run_pair(pair):
    rows, dailies, trades, folds = [], {}, {}, []
    for year in YEARS:
        with TemporaryDirectory() as tmp:
            sig, meta, cut_path, out = run_fold(pair, year, Path(tmp))
            results = backtest_fold(pair, sig, meta, cut_path, out)
            keep = OUT / "signals" / pair / str(year)
            keep.mkdir(parents=True, exist_ok=True)
            shutil.copy(out / "signals.csv", keep / "signals.csv")
            shutil.copy(out / "model_metadata.json", keep / "model_metadata.json")
        hmm = meta["hmm"]["risk_sizing"]["status"]
        folds.append({"pair": pair, "year": year, "training_first": meta["training_first"],
                      "training_last": meta["training_last"], "training_closes": meta["training_closes"],
                      "test_first": meta["evaluation_first"], "test_last": meta["evaluation_last"],
                      "test_closes": meta["evaluation_closes"], "hedge_ratio": meta["spread"].get("hedge_ratio"),
                      "hmm_ranking": hmm})
        for name, (res, m, k) in results.items():
            rows.append({"pair": pair, "year": year, "strategy": name, "scale": k, "hmm_ranking": hmm, **m})
            dailies.setdefault(name, []).append(res["daily"].assign(year=year))
            trades.setdefault(name, []).append(res["trades"].assign(year=year))
        print(f"{pair} {year}: trained {meta['training_first']} -> {meta['training_last']}, "
              f"HMM {hmm}, A trades {results['A'][1]['trade_count']}", flush=True)
    d = OUT / "pairs" / pair
    d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(d / "yearly.csv", index=False)
    pd.DataFrame(folds).to_csv(d / "folds.csv", index=False)
    for name in dailies:
        pd.concat(dailies[name]).to_csv(d / f"daily_{name}.csv")
        pd.concat(trades[name]).to_csv(d / f"trades_{name}.csv", index=False)


def pooled_tests(yearly):
    from scipy import stats
    out = []
    for label, x, y in [("AR(1) confirmation: B vs A", "B", "A"),
                        ("HMM sizing: C vs exposure-matched control", "C", "C-control"),
                        ("AR + HMM: D vs exposure-matched control", "D", "D-control")]:
        p = yearly.pivot_table(index=["pair", "year"], columns="strategy", values="sharpe")
        n = yearly.pivot_table(index=["pair", "year"], columns="strategy", values="trade_count")
        ok = (n[x] > 0) & (n[y] > 0) & p[x].notna() & p[y].notna()
        diff = (p[x] - p[y])[ok]
        wins = int((diff > 0).sum())
        t = stats.ttest_1samp(diff, 0.0, alternative="greater") if len(diff) > 1 else None
        sign = stats.binomtest(wins, len(diff), 0.5, alternative="greater") if len(diff) else None
        win_share = wins / len(diff) if len(diff) else np.nan
        useful = bool(len(diff) and win_share > 0.6 and diff.mean() > 0 and t.pvalue < 0.05)
        out.append({"question": label, "pair_years_compared": len(diff),
                    "pair_years_excluded_no_trades": int((~ok).sum()), "wins": wins, "win_share": win_share,
                    "mean_sharpe_difference": diff.mean(), "median_sharpe_difference": diff.median(),
                    "t_test_p_one_sided": t.pvalue if t else np.nan,
                    "sign_test_p_one_sided": sign.pvalue if sign else np.nan,
                    "useful_by_preregistered_rule": useful})
    return pd.DataFrame(out)


def summarize():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    yearly = pd.concat([pd.read_csv(f) for f in sorted((OUT / "pairs").glob("*/yearly.csv"))])
    folds = pd.concat([pd.read_csv(f) for f in sorted((OUT / "pairs").glob("*/folds.csv"))])
    yearly.to_csv(OUT / "yearly_all_pairs.csv", index=False)
    folds.to_csv(OUT / "folds_all_pairs.csv", index=False)
    tests = pooled_tests(yearly)
    tests.to_csv(OUT / "pooled_tests.csv", index=False)
    # per pair, whole 2021-2026 path (sum of yearly P&L over fixed capital)
    tot = []
    for pair, g in yearly.groupby("pair"):
        cap = eq.CAPITAL if pair in EQUITY else fu.CAPITAL
        for s, h in g.groupby("strategy"):
            daily = pd.read_csv(OUT / "pairs" / pair / f"daily_{s}.csv", index_col=0, parse_dates=True)
            sd = daily.pnl.std()
            tot.append({"pair": pair, "strategy": s, "net_return_2021_2026": daily.pnl.sum() / cap,
                        "sharpe_2021_2026": daily.pnl.mean() / sd * np.sqrt(eq.DAYS) if sd > 0 else np.nan,
                        "max_drawdown": ((cap + daily.pnl.cumsum()) / (cap + daily.pnl.cumsum()).cummax() - 1).min(),
                        "trades": int(h.trade_count.sum()), "profitable_years": int((h.net_return > 0).sum()),
                        "years_traded": int((h.trade_count > 0).sum()),
                        "avg_gross_exposure": h.avg_gross_exposure.mean()})
    tot = pd.DataFrame(tot)
    tot.to_csv(OUT / "totals_2021_2026.csv", index=False)
    colors = {"A": "#1f4e79", "B": "#c55a11", "C": "#2e7d32", "D": "#7b1fa2", "C-control": "#2e7d32", "D-control": "#7b1fa2"}
    for pair in yearly.pair.unique():
        cap = eq.CAPITAL if pair in EQUITY else fu.CAPITAL
        fig, (top, bot) = plt.subplots(2, 1, figsize=(11, 7), sharex=True, layout="constrained")
        for s in colors:
            f = OUT / "pairs" / pair / f"daily_{s}.csv"
            daily = pd.read_csv(f, index_col=0, parse_dates=True)
            ax = top if s in ("A", "B") else bot
            ax.plot(daily.index, daily.pnl.cumsum() / cap * 100, color=colors[s], lw=1.3,
                    ls="--" if "control" in s else "-", label=s)
        for ax in (top, bot):
            for y in YEARS:
                ax.axvline(pd.Timestamp(f"{y}-01-01"), color="grey", ls=":", lw=0.8)
            ax.axhline(0, color="grey", lw=0.6)
            ax.set_ylabel("Cumulative net P&L, % of capital")
            ax.legend(loc="upper left", fontsize=8, frameon=False, ncol=2)
            ax.spines[["top", "right"]].set_visible(False)
        top.set_title("A z-score, B + AR(1)", loc="left", fontsize=10)
        bot.set_title("C + HMM, D + AR + HMM, and same-year exposure-matched controls (dashed)", loc="left", fontsize=10)
        fig.suptitle(f"{pair.replace('_', '/')}: walk-forward, refit yearly on the previous 5 years (2021-2026)",
                     x=0.02, ha="left", fontsize=13, fontweight="bold")
        fig.savefig(OUT / f"equity_{pair}.png", dpi=140)
        plt.close(fig)
    pd.set_option("display.width", 220)
    print(tests.round(4).to_string(index=False))
    print(tot[tot.strategy.isin(["A", "B", "C", "D"])].round(4).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", nargs="+")
    ap.add_argument("--summarize", action="store_true")
    args = ap.parse_args()
    if not args.summarize:
        for pair in args.pairs or EQUITY + FUTURES:
            src, _ = inputs(pair)
            if not src.exists():
                print(f"{pair}: input {src} not found, skipped (run backtest.prepare_futures first)")
                continue
            run_pair(pair)
    summarize()


if __name__ == "__main__":
    main()
