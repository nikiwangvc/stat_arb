"""Equity-curve figure per pair and a presentation summary table (test period).

    python3 -m backtest.plot_results

翻译：为每个配对画资金曲线，并生成测试期的汇总表。
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "backtest/output")   # backtest/output_futures for futures
COLORS = {"A": "#1f4e79", "B": "#c55a11", "C": "#2e7d32", "D": "#7b1fa2",
          "C-control": "#2e7d32", "D-control": "#7b1fa2"}


def main():
    curves = pd.read_pickle(OUT / "curves.pkl")
    table = pd.read_csv(OUT / "backtest_summary.csv")
    test_start = pd.Timestamp(table[table.period == "test"].start.iloc[0])
    for pair, series in curves.items():
        fig, (top, bot) = plt.subplots(2, 1, figsize=(11, 7), sharex=True, layout="constrained")
        for name, s in series.items():
            code = name.split(".")[0]
            ax = top if code in ("A", "B") else bot
            ax.plot(s.index, s * 100, color=COLORS[code], lw=1.4,
                    ls="--" if "control" in code else "-", label=name)
        top.set_title("Full-size direction strategies (1x gross when invested)", loc="left", fontsize=10)
        if all(s.abs().max() == 0 for n, s in series.items() if n[0] in "CD"):
            bot.text(0.5, 0.5, "No HMM-sized trades: the HMM could not rank the volatility states in training",
                     transform=bot.transAxes, ha="center", fontsize=10, color="grey")
        bot.set_title("HMM-sized strategies vs exposure-matched controls (dashed)", loc="left", fontsize=10)
        for ax in (top, bot):
            ax.axvline(test_start, color="black", ls=":", lw=1)
            ax.axhline(0, color="grey", lw=0.6)
            ax.set_ylabel("Cumulative net P&L, % of capital")
            ax.legend(loc="upper left", fontsize=8, frameon=False)
            ax.spines[["top", "right"]].set_visible(False)
        top.text(test_start, top.get_ylim()[1], "  test period →", va="top", fontsize=9)
        fig.suptitle(f"{pair.replace('_', '/')}: net equity curves after costs (validation 2023–24, test 2025–26)",
                     x=0.02, ha="left", fontsize=13, fontweight="bold")
        fig.savefig(OUT / f"equity_{pair}.png", dpi=150)
        plt.close(fig)

    t = table[table.period == "test"].copy()
    t["strategy"] = t.strategy.str.split(".").str[0]
    cols = {"net_return": "Net return %", "sharpe": "Sharpe", "max_drawdown": "Max DD %",
            "trade_count": "Trades", "win_rate": "Win rate %", "avg_pnl_per_trade_usd": "Avg P&L/trade $",
            "transaction_costs_usd": "Costs $", "turnover_annual": "Turnover x/yr",
            "avg_gross_exposure": "Avg exposure %"}
    t = t[["pair", "strategy", *cols]].rename(columns=cols)
    for c in ("Net return %", "Max DD %", "Win rate %", "Avg exposure %"):
        t[c] = t[c] * 100
    t.round(2).to_csv(OUT / "test_summary_table.csv", index=False)
    print(t.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
