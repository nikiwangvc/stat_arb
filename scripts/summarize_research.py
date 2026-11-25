"""Summarize verified signal exports and draw one diagnostic figure per pair."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt


STRATEGIES = {
    "A. Z-score": "signal_baseline",
    "B. Z-score + AR(1)": "signal_ar",
    "C. Z-score + HMM sizing": "target_weight_hmm",
    "D. Z-score + AR(1) + HMM sizing": "target_weight_combined",
}
CONTROLS = {"target_weight_hmm": "signal_baseline", "target_weight_combined": "signal_ar"}
METRICS = ("net_return", "annualized_return", "sharpe", "max_drawdown", "trade_count", "turnover", "exposure")


def plot_pair(directory, signals, meta, test_start):
    fig, axes = plt.subplots(3, 1, figsize=(12, 7.4), sharex=True, layout="constrained")
    spread, z, hmm = axes
    settings = meta["settings"]
    spread.plot(signals.index, signals.spread, color="#4a7189", lw=1, label="Daily spread")
    spread.plot(signals.index, signals.rolling_mean, color="#ad4c22", lw=1.6,
                label=f'{settings["z_window"]}-session mean')
    spread.set_ylabel("Spread (model units)")
    spread.legend(loc="upper left", ncol=2)
    z.plot(signals.index, signals.z_score, color="#315b73", lw=0.9)
    for limit in [-settings["entry_z"], settings["entry_z"]]:
        z.axhline(limit, color="#ad4c22", ls=":", lw=1)
    z.axhspan(-settings["exit_z"], settings["exit_z"], color="#d1ddd7", alpha=0.7)
    z.set_ylabel("Z-score")
    sizing = meta["hmm"]["risk_sizing"]
    ranks = sizing["state_by_rank"] or {f"State {i}": i for i in range(3)}
    hmm.stackplot(signals.index, *[signals[f"hmm_p_state_{i}"] for i in ranks.values()],
                  labels=ranks.keys(), colors=["#3d7b76", "#e1bb76", "#925053"])
    hmm.set(ylim=(0, 1), ylabel="Filtered probability")
    hmm.legend(loc="upper left", ncol=3)
    for ax in axes:
        ax.axvline(test_start, color="#272b30", ls="--", lw=1)
        ax.spines[["top", "right"]].set_visible(False)
        ax.margins(x=0)
    hmm.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7)))
    hmm.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    fig.suptitle(f'{meta["pair"].replace("_", "/")}     |     Validation and held-out signals', x=0.06, ha="left",
                 fontsize=16, fontweight="bold")
    spread.set_title(f'Dashed line marks first test close on {test_start.date()}.  '
                     f'Training volatility ranks are {sizing["status"]}.', loc="left", fontsize=10)
    fig.savefig(directory / "diagnostics.png", dpi=150)
    plt.close(fig)


def summarize(root, validation_end):
    rows, states = [], []
    coverage = pd.read_csv(root / "coverage.csv", keep_default_na=False)
    for item in coverage.itertuples(index=False):
        common = dict(pair=item.pair, data_status=item.data_status, source=item.source,
                      performance_status="not yet evaluated", limitation=item.limitation)
        scales = {}
        if item.data_status == "real":
            directory = root / item.pair
            meta = json.loads((directory / "model_metadata.json").read_text())
            if meta["pair"] != item.pair or meta["input_sha256"] != item.input_sha256:
                raise ValueError(f"Input disagrees with the coverage record for {item.pair}")
            for name, digest in meta["output_sha256"].items():
                if hashlib.sha256((directory / name).read_bytes()).hexdigest() != digest:
                    raise ValueError(f"Export hash mismatch for {directory / name}")
            signals = pd.read_csv(directory / "signals.csv", parse_dates=["date"], index_col="date")
            validation = signals.loc[:validation_end]
            test = signals.loc[signals.index > validation_end]
            if validation.empty or test.empty:
                raise ValueError("The validation and test periods must both contain signal closes")
            screen, hmm = meta["screening"], meta["hmm"]
            ranking = hmm["risk_sizing"]
            common.update(training_first=meta["training_first"], training_last=meta["training_last"],
                          validation_first=validation.index[0].date(), validation_last=validation.index[-1].date(),
                          test_first=test.index[0].date(), test_last=test.index[-1].date(),
                          training_sessions=screen["sessions"], validation_sessions=len(validation),
                          test_sessions=len(test), correlation=screen["level_correlation"],
                          engle_granger_p=screen["engle_granger_p"], spread_adf_p=screen["spread_adf_p"],
                          ar_intercept=meta["ar"]["intercept"], ar_phi=screen["ar_phi"],
                          half_life_sessions=screen["half_life_sessions"], hmm_iterations=hmm["iterations"],
                          hmm_converged=hmm["converged_to_tolerance"], hmm_separation=ranking["status"])
            rank_by_state = {i: rank for rank, i in ranking["state_by_rank"].items()}
            for state in hmm["state_diagnostics"]:
                i = state["state"]
                states.append(dict(pair=item.pair, state_id=i, rank=rank_by_state.get(i),
                                   occupancy=state["filtered_occupancy"], confident_days=state["confident_days"],
                                   validation_occupancy=validation[f"hmm_p_state_{i}"].mean(),
                                   mean_trailing_volatility=state["mean_trailing_volatility"],
                                   stay_probability=hmm["transmat"][i][i], separation=ranking["status"],
                                   separation_reason=ranking["reason"]))
            for weighted, direction in CONTROLS.items():
                base_size = validation[direction].abs().sum()
                scales[weighted] = validation[weighted].abs().sum() / base_size if base_size else None
            plot_pair(directory, signals, meta, test.index[0])
        for strategy, target in STRATEGIES.items():
            rows.append(dict(**common, strategy=strategy, target_column=target,
                             control_column=CONTROLS.get(target), validation_matched_target_scale=scales.get(target),
                             **dict.fromkeys(METRICS)))
    summary = pd.DataFrame(rows).convert_dtypes()
    first = ["pair", "strategy", "data_status", "performance_status"]
    summary[first + [c for c in summary if c not in first]].to_csv(root / "strategy_summary.csv", index=False)
    pd.DataFrame(states).to_csv(root / "hmm_states.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Dated exports and their verified coverage.csv")
    parser.add_argument("--validation-end", required=True, type=pd.Timestamp)
    args = parser.parse_args()
    summarize(args.directory, args.validation_end)
