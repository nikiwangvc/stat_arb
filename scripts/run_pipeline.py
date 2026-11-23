from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import yaml

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ar_model import fit_ar1, forecast_ar1
from src.data import align_pair, load_prices
from src.hmm_model import fit_regimes, spread_features
from src.screening import screen_pair
from src.signals import generate_signals
from src.spreads import build_spread, rolling_zscore


def validate_settings(s):
    if type(s["seed"]) is not int or not 0 <= s["seed"] < 2**32:
        raise ValueError("seed must be a nonnegative 32-bit integer")
    if not (np.isfinite(s["entry_z"]) and 0 <= s["exit_z"] < s["entry_z"]):
        raise ValueError("Require 0 <= exit_z < entry_z with finite thresholds")
    if not (0 <= s["favorable_probability"] <= 1 and 0.5 < s["state_confidence"] <= 1
            and 0.5 < s["min_hit_rate"] <= 1 and 1 < s["volatility_ratio"] < np.inf):
        raise ValueError("Invalid regime thresholds")
    for key in ("min_state_days", "hmm_iterations"):
        if type(s[key]) is not int or s[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if not 0 < s["hmm_tolerance"] < np.inf:
        raise ValueError("Require finite positive hmm_tolerance")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def run_pipeline(input_path: Path, config_path: Path, pair_name: str, train_end: str, output_dir: Path):
    config = yaml.safe_load(config_path.read_text())
    if pair_name not in config["pairs"]:
        raise ValueError(f"Unknown pair {pair_name}. Configured pairs: {', '.join(config['pairs'])}")
    pair, settings = config["pairs"][pair_name], config["settings"]
    validate_settings(settings)
    cutoff = pd.Timestamp(train_end)
    if pd.isna(cutoff) or cutoff != cutoff.normalize() or cutoff.tzinfo is not None:
        raise ValueError("train_end must be a session date")
    names = [pair["leg_a"], pair["leg_b"]]
    legs = [config["legs"][name] for name in names]
    for name, leg in zip(names, legs):
        if not all(leg.get(unit) for unit in ("quote_unit", "model_unit")):
            raise ValueError(f"Specify quote_unit and model_unit for {name}")
    if legs[0]["symbol"] == legs[1]["symbol"]:
        specs = [{k: v for k, v in leg.items() if k != "rank"} for leg in legs]
        if specs[0] != specs[1] or legs[0].get("rank") == legs[1].get("rank"):
            raise ValueError("Legs sharing a symbol must be distinct ranks of the same chain")
    prices = load_prices(input_path, legs)
    aligned = align_pair(prices, legs)
    frame, spread_meta = build_spread(aligned, legs, pair, cutoff)
    frame["z_score"], frame["rolling_mean"] = rolling_zscore(frame.spread, settings["z_window"])
    training = frame.spread.loc[:cutoff]
    ar = fit_ar1(training)
    hmm_output, hmm = fit_regimes(spread_features(frame.spread, settings["volatility_window"]),
                                  frame.spread, frame.rolling_mean, cutoff, settings)
    evaluation = frame.loc[frame.index > cutoff].copy()
    evaluation = evaluation.join(forecast_ar1(evaluation.spread, ar)).join(hmm_output)
    evaluation = evaluation.join(generate_signals(evaluation, settings))
    identity = aligned.loc[evaluation.index, ["contract_a", "contract_b"]].copy()
    identity.insert(0, "pair", pair_name)
    identity.insert(1, "leg_a", names[0])
    identity.insert(2, "leg_b", names[1])
    identity["contains_continuous"] = any(leg["kind"] == "continuous" for leg in legs)
    signals = identity.join(evaluation)
    price_basis = "close"
    if "research_close" in prices:
        price_basis = "research_close"
        # Express the fitted model hedge in shares at the signal close for next-session sizing.
        signals["hedge_ratio"] *= aligned.loc[signals.index, "basis_b"] / aligned.loc[signals.index, "basis_a"]
        prices = prices.drop(columns="research_close")
    prices["source_file"] = signals["source_file"] = input_path.name
    # Append sizing fields after the historical CSV columns.
    sizing_columns = ["hmm_risk_multiplier", "target_weight_hmm", "target_weight_combined"]
    signals = signals[[c for c in signals if c not in sizing_columns] + sizing_columns]
    packages = ("numpy", "pandas", "scipy", "scikit-learn", "hmmlearn", "statsmodels", "PyYAML")
    meta = {
        "pair": pair_name, "input_file": input_path.name, "input_sha256": sha256(input_path),
        "config_sha256": sha256(config_path), "pair_config": pair, "legs": dict(zip(names, legs)),
        "settings": settings, "python": platform.python_version(), "versions": {p: version(p) for p in packages},
        "train_end_inclusive": str(cutoff.date()), "training_first": str(training.index[0].date()),
        "training_last": str(training.index[-1].date()), "training_closes": len(training),
        "evaluation_first": str(signals.index[0].date()), "evaluation_last": str(signals.index[-1].date()),
        "evaluation_closes": len(signals), "spread": spread_meta, "ar": ar, "hmm": hmm,
        "model_price_column": price_basis,
        "target_sizing": {
            "hmm_risk_multiplier": "Sum of filtered state probabilities through this close times their frozen rank weights",
            "provisional_order": "Use the empirical rank when separation is weak. An unavailable rank gives NaN size.",
            "target_weight_hmm": "signal_baseline times hmm_risk_multiplier",
            "target_weight_combined": "signal_ar times hmm_risk_multiplier",
            "zero_exposure": "Missing size targets zero. Opening from zero requires a qualifying strategy entry.",
            "execution": "Apply signed weights to both hedged legs at the next tradable session",
        },
        "screening": screen_pair(aligned.loc[:cutoff], training, spread_meta, ar),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir) as temp:
        stage = Path(temp)
        prices.to_csv(stage / "leg_prices.csv", index=False, na_rep="NaN")
        signals.to_csv(stage / "signals.csv", index_label="date", na_rep="NaN")
        meta["output_sha256"] = {f: sha256(stage / f) for f in ("signals.csv", "leg_prices.csv")}
        (stage / "model_metadata.json").write_text(json.dumps(meta, indent=2, default=str, allow_nan=False) + "\n")
        for name in ("leg_prices.csv", "signals.csv", "model_metadata.json"):
            (stage / name).replace(output_dir / name)
    return meta


def main():
    parser = argparse.ArgumentParser(description="Fit on early closes and export daily out-of-sample targets.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--pair", default="GC_GC2")
    parser.add_argument("--train-end", required=True, help="Inclusive final training date, YYYY-MM-DD")
    parser.add_argument("--config", type=Path, default=Path("config/pairs.yaml"))
    parser.add_argument("--output-dir", type=Path, help="Defaults to results/<pair>")
    args = parser.parse_args()
    output_dir = args.output_dir or Path("results") / args.pair
    meta = run_pipeline(args.input, args.config, args.pair, args.train_end, output_dir)
    print(f"{args.pair}: {meta['training_closes']} training closes, {meta['evaluation_closes']} targets"
          f" from {args.input.name} in {output_dir}")
    sizing = meta["hmm"]["risk_sizing"]
    print(f"HMM volatility ranking ({sizing['status']}): {sizing['state_by_rank']}. {sizing['reason']}")


if __name__ == "__main__":
    main()
