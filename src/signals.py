from __future__ import annotations

import numpy as np
import pandas as pd


def _targets(zscores, entries, rolls, exit_z):
    position = 0
    targets = []
    for z, entry, roll in zip(zscores, entries, rolls):
        if roll or not np.isfinite(z):
            position = 0
        elif position:
            # Also exit if a single close jumps across the entire exit band.
            if (position == 1 and z >= -exit_z) or (position == -1 and z <= exit_z):
                position = 0
        else:
            position = int(entry)
        targets.append(position)
    return targets


def _sized_targets(directions, entries, multipliers):
    weight = 0.0
    targets = []
    for direction, entry, multiplier in zip(directions, entries, multipliers):
        # An existing position may resize daily. Reopening after zero exposure needs an entry.
        if direction and np.isfinite(multiplier) and (entry == direction or weight * direction > 0):
            weight = direction * multiplier
        else:
            weight = 0.0
        targets.append(weight)
    return targets


def generate_signals(frame: pd.DataFrame, settings: dict) -> pd.DataFrame:
    z = frame.z_score
    entry = np.select([z < -settings["entry_z"], z > settings["entry_z"]], [1, -1], default=0)
    ar = (frame.ar_pred_next_spread - frame.rolling_mean).abs() < (frame.spread - frame.rolling_mean).abs()
    legacy_confirmation = frame.hmm_p_favorable > settings["favorable_probability"]
    out = pd.DataFrame({"entry_direction": entry, "ar_confirms": ar, "hmm_confirms": legacy_confirmation}, index=z.index)
    ar_entry = entry * ar
    out["signal_baseline"] = _targets(z, entry, frame["roll"], settings["exit_z"])
    out["signal_ar"] = _targets(z, ar_entry, frame["roll"], settings["exit_z"])
    out["signal_hmm"] = out.signal_baseline
    out["signal_combined"] = out.signal_ar
    size = frame.get("hmm_risk_multiplier", pd.Series(np.nan, index=z.index))
    out["target_weight_hmm"] = _sized_targets(out.signal_hmm, entry, size)
    out["target_weight_combined"] = _sized_targets(out.signal_combined, ar_entry, size)
    return out
