"""Optional two-close reversal entry experiment. Existing strategies use their saved signals."""
import numpy as np
import pandas as pd

from src.signals import _sized_targets


def reversal_direction(sig, entry_z=2., exit_z=.25, max_wait=5, crossing_z=2., *, confirm_before_exit=False):
    """Return close-time targets and one audit record for each threshold crossing while flat."""
    if (not 0 <= exit_z < min(entry_z, crossing_z) or not np.isfinite([entry_z, crossing_z]).all()
            or type(max_wait) is not int or max_wait < 2):
        raise ValueError("Require finite entry_z > exit_z >= 0 and at least two waiting closes.")
    position = streak = 0
    pending = None
    previous_z = previous_spread = np.nan
    previous_ids = None
    directions, entries, events = [], [], []
    for i, bar in enumerate(sig.itertuples()):
        z, spread = bar.z_score, bar.spread
        ids = (bar.contract_a, bar.contract_b)
        valid = np.isfinite(z) and np.isfinite(spread) and all(pd.notna(c) for c in ids)
        roll = bar.roll or (previous_ids is not None and ids != previous_ids)
        side = 1 if z < -crossing_z else -1 if z > crossing_z else 0
        crossing = side and np.isfinite(previous_z) and -side * previous_z <= crossing_z
        entry = 0
        pending_side = pending["side"] if pending is not None else 0
        if pending is not None:
            pending["wait_closes"] = i - origin
        if roll or not valid:
            if pending is not None:
                pending.update(outcome="roll" if roll else "invalid", resolved=bar.Index)
                pending = None
            position = 0
        elif position:
            if position * z >= -exit_z:
                position = 0
        else:
            if pending is not None:
                direction = pending["side"]
                streak = streak + 1 if direction * (spread - previous_spread) > 0 else 0
                if side == -direction:
                    reason = "opposite"
                elif direction * z >= -exit_z:
                    reason = "exit_region"
                elif streak >= 2 and (confirm_before_exit or -direction * z > entry_z):
                    reason = "confirmed"
                    entry = position = direction
                elif pending["wait_closes"] == max_wait:
                    reason = "expired"
                else:
                    reason = None
                if reason:
                    pending.update(outcome=reason, resolved=bar.Index)
                    pending = None
            # An opposite crossing may replace a canceled candidate on this close.
            # A same-side recross never extends the original waiting period.
            if crossing and pending is None and not position and side != pending_side:
                pending = dict(candidate=bar.Index, side=side, contract_a=ids[0], contract_b=ids[1],
                               outcome="window_end", resolved=pd.NaT, wait_closes=0)
                events.append(pending)
                origin, streak = i, 0
        directions.append(position)
        entries.append(entry)
        previous_z = z if valid else np.nan
        previous_spread, previous_ids = spread, ids
    audit = pd.DataFrame(events, columns=["candidate", "side", "contract_a", "contract_b",
                                          "outcome", "resolved", "wait_closes"])
    return pd.Series(directions, index=sig.index), entries, audit


def reversal_targets(sig, entry_z=2., exit_z=.25, max_wait=5, crossing_z=2., *, confirm_before_exit=False):
    """Historical comparison including the optional HMM sizing column."""
    direction, entries, audit = reversal_direction(sig, entry_z, exit_z, max_wait, crossing_z,
                                                   confirm_before_exit=confirm_before_exit)
    sized = _sized_targets(direction, entries, sig.hmm_risk_multiplier)
    return pd.DataFrame({"B": direction, "D": sized}, index=sig.index), audit
