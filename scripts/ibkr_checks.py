"""Shared IBKR observation and contract checks (no broker connection)."""
import math


PAPER_ACCOUNT = "DUR408573"


def validate_quote(q, now, *, verified_account=None):
    mode = q.get("mode")
    if not q.get("snapshot_complete") or q.get("snapshot_error"):
        raise ValueError("incomplete quote snapshot")
    if mode == "delayed" and verified_account == PAPER_ACCOUNT:
        # Receipt times bound the age of this snapshot, not the age of exchange quotes.
        stamps = []
        tick = q["tick"] * q["magnifier"]
        for field in ("bid", "ask"):
            price, received = q.get(field), q.get(field + "_received")
            if (q.get(field + "_feed") != "delayed" or price is None or not math.isfinite(price)
                    or price <= 0 or not math.isfinite(tick) or tick <= 0
                    or not math.isclose(price / tick, round(price / tick), rel_tol=0, abs_tol=1e-7)):
                raise ValueError(f"invalid delayed {field}")
            if received is None or not 0 <= now - received <= 120:
                raise ValueError(f"delayed {field} snapshot receipt missing or stale")
            stamps.append(received)
        if q["bid"] > q["ask"]:
            raise ValueError("crossed delayed snapshot")
        return stamps
    if mode not in ("live", "delayed") or any(q.get(k + "_feed") != mode for k in ("bid","ask","last")):
        raise ValueError(f"missing or inconsistent bid/ask/last feed ({mode})")
    if any(q.get(k) is None or not math.isfinite(q[k]) for k in ("bid", "ask", "last")) or q["bid"] > q["ask"]:
        raise ValueError("missing or crossed bid/ask/last")
    if q.get("symbol") in ("ZW", "ZS") and min(q[k] for k in ("bid", "ask", "last")) <= 0:
        raise ValueError("nonpositive grain price in snapshot")
    stamp = q.get("last_time")
    if stamp is None or q.get("time_feed") != mode:
        raise ValueError(f"{mode} last has no matching exchange timestamp")
    if not 0 <= now - stamp <= (120 if mode == "live" else 1200):
        raise ValueError(f"stale or future {mode} trade ({now-stamp:.0f}s old)")
    bbo = q.get("bbo")
    if not bbo or mode != "live":
        raise ValueError(f"{mode} bid/ask has no verified same-feed exchange timestamp")
    if not 0 <= now - bbo[0] <= 120 or bbo[1:] != [q["bid"], q["ask"]]:
        raise ValueError("timestamped bid/ask stale or different from snapshot")
    return [stamp, bbo[0]]


def observation(alias, quote):
    keys = ("conId", "local", "month", "expiry", "mode", "last_time", "bbo",
            "bid", "ask", "last", "bid_feed", "ask_feed", "last_feed",
            "bid_received", "ask_received", "delayed_bid_size", "delayed_ask_size")
    result = {k: quote.get(k) for k in keys}
    for name in ("bid", "ask", "last"):
        value = result[name]
        if value is not None and (not math.isfinite(value) or (alias in ("ZW", "ZS") and value <= 0)):
            result[name] = None
    result["alias"] = alias
    result["complete"] = bool(quote.get("snapshot_complete") and not quote.get("snapshot_error")
                              and all(result[k] is not None for k in ("bid", "ask", "last")))
    return result


def print_monitor(pair, record, legs):
    print(f"{pair} research: {record.get('state', 'DATA UNAVAILABLE')} — "
          f"{record.get('signal_reason', record.get('reason', ''))}", flush=True)
    for q in legs:
        mode = q["mode"] or "unknown feed"
        fields = []
        for name in ("bid", "ask", "last"):
            value = q[name]
            feed = q[name + "_feed"]
            text = "unavailable" if value is None else str(value)
            if value is not None and feed and feed != mode:
                text += f" ({feed} tick)"
            fields.append(f"{name}={text}")
        status = mode if q["complete"] else f"{mode}, incomplete"
        print(f"  {q['alias']} {q['local'] or ''} [{status}] {' '.join(fields)}")
    blocks = record.get("execution_blocks", [])
    if blocks or record.get("action", "blocked") == "blocked":
        print("  Execution BLOCKED — " + "; ".join(blocks or [record.get("reason", "unavailable")]))
    else:
        print("  Market-data checks passed.")
