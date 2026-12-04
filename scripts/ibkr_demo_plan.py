"""Research-environment side of the demo runner. Reads observations; never connects to TWS."""
import json
import sys
from contextlib import redirect_stdout
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pandas_market_calendars as calendars
import yaml

from backtest.candidates import CALENDARS
from research.two_pair_audit.evaluate import risk_lots
from scripts.ibkr_checks import PAPER_ACCOUNT, validate_quote
from scripts.ibkr_dry_run import PAIRS, ROOT, SOURCE, active_months, preview


def session_open(pair, now):
    calendar = calendars.get_calendar(CALENDARS[pair])
    today = pd.Timestamp(now).normalize()
    schedule = calendar.schedule(today - pd.Timedelta(days=4), today + pd.Timedelta(days=4))
    return calendar.open_at_time(schedule, now)


def plans(data):
    config = yaml.safe_load((ROOT / "config/pairs.yaml").read_text())
    result = {}
    for pair in PAIRS:
        if data.get("pair") and pair != data["pair"]:
            continue
        signals = data.get("signals")
        record = result[pair] = signals[pair].copy() if signals is not None else {}
        try:
            if signals is None:
                record["reason"] = preview(pair, config, data["quotes"], ROOT / SOURCE,
                                           datetime.now(timezone.utc), decision=record, signal_only=True,
                                           scheduled_date=data.get("scheduled_date"))
                if record.get("action") != "enter":
                    record.pop("covariance", None)
                continue
            if data.get("scheduled_date") and not session_open(pair, datetime.now(timezone.utc)):
                raise ValueError("exchange session closed at scheduled execution time")
            aliases = [config["pairs"][pair][k] for k in ("leg_a", "leg_b")]
            legs = [data["quotes"][a] for a in aliases]
            stamps = []
            for q in legs:
                stamps.extend(validate_quote(q, datetime.now(timezone.utc).timestamp(),
                                             verified_account=data.get("verified_account")))
            if legs[0]["mode"] != legs[1]["mode"] or max(stamps) - min(stamps) > 60:
                raise ValueError("leg feeds differ or observations exceed 60s skew")
            if record.get("action") == "enter":
                a, b = [config["legs"][alias] for alias in aliases]
                ratio = record["beta"] * b["price_factor"]/a["price_factor"] * a["multiplier"]/b["multiplier"]
                amounts = [max(q["bid"], q["ask"]) * leg["multiplier"]
                           for leg, q in zip((a, b), [data["quotes"][key] for key in aliases])]
                if not all(np.isfinite(v) and v > 0 for v in amounts):
                    raise ValueError("invalid gross notionals")
                # Existing two-pair primary/secondary scenario B, scaled to demo account equity.
                nav = data["nav"]
                fraction = .7 if pair == "HO_HO2" else .3
                cap = .8 * min(nav * fraction, data["funds"])
                risk = .001 * nav * fraction
                if pair == "ZW_ZS":
                    if data.get("verified_account") != PAPER_ACCOUNT:
                        raise ValueError("grain risk budget requires the verified demo account")
                    risk = 1_000.
                # Cap the search by the unmodified strategy lot count as well as collateral.
                cap = min(cap, (abs(record["research_lots"][0]) + .49) * (amounts[0] + ratio*amounts[1]))
                x, y, why = risk_lots(ratio, np.asarray(record["covariance"]), amounts, risk, cap)
                if not x or not y or any(abs(n)>abs(m) for n,m in zip((x,y), record["research_lots"])):
                    raise ValueError(f"risk sizing blocked ({why})")
                record.update(lots=[record["side"]*x, record["side"]*y], risk_usd=risk, cap_usd=cap)
        except (ValueError, OSError, KeyError, ArithmeticError) as exc:
            record.update(action="blocked", reason=str(exc))
            record.setdefault("execution_blocks", []).append(str(exc))
        record.pop("covariance", None)
    return result


if __name__ == "__main__":
    if sys.argv[1:] == ["--months"]:
        print(json.dumps(active_months()))
        sys.exit(0)
    with redirect_stdout(sys.stderr):
        result = plans(json.load(sys.stdin))
    json.dump(result, sys.stdout, allow_nan=False)
