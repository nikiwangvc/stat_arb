"""Resolve configured futures legs and sample read-only IBKR quotes on macOS."""

import math
import signal
import sys
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import yaml
from ibapi.contract import Contract

from check_ibkr import Probe, deadline


EXCHANGES = {"HO": "NYMEX", "ZW": "CBOT", "ZS": "CBOT"}
LEGS = ("HO", "HO2", "ZW", "ZS")
FIELDS = {1: "bid", 2: "ask", 4: "last", 66: "bid", 67: "ask", 68: "last"}
MODES = {1: "live", 2: "frozen", 3: "delayed", 4: "delayed frozen"}


class FuturesProbe(Probe):
    def __init__(self, legs):
        super().__init__()
        self.legs = legs
        self.today = datetime.now(ZoneInfo("America/New_York")).date()
        self.roots = dict(enumerate(EXCHANGES, 1))
        self.chains = {root: {} for root in EXCHANGES}
        self.pending = dict(self.roots)
        self.quotes = {}
        self.failed = False

    def nextValidId(self, orderId):
        if self.order_id is not None:
            return
        super().nextValidId(orderId)
        signal.signal(signal.SIGALRM, query_deadline)
        signal.alarm(40)
        print(f"TWS connected. Selecting contracts for {self.today} (New York).")
        self.reqMarketDataType(3)  # TWS prefers live if entitled, otherwise delayed.
        for req_id, root in self.roots.items():
            contract = Contract()
            contract.symbol = root
            contract.secType = "FUT"
            contract.currency = "USD"
            contract.exchange = EXCHANGES[root]
            self.reqContractDetails(req_id, contract)

    def contractDetails(self, reqId, details):
        self.chains[self.roots[reqId]][details.contract.conId] = details

    def contractDetailsEnd(self, reqId):
        root = self.roots[reqId]
        if self.pending.pop(reqId, None) is None:
            return
        expiries = {}
        for details in self.chains[root].values():
            contract = details.contract
            if contract.tradingClass != root or not self.eligible_month(root, details.contractMonth):
                continue
            raw = details.realExpirationDate or contract.lastTradeDateOrContractMonth
            try:
                expiry = datetime.strptime(raw, "%Y%m%d").date()
            except ValueError:
                print(f"ERROR: {root} {contract.localSymbol} lacks an exact expiration: {raw!r}")
                self.failed = True
                return
            expiries.setdefault(expiry, []).append(details)

        print(f"{root}: resolved {sum(map(len, expiries.values()))} outright contracts.")
        for index, alias in enumerate(LEGS, 101):
            leg = self.legs[alias]
            if leg["symbol"] != root:
                continue
            cutoff = self.today + timedelta(days=leg["roll_days"])
            eligible = sorted(expiry for expiry in expiries if expiry > cutoff)
            rank = leg["rank"]
            if len(eligible) < rank or len(expiries[eligible[rank - 1]]) != 1:
                print(f"ERROR: {alias} cannot resolve a unique rank {rank} expiring after {cutoff}.")
                self.failed = True
                continue
            expiry = eligible[rank - 1]
            details = expiries[expiry][0]
            c = details.contract
            print(f"{alias}: {c.symbol} {c.localSymbol} month={details.contractMonth} "
                  f"expires={expiry} exchange={c.exchange} multiplier={c.multiplier} "
                  f"conId={c.conId} (rank {rank} after {cutoff})")
            self.pending[index] = alias
            self.quotes[index] = {"alias": alias}
            self.request_selected(index, details, expiry)

    def eligible_month(self, root, month):
        return True

    def request_selected(self, index, details, expiry):
        self.reqMktData(index, details.contract, "", True, False, [])

    def marketDataType(self, reqId, marketDataType):
        self.quotes[reqId]["mode"] = MODES.get(marketDataType, "unknown")

    def tickPrice(self, reqId, tickType, price, attrib):
        if tickType in FIELDS:
            quote = self.quotes[reqId]
            quote[FIELDS[tickType]] = price if math.isfinite(price) and price not in (-1, 0) else None
            if tickType >= 66:
                quote.setdefault("mode", "delayed")

    def tickSnapshotEnd(self, reqId):
        self.pending.pop(reqId, None)

    def error(self, reqId, errorTime, errorCode, errorString, advancedOrderRejectJson=""):
        if reqId not in self.roots and reqId not in self.quotes:
            return super().error(reqId, errorTime, errorCode, errorString, advancedOrderRejectJson)
        print(f"IBKR {errorCode} ({self.pending.get(reqId, reqId)}, request {reqId}): {errorString}")
        if errorCode not in (10090, 10167):  # Partial subscription or delayed-data notice
            self.pending.pop(reqId, None)
            self.failed = True

    def msgLoopTmo(self):
        if not self.pending:
            self.disconnect()

    def report(self):
        for quote in self.quotes.values():
            alias = quote["alias"]
            fields = {name: quote.get(name) for name in ("bid", "ask", "last")}
            available = any(value is not None for value in fields.values())
            mode = quote.get("mode", "unconfirmed") if available else "unavailable"
            prices = " ".join(
                f"{name}={value if value is not None else 'unavailable'}"
                for name, value in fields.items()
            )
            print(f"{alias} quotes: {mode}  {prices}")
            if not available:
                self.failed = True


def query_deadline(signum, frame):
    raise RuntimeError("Timed out after 40 seconds waiting for futures data.")


def run_probe(probe):
    signal.signal(signal.SIGALRM, deadline)
    signal.alarm(10)
    try:
        probe.connect("127.0.0.1", 7497, clientId=72)
        if probe.isConnected():
            probe.run()
        if probe.pending:
            raise RuntimeError("TWS disconnected with requests outstanding.")
    except (OSError, RuntimeError) as exc:
        print(f"ERROR: {exc} Outstanding: {list(probe.pending.values())}", file=sys.stderr)
        probe.failed = True
    finally:
        signal.alarm(0)
        probe.disconnect()
        probe.report()
    return int(probe.failed)


def main():
    config = Path(__file__).resolve().parents[1] / "config/pairs.yaml"
    return run_probe(FuturesProbe(yaml.safe_load(config.read_text())["legs"]))


if __name__ == "__main__":
    sys.exit(main())
