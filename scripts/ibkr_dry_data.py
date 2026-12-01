"""Read-only TWS data collector. The research runner invokes this in the ibapi environment."""
import json
import sys
import time
from contextlib import redirect_stdout
from datetime import datetime, timezone

from check_ibkr_futures import FIELDS, FuturesProbe, run_probe


class DryData(FuturesProbe):
    def __init__(self, legs, months, *, history=True, defer_quotes=False):
        super().__init__(legs)
        self.defer_quotes = defer_quotes
        self.selected_contracts = {}
        self.history = history
        self.months = months
        self.extra_requests = {}

    def eligible_month(self, root, month):
        return len(month) == 6 and month[4:] in self.months[root]

    def request_selected(self, index, details, expiry):
        c = details.contract
        q = self.quotes[index]
        q.update(symbol=c.symbol, local=c.localSymbol, expiry=str(expiry), conId=c.conId,
                 exchange=c.exchange, currency=c.currency, sec_type=c.secType, month=details.contractMonth,
                 multiplier=c.multiplier, tick=details.minTick, magnifier=details.priceMagnifier,
                 bars={}, errors=[])
        self.extra_requests[index + 100] = self.extra_requests[index + 200] = index
        self.selected_contracts[index] = c
        self.pending.pop(index)
        if self.history:
            self.pending[index + 100] = q["alias"] + " historical TRADES"
            end = datetime.now(timezone.utc).strftime("%Y%m%d-00:00:00")
            self.reqHistoricalData(index + 100, c, end, "2 W", "30 mins", "TRADES", 0, 2, False, [])
        if not self.defer_quotes:
            self.request_quotes(index)

    def request_quotes(self, index):
        c = self.selected_contracts[index]
        q = self.quotes[index]
        self.pending[index] = q["alias"]
        self.reqMktData(index, c, "", True, False, [])
        # Snapshot BBO fields have no exchange timestamp. A BidAsk tick supplies one.
        self.pending[index + 200] = q["alias"] + " timestamped BBO"
        self.reqTickByTickData(index + 200, c, "BidAsk", 0, True)

    def historicalData(self, reqId, bar):
        if float(bar.volume) > 0:
            self.quotes[reqId - 100]["bars"][int(bar.date)] = bar.close

    def historicalDataEnd(self, reqId, start, end):
        self.pending.pop(reqId, None)
        self.quotes[reqId - 100]["history_complete"] = True

    def tickByTickBidAsk(self, reqId, time, bidPrice, askPrice, bidSize, askSize, tickAttribBidAsk):
        if reqId in self.pending:
            self.quotes[reqId - 200]["bbo"] = [time, bidPrice, askPrice]
            self.quotes[reqId - 200]["bbo_size"] = [str(bidSize), str(askSize)]
            self.pending.pop(reqId)
            self.cancelTickByTickData(reqId)

    def tickPrice(self, reqId, tickType, price, attrib):
        super().tickPrice(reqId, tickType, price, attrib)
        if tickType in FIELDS:
            self.quotes[reqId][FIELDS[tickType] + "_received"] = time.time()
            self.quotes[reqId][FIELDS[tickType] + "_feed"] = "delayed" if tickType >= 66 else "live"

    def tickSize(self, reqId, tickType, size):
        if tickType in (69, 70):  # IBKR delayed bid size / delayed ask size
            self.quotes[reqId]["delayed_bid_size" if tickType == 69 else "delayed_ask_size"] = str(size)

    def tickString(self, reqId, tickType, value):
        if tickType in (45, 88) and value.isdigit():
            self.quotes[reqId]["last_time"] = int(value)
            self.quotes[reqId]["time_feed"] = "delayed" if tickType == 88 else "live"

    def error(self, reqId, errorTime, errorCode, errorString, advancedOrderRejectJson=""):
        if reqId in self.extra_requests:
            q = self.quotes[self.extra_requests[reqId]]
            q["errors"].append(f"{self.pending.get(reqId, reqId)}: IBKR {errorCode} {errorString}")
            if errorCode != 2188:  # Older completed bars may still follow this notice.
                self.pending.pop(reqId, None)
            return
        if reqId in self.quotes and errorCode not in (10090, 10167):
            self.quotes[reqId]["errors"].append(f"snapshot: IBKR {errorCode} {errorString}")
            self.quotes[reqId]["snapshot_error"] = True
        super().error(reqId, errorTime, errorCode, errorString, advancedOrderRejectJson)

    def tickSnapshotEnd(self, reqId):
        super().tickSnapshotEnd(reqId)
        self.quotes[reqId]["snapshot_complete"] = True


if __name__ == "__main__":
    settings = json.load(sys.stdin)
    probe = DryData(settings["legs"], settings["months"])
    with redirect_stdout(sys.stderr):
        run_probe(probe)
    json.dump({q["alias"]: q for q in probe.quotes.values()}, sys.stdout)
