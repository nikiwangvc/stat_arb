"""One HO Jan/Feb 2027 margin preview on TWS Demo. No executable-order mode."""
import argparse
import json
import math
import sys
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

import yaml
from ibapi.contract import ComboLeg, Contract
from ibapi.order import Order

from check_ibkr_futures import FuturesProbe, run_probe

ROOT = Path(__file__).resolve().parents[1]
ACCOUNT = "DU006"
MONTHS = ("202701", "202702")
DEMO_LABELS = {"interactive brokers tws demo system", "interactive brokers demo system",
               "tws demo system", "demo system", "free trial", "free trial demo"}


def build_preview(contracts):
    bag = Contract()
    bag.symbol, bag.secType, bag.currency, bag.exchange = "HO", "BAG", "USD", "NYMEX"
    bag.comboLegs = []
    for month, action in zip(MONTHS, ("BUY", "SELL")):
        details = contracts[month]
        c = details.contract
        if ((c.symbol, c.tradingClass, c.secType, c.currency, c.exchange) !=
                ("HO", "HO", "FUT", "USD", "NYMEX") or c.conId <= 0 or
                details.contractMonth != month or Decimal(c.multiplier) != 42000):
            raise ValueError(f"unexpected HO contract details for {month}")
        leg = ComboLeg()
        leg.conId, leg.action, leg.ratio, leg.exchange = c.conId, action, 1, "NYMEX"
        bag.comboLegs.append(leg)
    if bag.comboLegs[0].conId == bag.comboLegs[1].conId:
        raise ValueError("duplicate conIds")
    order = Order()
    order.account, order.orderRef = ACCOUNT, "HO-JanFeb-whatif-only"
    order.action, order.totalQuantity, order.tif = "BUY", Decimal(1), "DAY"
    order.orderType, order.lmtPrice = "LMT", .0400  # Illustrative USD/gallon spread debit.
    order.whatIf = True
    order.transmit = True  # TWS requires this to deliver the non-executing WhatIf request.
    return bag, order


def estimate(value):
    try:
        n = float(value)
        return n if math.isfinite(n) and abs(n) < 1e100 else None
    except (TypeError, ValueError):
        return None


class Preview(FuturesProbe):
    def __init__(self, legs, label, output):
        super().__init__(legs)
        self.roots = {7001: "HO"}
        self.pending = {**self.roots, "identity": "managed accounts and TWS environment"}
        self.label, self.output = label, output
        self.contracts = {}
        self.account_type = None
        self.sent = self.success = False

    def log(self, event, **fields):
        line = json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(), event=event, **fields))
        print(line, flush=True)
        self.output.write(line + "\n")
        self.output.flush()

    def managedAccounts(self, accountsList):
        super().managedAccounts(accountsList)
        self.log("managed accounts", accounts=self.accounts)
        if self.accounts != ACCOUNT:
            self.log("account mismatch", expected=ACCOUNT, received=self.accounts)
            if self.sent:
                raise RuntimeError("accessible accounts changed during preview")
            self.pending.pop("identity", None)
            return
        self.reqAccountUpdates(True, ACCOUNT)

    def updateAccountValue(self, key, val, currency, accountName):
        if accountName != ACCOUNT:
            raise RuntimeError("unexpected account in account updates")
        if key == "AccountType":
            self.account_type = val

    def accountDownloadEnd(self, accountName):
        if accountName != ACCOUNT:
            raise RuntimeError("unexpected account in account download")
        self.log("environment evidence", account_type=self.account_type, operator_read_tws_label=self.label)
        self.pending.pop("identity", None)

    def eligible_month(self, root, month):
        return month in MONTHS

    def request_selected(self, index, details, expiry):
        self.pending.pop(index)
        self.contracts[details.contractMonth] = details
        c = details.contract
        self.log("contract", local=c.localSymbol, month=details.contractMonth, expiry=str(expiry),
                 exchange=c.exchange, multiplier=c.multiplier, conId=c.conId)

    def msgLoopTmo(self):
        if self.pending or self.sent:
            return
        if set(self.contracts) != set(MONTHS):
            raise RuntimeError("January/February contract verification incomplete")
        bag, order = build_preview(self.contracts)
        self.log("local ticket verified", quantity=str(order.totalQuantity), limit=order.lmtPrice,
                 route=bag.exchange, legs=[dict(conId=l.conId, action=l.action, ratio=l.ratio)
                                           for l in bag.comboLegs])
        if self.accounts != ACCOUNT:
            raise RuntimeError(f"Expected sole managed account {ACCOUNT}; TWS returned {self.accounts}")
        if ((self.label or "").casefold() not in DEMO_LABELS and
                (self.account_type or "").casefold() not in DEMO_LABELS | {"demo"}):
            raise RuntimeError("TWS Demo environment unverified; confirm the displayed TWS environment label")
        self.log("WhatIf request", account=order.account, order_id=self.order_id, whatIf=order.whatIf,
                 quantity=str(order.totalQuantity), limit=order.lmtPrice, route=bag.exchange,
                 legs=[dict(conId=l.conId, action=l.action, ratio=l.ratio) for l in bag.comboLegs])
        self.sent = True
        self.pending[self.order_id] = "WhatIf response"
        self.placeOrder(self.order_id, bag, order)

    def error(self, reqId, errorTime, errorCode, errorString, advancedOrderRejectJson=""):
        self.log("IBKR message", request=reqId, code=errorCode, message=errorString,
                 details=advancedOrderRejectJson)
        super().error(reqId, errorTime, errorCode, errorString, advancedOrderRejectJson)

    def openOrder(self, orderId, contract, order, orderState):
        if not self.sent or orderId != self.order_id:
            return
        expected, ticket = build_preview(self.contracts)
        def legs(bag):
            return [(l.conId, l.action, l.ratio, l.exchange) for l in bag.comboLegs or []]
        if (not order.whatIf or order.account != ACCOUNT or order.orderRef != ticket.orderRef
                or contract.secType != "BAG" or contract.exchange != expected.exchange
                or legs(contract) != legs(expected) or order.totalQuantity != 1 or order.action != "BUY"
                or order.orderType != "LMT" or order.lmtPrice != ticket.lmtPrice):
            raise RuntimeError("unexpected WhatIf response identity or ticket")
        fields = {name: estimate(getattr(orderState, name)) for name in (
            "initMarginBefore", "initMarginChange", "initMarginAfter", "maintMarginBefore",
            "maintMarginChange", "maintMarginAfter", "commissionAndFees",
            "minCommissionAndFees", "maxCommissionAndFees")}
        self.log("WhatIf response", status=orderState.status, margin_currency=orderState.marginCurrency,
                 fee_currency=orderState.commissionAndFeesCurrency, warning=orderState.warningText,
                 rejection=orderState.rejectReason, **fields)
        self.success = (orderState.status in ("PreSubmitted", "Submitted") and not orderState.rejectReason
                        and all(fields[k] is not None for k in ("initMarginChange", "maintMarginChange")))
        self.pending.pop(orderId, None)
        self.disconnect()

    def report(self):
        self.log("result", preview_requested=self.sent, margin_preview_confirmed=self.success,
                 outstanding=list(self.pending.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tws-label", help="Demo environment label visually verified in the current TWS window")
    args = parser.parse_args()
    config = yaml.safe_load((ROOT / "config/pairs.yaml").read_text())
    path = ROOT / "results/ibkr_demo/ho_whatif.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as output:
        probe = Preview(config["legs"], args.tws_label, output)
        failed = run_probe(probe)
        return int(failed or not probe.success)


if __name__ == "__main__":
    sys.exit(main())
