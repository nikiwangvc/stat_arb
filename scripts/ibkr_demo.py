"""Preview the two-pair strategy on TWS Demo. Run with .venv/ibkr/bin/python scripts/ibkr_demo.py."""
import argparse
import fcntl
import json
import math
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from zoneinfo import ZoneInfo

import yaml
from ibapi.contract import ComboLeg, Contract
from ibapi.execution import ExecutionFilter
from ibapi.order import Order
from ibapi.order_cancel import OrderCancel

from ibkr_checks import PAPER_ACCOUNT as ACCOUNT, observation, print_monitor, validate_quote
from ibkr_dry_data import DryData

ROOT = Path(__file__).resolve().parents[1]
PAIRS = {"HO_HO2": ("HO", "HO2"), "ZW_ZS": ("ZW", "ZS")}
ROUTES = {"HO_HO2": "NYMEX", "ZW_ZS": "CBOT"}
TERMINAL = {"Filled", "Cancelled", "ApiCancelled", "Inactive"}
DEFAULT_WINDOW_MINUTES = 60


class _CycleFinished(Exception):
    """Leave ibapi's message loop before its finally block resets the connection."""


def scheduled_day(now, window_minutes):
    if type(window_minutes) is not int or not 1 <= window_minutes <= 180:
        raise RuntimeError("scheduled_window_minutes must be a whole number from 1 to 180")
    local = now.astimezone(ZoneInfo("America/New_York"))
    elapsed_minutes = (local.hour - 21) * 60 + local.minute
    if local.weekday() >= 5 or not 0 <= elapsed_minutes < window_minutes:
        raise ValueError(f"STALE RUN: {local.isoformat()} outside the {window_minutes}-minute window from 9 PM New York")
    return local.date().isoformat()


def usd(value):
    amount = float(value)
    if not math.isfinite(amount) or abs(amount) >= 1e15:
        raise ValueError("missing or invalid broker monetary value")
    return amount


def combo(pair, quotes, lots, reference, *, account=ACCOUNT):
    """Canonical long BAG buys A and sells B; selling the BAG reverses both legs."""
    if account != ACCOUNT:
        raise ValueError("unsupported simulated account")
    if len(quotes) != 2 or len(lots) != 2:
        raise ValueError("two contract legs are required")
    a, b = lots
    if any(type(q) is not int for q in lots) or a*b >= 0 or (pair == "HO_HO2" and a != -b):
        raise ValueError("invalid signed whole-contract hedge")
    count = math.gcd(abs(a), abs(b))
    contract = Contract()
    contract.secType, contract.currency, contract.exchange = "BAG", "USD", ROUTES[pair]
    contract.symbol = quotes[0]["symbol"]
    contract.comboLegs = []
    net = Decimal(0)
    stamps = []
    for alias, q, signed, action in zip(PAIRS[pair], quotes, lots, ("BUY", "SELL")):
        root = "HO" if alias == "HO2" else alias
        if (q["symbol"] != root or q["exchange"] != contract.exchange or q["currency"] != "USD"
                or q["sec_type"] != "FUT" or q.get("mode") not in ("live", "delayed") or q["conId"] <= 0
                or float(q["multiplier"]) != (42000 if root == "HO" else 5000)
                or q["tick"] != (.0001 if root == "HO" else .0025)
                or q["magnifier"] != (1 if root == "HO" else 100)):
            raise ValueError("unexpected leg, units, route or feed")
        stamps.extend(validate_quote(q, time.time(), verified_account=account))
        leg = ComboLeg()
        leg.action, leg.ratio = action, abs(signed)//count
        leg.conId, leg.exchange = q["conId"], q["exchange"]
        contract.comboLegs.append(leg)
        px = Decimal(str(q["ask"] if signed > 0 else q["bid"]))
        if q["mode"] == "delayed":
            size = Decimal(q.get("delayed_ask_size" if signed > 0 else "delayed_bid_size", "0"))
        else:
            size = Decimal(q["bbo_size"][1 if signed > 0 else 0])
        if not size.is_finite() or not abs(signed) <= size < 10**10:
            raise ValueError("insufficient verified top-of-book quantity")
        if not px.is_finite() or px <= 0 or px % (Decimal(str(q["tick"])) * q["magnifier"]):
            raise ValueError("invalid or off-tick executable leg price")
        net += (1 if action == "BUY" else -1) * leg.ratio * px
    if quotes[0]["mode"] != quotes[1]["mode"]:
        raise ValueError("inconsistent market data types across legs")
    if quotes[0]["conId"] == quotes[1]["conId"] or max(stamps)-min(stamps) > 60:
        raise ValueError("duplicate legs or asynchronous observations")
    order = Order()
    order.account, order.orderRef = account, reference
    order.action = "BUY" if a > 0 else "SELL"
    order.orderType, order.lmtPrice, order.totalQuantity = "LMT", float(net), Decimal(count)
    order.tif, order.transmit = "IOC", True
    return contract, order


class Journal:
    def __init__(self, file):
        self.file = file
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        file.seek(0)
        self.claims, self.unresolved, self.owned = set(), set(), {}
        self.scheduled_days = set()
        for line in file:
            self.apply(json.loads(line))

    def apply(self, row):
        if row["event"] == "scheduled_start":
            self.scheduled_days.add(row["day"])
        elif row["event"] == "sending":
            self.claims.add(row["ref"])
            self.unresolved.add(row["ref"])
        elif row["event"] == "expired_before_send":
            self.unresolved.remove(row["ref"])
        elif row["event"] == "reconciled":
            self.unresolved.remove(row["ref"])
            # Never adopt a position from the retired manual connectivity test.
            if not row["ref"].startswith("manual-"):
                self.owned[row["pair"]] = row["positions"]

    def log(self, event, **fields):
        row = dict(time=datetime.now(timezone.utc).isoformat(), event=event, **fields)
        self.file.write(json.dumps(row, allow_nan=False) + "\n")
        self.file.flush()
        os.fsync(self.file.fileno())
        self.apply(row)


class Demo(DryData):
    def __init__(self, config, months, journal, simulate, pair, *, confirmed_account=None):
        if simulate and (confirmed_account != ACCOUNT or (pair is not None and pair not in PAIRS)):
            raise ValueError("confirmed paper account and strategy pair required")
        super().__init__(config, months, defer_quotes=True)
        self.scheduled_date = None
        self.confirmed_account = confirmed_account
        self.expected_account = ACCOUNT
        self.journal, self.simulate, self.pair = journal, simulate, pair
        if pair:
            self.roots = {i: root for i, root in self.roots.items() if root in PAIRS[pair]}
            self.pending = dict(self.roots)
        self.phase = "history"
        self.signals = {}
        self.candidates = []
        self.cycle_ok = True
        self.ready = set()
        self.positions, self.open_orders, self.values = {}, set(), {}
        self.reference = None
        self.active = None
        self.fills = {}
        self.costs = set()
        self.ok = False
        self.summary_id = 809
        self.next_id = 0
        self.started = False

    def account(self, name):
        if name != self.expected_account:
            raise ValueError("account identity mismatch or another account accessible")

    def managedAccounts(self, accountsList):
        self.account(accountsList.strip())
        self.accounts = self.expected_account
        self.ready.add("identity")
        self.start()

    def nextValidId(self, orderId):
        self.next_id = max(self.next_id, orderId)
        self.handshake_id = orderId
        self.start()

    def start(self):
        if self.started or not self.accounts or not hasattr(self, "handshake_id"):
            return
        self.started = True
        super().nextValidId(self.handshake_id)
        signal.alarm(0)
        self.until = time.monotonic() + 45
        self.reqPnL(910, self.expected_account, "")
        if self.scheduled_date:
            self.inventory()
        self.reqExecutions(911, ExecutionFilter())

    def inventory(self):
        self.ready.difference_update(("funds", "orders", "positions"))
        self.positions.clear()
        self.open_orders.clear()
        self.values.clear()
        self.reqPositions()
        self.reqAllOpenOrders()
        self.summary_id += 1
        self.reqAccountSummary(self.summary_id, "All", "NetLiquidation,AvailableFunds")

    def accountSummary(self, reqId, account, tag, value, currency):
        self.account(account)
        if reqId == self.summary_id and currency == "USD":
            self.values[tag] = usd(value)

    def accountSummaryEnd(self, reqId):
        if reqId == self.summary_id:
            self.ready.add("funds")

    def position(self, account, contract, position, avgCost):
        self.account(account)
        key = str(contract.conId)
        if position:
            self.positions[key] = str(position.normalize())
        else:
            self.positions.pop(key, None)
        self.journal.log("position", conId=contract.conId, lots=str(position), avg_cost=avgCost)

    def positionEnd(self):
        self.ready.add("positions")

    def pnl(self, reqId, dailyPnL, unrealizedPnL, realizedPnL):
        values = [v if abs(v) < 1e15 else None for v in (dailyPnL, unrealizedPnL, realizedPnL)]
        self.journal.log("simulated_account_pnl", daily=values[0], unrealized=values[1], realized=values[2])
        self.ready.add("pnl")

    def execDetails(self, reqId, contract, execution):
        self.account(execution.acctNumber)
        if (self.active is not None and execution.orderId == self.active and execution.clientId == 73
                and execution.orderRef == self.reference and contract.secType == "FUT"):
            if execution.side not in ("BOT", "SLD"):
                raise ValueError("unrecognized execution direction")
            sign = 1 if execution.side == "BOT" else -1
            self.fills[execution.execId] = (str(contract.conId), sign * execution.shares)
        self.journal.log("execution", exec_id=execution.execId, ref=execution.orderRef,
                         order_id=execution.orderId, time_ib=execution.time, conId=contract.conId,
                         sec_type=contract.secType, side=execution.side,
                         lots=str(execution.shares), price=execution.price)

    def execDetailsEnd(self, reqId):
        self.ready.add("executions")

    def commissionAndFeesReport(self, commissionAndFeesReport):
        r = commissionAndFeesReport
        if r.currency == "USD" and abs(r.commissionAndFees) < 1e15:
            self.costs.add(r.execId)
        self.journal.log("cost", exec_id=r.execId, commission=r.commissionAndFees, currency=r.currency,
                         realized_pnl=r.realizedPNL if abs(r.realizedPNL) < 1e15 else None)

    def orderStatus(self, orderId, status, filled, remaining, avgFillPrice, *args):
        self.journal.log("status", order_id=orderId, status=status, filled=str(filled),
                         remaining=str(remaining), avg_fill=avgFillPrice)
        if orderId == self.active and len(args) >= 4 and args[3] == 73:
            if self.simulate:
                print(f"TWS order {orderId}: {status}; filled={filled}, remaining={remaining}, average={avgFillPrice}", flush=True)
            if status in TERMINAL:
                self.terminal_status = status
                self.filled = filled
                if self.phase != "reconcile":
                    self.phase = "reconcile"
                    self.until = time.monotonic() + 12
                    self.cancelPositions()
                    self.positions.clear()
                    self.reqPositions()
                    self.open_orders.clear()
                    self.reqAllOpenOrders()
                    self.reqExecutions(912, ExecutionFilter())
                    self.ready.difference_update(("orders", "positions", "executions"))
            elif filled and remaining:
                self.cancel_remainder()

    def cancel_remainder(self):
        if self.phase == "working":
            self.phase = "cancel"
            self.until = time.monotonic() + 12
            self.journal.log("cancel_requested", order_id=self.active)
            self.cancelOrder(self.active, OrderCancel())

    def openOrder(self, orderId, contract, order, orderState):
        self.account(order.account)
        self.next_id = max(self.next_id, orderId + 1)
        if self.phase == "whatif" and orderId == self.preview_id:
            if (not order.whatIf or order.orderRef != self.reference or orderState.warningText
                    or orderState.rejectReason or orderState.status not in ("PreSubmitted", "Submitted")
                    or orderState.marginCurrency != "USD" or orderState.commissionAndFeesCurrency != "USD"):
                raise ValueError("TWS did not confirm a clean USD combo margin preview")
            expected_c, expected_o = self.check_send()
            def legs(bag):
                return [(l.conId, l.action, l.ratio, l.exchange) for l in bag.comboLegs]
            if (contract.secType != "BAG" or contract.exchange != expected_c.exchange or contract.currency != expected_c.currency
                    or legs(contract) != legs(expected_c) or order.action != expected_o.action
                    or order.orderType != "LMT" or order.tif != "IOC"
                    or order.lmtPrice != expected_o.lmtPrice or order.totalQuantity != expected_o.totalQuantity):
                raise ValueError("broker preview differs from requested exchange combo")
            margin = max(0., usd(orderState.initMarginChange), usd(orderState.maintMarginChange))
            fee = usd(orderState.commissionAndFees)
            if fee < 0:
                raise ValueError("unverified commission estimate")
            self.preview_limit = order.lmtPrice
            self.preview_fee = fee
            self.required = margin + fee
            self.journal.log("margin_preview", ref=self.reference, required_usd=self.required)
            self.phase = "pre_refresh"
        elif not order.whatIf and orderState.status not in TERMINAL:
            self.open_orders.add(orderId)

    def openOrderEnd(self):
        self.ready.add("orders")

    def check_inventory(self):
        self.account(self.accounts)
        if not {"funds","positions","orders","executions"} <= self.ready:
            raise ValueError("broker inventory incomplete")
        if self.journal.unresolved or self.open_orders:
            raise ValueError("outstanding order or unreconciled journal reservation")
        owned = {k: Decimal(str(v)) for p in self.journal.owned.values() for k,v in p.items() if v}
        actual = {k: Decimal(v) for k,v in self.positions.items()}
        if actual != owned:
            raise ValueError("broker positions differ from strategy-owned positions; manual reconciliation required")
        if min(self.values["AvailableFunds"], self.values["NetLiquidation"]) <= 0:
            raise ValueError("positive USD available funds and equity required")

    def keyboardInterrupt(self):
        self.cancel_remainder()
        raise RuntimeError("interrupted; check journal and broker inventory")

    def research(self, signals=None):
        quotes = {q["alias"]: q for q in self.quotes.values()}
        payload = dict(quotes=quotes, pair=self.pair, scheduled_date=self.scheduled_date, verified_account=self.accounts, signals=signals, nav=self.values.get("NetLiquidation", 0),
                       funds=self.values.get("AvailableFunds", 0))
        if signals is not None:
            payload["quotes"] = {a: {k:v for k,v in q.items() if k != "bars"} for a,q in quotes.items()}
        result = subprocess.run([ROOT/".venv/bin/python", "-m", "scripts.ibkr_demo_plan"], cwd=ROOT,
                                input=json.dumps(payload),
                                text=True, stdout=subprocess.PIPE, timeout=45, check=True)
        return json.loads(result.stdout), quotes

    def evaluate_signals(self):
        self.signal_day = datetime.now(timezone.utc).date()
        self.signals, quotes = self.research()
        for pair, record in self.signals.items():
            action = record.get("action")
            owned = self.journal.owned.get(pair)
            ref = f"stat-{pair}-{record.get('bar')}-{action}"
            candidate = ((action == "enter" and not owned) or (action == "exit" and owned))
            ids = {str(quotes.get(alias, {}).get("conId")) for alias in PAIRS[pair]}
            wrong_exit = action == "exit" and owned and set(owned) != ids
            needed = candidate and not wrong_exit and ref not in self.journal.claims and not self.journal.unresolved
            state = record.get("state", "DATA UNAVAILABLE")
            detail = record.get("signal_reason", record.get("reason", ""))
            if self.journal.unresolved or wrong_exit:
                detail += "; broker reconciliation required"
            elif ref in self.journal.claims:
                detail += "; already attempted"
            outcome = "ORDER CHECK" if needed else "NO TRADE"
            print(f"{pair}: {outcome} — {state} — {detail}", flush=True)
            self.journal.log("signal", pair=pair, outcome=outcome,
                             contracts=[observation(a, quotes.get(a, {})) for a in PAIRS[pair]],
                             **{k:v for k,v in record.items() if k != "covariance"})
            if needed:
                self.candidates.append(pair)
            if action == "blocked" or self.journal.unresolved or wrong_exit:
                self.cycle_ok = False
        self.next_pair()

    def next_pair(self):
        if not self.candidates:
            self.ok = self.cycle_ok
            self.phase = "finished"
            return
        self.pair = self.candidates.pop(0)
        self.active = None
        self.fills.clear()
        self.costs.clear()
        self.preview_fee = 0.
        self.phase = "collect"
        self.until = time.monotonic() + 45
        if self.summary_id > 809:
            self.cancelAccountSummary(self.summary_id)
            self.cancelPositions()
        self.inventory()
        for index, q in self.quotes.items():
            if q["alias"] in PAIRS[self.pair]:
                self.request_quotes(index)

    def plan(self):
        print(f"Verified demo account {self.accounts}; available USD {self.values.get('AvailableFunds', 'unavailable')}; "
              f"{len(self.positions)} position(s), {len(self.open_orders)} open order(s).", flush=True)
        decisions, quotes = self.research(self.signals)
        self.journal.log("inventory", positions=self.positions, open_orders=sorted(self.open_orders),
                         usd=self.values, completed=sorted(self.ready))
        for pair, record in decisions.items():
            observations = [observation(a, quotes.get(a, {})) for a in PAIRS[pair]]
            self.journal.log("execution_check", pair=pair, contracts=observations, **record)
            print_monitor(pair, record, observations)
        for pair, record in decisions.items():
            if self.pair and pair != self.pair:
                continue
            if record.get("action") not in ("enter", "exit"):
                continue
            legs = [quotes[a] for a in PAIRS[pair]]
            ids = [str(q["conId"]) for q in legs]
            owned = self.journal.owned.get(pair, {})
            if record["action"] == "exit" and not owned:
                continue
            ref = f"stat-{pair}-{record['bar']}-{record['action']}"
            if ref in self.journal.claims and ref not in self.journal.unresolved:
                print(f"{ref}: already attempted")
                continue
            if record["action"] == "enter":
                if owned:
                    raise ValueError("existing exposure; refusing to add or reverse")
                lots = record["lots"]
            else:
                if set(ids) != set(owned):
                    raise ValueError("outgoing contracts require manual reconciliation")
                lots = [-int(owned[k]) for k in ids]
            c, order = combo(pair, legs, lots, ref)
            intent = dict(pair=pair, ref=ref, action=order.action, lots=lots, conIds=ids,
                          route=c.exchange, limit=order.lmtPrice, bundles=int(order.totalQuantity))
            self.journal.log("intent", **intent)
            print("INTENDED", json.dumps(intent), flush=True)
            self.check_inventory()
            if self.simulate:
                self.reference, self.legs, self.lots, self.record = ref, legs, lots, record
                self.begin_preview()
                return
        self.cycle_ok &= all(d.get("action") != "blocked" for d in decisions.values())
        self.next_pair()

    def begin_preview(self):
        c, order = self.check_send()
        self.preview_id = self.next_id
        self.next_id += 1
        self.phase = "whatif"
        self.until = time.monotonic() + 20
        order.whatIf = True
        self.placeOrder(self.preview_id, c, order)

    def check_scheduled_bar(self):
        if self.scheduled_date:
            day = scheduled_day(datetime.now(timezone.utc), self.window_minutes)
            if day != self.scheduled_date or self.record["bar"] != day:
                raise ValueError("STALE RUN: scheduled cycle or completed signal bar is stale")

    def check_send(self):
        self.check_inventory()
        if not self.isConnected() or not self.simulate or self.reference in self.journal.claims:
            raise ValueError("simulation interlock closed or ticket previously attempted")
        if self.confirmed_account != ACCOUNT or self.record["action"] not in ("enter", "exit"):
            raise ValueError("strategy signal and explicit paper account confirmation required")
        if self.pair == "ZW_ZS" and self.record["action"] == "enter" and self.record["bar"] <= "2026-12-03":
            raise ValueError("revised grain budget applies only to entry bars after 2026-12-03")
        settings = yaml.safe_load((ROOT/"config/ibkr_demo.yaml").read_text())
        self.window_minutes = settings.pop("scheduled_window_minutes", DEFAULT_WINDOW_MINUTES)
        if settings != {"simulation_enabled": True, "allowlisted_account": ACCOUNT}:
            raise ValueError("strategy simulation interlock closed")
        self.check_scheduled_bar()
        c, order = combo(self.pair, self.legs, self.lots, self.reference, account=self.expected_account)
        funds = self.values["AvailableFunds"]
        if self.signal_day != datetime.now(timezone.utc).date():
            raise ValueError("UTC day changed; refresh completed history")
        if self.record["action"] == "enter":
            gross = sum(abs(n)*max(q["bid"], q["ask"])*float(q["multiplier"])/q["magnifier"]
                        for n,q in zip(self.lots,self.legs))
            share = .7 if self.pair == "HO_HO2" else .3
            if gross + getattr(self, "preview_fee", 0.) > min(self.record["cap_usd"], .8*funds, .8*self.values["NetLiquidation"]*share):
                raise ValueError("gross exposure exceeds collateral limit")
        return c, order

    def advance(self):
        if not self.started or self.phase == "finished":
            return
        expired = time.monotonic() >= self.until
        complete = {"funds", "orders", "positions", "executions"} <= self.ready
        portfolio_ready = not self.scheduled_date or (complete and "pnl" in self.ready)
        if self.phase == "history" and (expired or (not self.pending and portfolio_ready)):
            if self.scheduled_date:
                self.journal.log("scheduled_portfolio", day=self.scheduled_date, account=self.accounts,
                                 positions=self.positions if "positions" in self.ready else None,
                                 open_orders=sorted(self.open_orders) if "orders" in self.ready else None,
                                 usd=self.values, pnl_received="pnl" in self.ready)
            self.evaluate_signals()
        elif self.phase == "collect" and (expired or (not self.pending and complete)):
            if self.pending:
                print("Timed out waiting for", list(self.pending.values()))
            self.plan()
        elif self.phase == "pre_refresh":
            self.phase = "refresh"
            self.ready.discard("identity")
            self.reqManagedAccts()
            self.cancelAccountSummary(self.summary_id)
            self.cancelPositions()
            self.inventory()
        elif self.phase == "refresh" and complete and "identity" in self.ready:
            c, order = self.check_send()
            if self.required > self.values["AvailableFunds"]:
                raise ValueError("insufficient available funds after combo preview")
            if expired or self.preview_limit != order.lmtPrice:
                raise ValueError("previewed limit changed or preflight timed out")
            self.active = self.next_id
            self.next_id += 1
            self.journal.log("sending", ref=self.reference, order_id=self.active, pair=self.pair,
                             account=order.account, limit=order.lmtPrice, feed=self.legs[0]["mode"])
            # A late wake or a slow journal fsync can cross the cutoff after preflight.
            try:
                self.check_scheduled_bar()
            except ValueError as exc:
                self.journal.log("expired_before_send", ref=self.reference, reason=str(exc))
                raise
            self.phase = "working"
            self.until = time.monotonic() + 30
            self.placeOrder(self.active, c, order)
        elif self.phase == "reconcile" and complete:
            before = self.journal.owned.get(self.pair, {})
            ids = [str(q["conId"]) for q in self.legs]
            units = math.gcd(*map(abs, self.lots))
            if self.filled != int(self.filled) or not 0 <= self.filled <= units:
                raise ValueError("invalid terminal bundle count")
            expected = {k: before.get(k,0) + n//units*int(self.filled) for k,n in zip(ids,self.lots)}
            if self.terminal_status == "Filled" and self.filled != units:
                raise ValueError("Filled status disagrees with intended bundle quantity")
            leg_fills = {}
            for key, quantity in self.fills.values():
                leg_fills[key] = leg_fills.get(key, 0) + quantity
            matches = all(leg_fills.get(k, 0) == n - before.get(k, 0) for k,n in expected.items())
            if (not self.open_orders and matches and not (set(leg_fills) - set(ids))
                    and self.fills.keys() <= self.costs
                    and all(Decimal(self.positions.get(k,"0")) == n for k,n in expected.items())):
                self.journal.log("reconciled", ref=self.reference, pair=self.pair,
                                 positions={k:n for k,n in expected.items() if n})
                self.cycle_ok &= self.terminal_status == "Filled"
                self.next_pair()
            elif expired:
                raise ValueError("terminal positions, open orders, executions or costs remain unreconciled")
        elif expired:
            if self.phase == "working":
                self.cancel_remainder()
            else:
                raise ValueError(f"timed out during {self.phase}; verify broker state")

    def msgLoopTmo(self):
        self.advance()
        if self.phase == "finished":
            raise _CycleFinished

    def msgLoopRec(self):
        # Dispatch queued broker updates before evaluating the next step.
        if self.msg_queue.empty():
            self.msgLoopTmo()

    def error(self, reqId, errorTime, errorCode, errorString, advancedOrderRejectJson=""):
        self.journal.log("ibkr", request=reqId, code=errorCode, message=errorString)
        if self.simulate and self.active is not None and reqId == self.active:
            print(f"TWS order {reqId}: IBKR {errorCode}: {errorString}", flush=True)
        if self.phase != "collect" and reqId in (self.active, getattr(self,"preview_id",None)):
            if reqId == self.active and errorCode in (201, 202):
                return
            raise ValueError(f"IBKR {errorCode}: {errorString}; verify broker state")
        super().error(reqId, errorTime, errorCode, errorString, advancedOrderRejectJson)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scheduled", action="store_true", help="enforce launchd timing, bar date and daily claim")
    parser.add_argument("--submit-demo", action="store_true", help="enable simulated strategy orders")
    parser.add_argument("--confirm-account", choices=[ACCOUNT], help="confirm the SIMULATED TRADING account")
    parser.add_argument("--pair", choices=PAIRS, help="evaluate a single strategy pair")
    args = parser.parse_args()
    if args.submit_demo != bool(args.confirm_account):
        parser.error("--submit-demo and --confirm-account DUR408573 must be supplied together")
    settings = yaml.safe_load((ROOT/"config/ibkr_demo.yaml").read_text())
    if settings["allowlisted_account"] != ACCOUNT or (args.submit_demo and settings["simulation_enabled"] is not True):
        parser.error("paper account configuration disallows submission")
    config = yaml.safe_load((ROOT/"config/pairs.yaml").read_text())
    path = ROOT / "results/ibkr_demo" / ACCOUNT / "events.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as file:
        journal = Journal(file)
        day = None
        if args.scheduled:
            try:
                day = scheduled_day(datetime.now(timezone.utc), settings.get("scheduled_window_minutes", DEFAULT_WINDOW_MINUTES))
            except ValueError as exc:
                journal.log("scheduled_skip", reason=str(exc))
                print(f"SKIP: {exc}")
                return 0
            if args.submit_demo and day in journal.scheduled_days:
                journal.log("scheduled_skip", day=day, reason="already ran")
                print(f"SKIP: scheduled cycle already claimed for {day}")
                return 0
            journal.log("scheduled_start" if args.submit_demo else "scheduled_preview",
                        day=day, account=ACCOUNT)
        # Source the research month's roster from the same research interpreter as the dry run.
        months = json.loads(subprocess.check_output([ROOT/".venv/bin/python", "-m", "scripts.ibkr_demo_plan", "--months"],
            cwd=ROOT, timeout=20))
        demo = Demo(config["legs"], months, journal, args.submit_demo, args.pair,
                    confirmed_account=args.confirm_account)
        demo.scheduled_date = day
        return run_session(demo)


def run_session(demo):
    journal = demo.journal
    try:
        from check_ibkr import deadline
        signal.signal(signal.SIGALRM, deadline)
        signal.alarm(10)
        demo.connect("127.0.0.1", 7497, clientId=73)
        if not demo.isConnected():
            raise RuntimeError("TWS connection unavailable; cycle skipped")
        demo.run()
        if demo.phase != "finished":
            raise RuntimeError(f"TWS disconnected during {demo.phase}; cycle stopped")
    except _CycleFinished:
        pass  # EClient.run() has left the decoder loop and disconnected in its finally block.
    except Exception as exc:
        journal.log("blocked", phase=demo.phase, reason=str(exc))
        raise
    finally:
        signal.alarm(0)
        if demo.phase == "working" and demo.isConnected():
            demo.cancel_remainder()
        demo.disconnect()
        if journal.unresolved:
            print("Outcome unresolved. Check executions and positions in TWS; automatic retry blocked.")
        journal.log("disconnected", phase=demo.phase, unresolved=sorted(journal.unresolved))
    return int(not demo.ok)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as exc:
        sys.exit(f"BLOCKED: {exc}")
