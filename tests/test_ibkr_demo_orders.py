"""Run with .venv/ibkr/bin/python -m unittest tests.test_ibkr_demo_orders (mock transport)."""
import sys
import tempfile
import time
import unittest
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

try:
    import ibapi
except ImportError:
    raise unittest.SkipTest("run broker tests with the isolated ibapi Python")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from ibkr_demo import ACCOUNT, Demo, Journal, combo


def quotes(pair="HO_HO2"):
    roots = ["HO", "HO"] if pair == "HO_HO2" else ["ZW", "ZS"]
    now = int(time.time())
    return [dict(symbol=root, conId=i, sec_type="FUT", exchange="NYMEX" if root=="HO" else "CBOT",
                 currency="USD", mode="live", multiplier=42000 if root=="HO" else 5000,
                 magnifier=1 if root=="HO" else 100, tick=.0001 if root=="HO" else .0025,
                 snapshot_complete=True, bid=3., ask=3.25, last=3., last_time=now, time_feed="live",
                 bbo=[now,3.,3.25], bbo_size=["20","20"], bid_feed="live", ask_feed="live", last_feed="live")
            for i,root in enumerate(roots, 1)]


class TestDemo(unittest.TestCase):
    def setUp(self):
        self.file = tempfile.TemporaryFile(mode="w+")
        self.addCleanup(self.file.close)
        self.j = Journal(self.file)
        self.d = d = Demo({}, {}, self.j, True, "HO_HO2", confirmed_account=ACCOUNT)
        d.accounts = ACCOUNT
        d.ready = {"orders", "positions", "funds", "executions"}
        d.values = {"AvailableFunds":500000, "NetLiquidation":1000000}
        d.started = True
        d.legs, d.lots, d.reference = quotes(), [1,-1], "stat-HO_HO2-test"
        d.record = dict(action="enter", cap_usd=400000, bar="2026-12-01")
        d.signal_day = datetime.now(timezone.utc).date()
        d.isConnected = Mock(return_value=True)
        d.placeOrder = Mock()
        d.cancelOrder = Mock()
        d.disconnect = Mock()
        d.reqAllOpenOrders = Mock()
        d.reqExecutions = Mock()
        d.reqPositions = Mock()
        d.cancelPositions = Mock()
        d.next_id = 10
        d.until = time.monotonic() + 30
        self.switch = patch("ibkr_demo.yaml.safe_load", return_value=dict(simulation_enabled=True, allowlisted_account=ACCOUNT))
        self.switch.start()
        self.addCleanup(self.switch.stop)

    def test_native_limits_and_hedge(self):
        bag, order = combo("ZW_ZS", quotes("ZW_ZS"), [-4,2], "test")
        self.assertEqual([(l.exchange,l.action,l.ratio) for l in bag.comboLegs],
                         [("CBOT","BUY",2),("CBOT","SELL",1)])
        self.assertEqual((order.account,order.action,order.tif,order.orderType,order.totalQuantity,order.lmtPrice),
                         (ACCOUNT,"SELL","IOC","LMT",2,2.75))

    def test_blocked_market_inputs(self):
        for bad in [dict(mode="delayed"), dict(last_time=1), dict(exchange="SMART"),
                    dict(snapshot_complete=False), dict(bbo_size=["0","0"]), dict(conId=2)]:
            q = quotes()
            q[0].update(bad)
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                combo("HO_HO2", q, [1,-1], "ref")

    def test_no_write_in_preview(self):
        d = self.d
        d.simulate = False
        d.research = Mock(return_value=({"HO_HO2": dict(action="enter", lots=[1,-1], reason="confirmed",bar="today")},
                                        dict(zip(("HO","HO2"), d.legs))))
        d.plan()
        d.placeOrder.assert_not_called()

    def test_simulation_starts_only_with_whatif_and_duplicate_claim_blocks(self):
        d = self.d
        record = dict(action="enter", reason="confirmed", bar="2026-12-01", lots=[1,-1], cap_usd=400000)
        d.research = Mock(return_value=({"HO_HO2":record}, dict(zip(("HO","HO2"), d.legs))))
        d.plan()
        self.assertEqual(d.phase, "whatif")
        self.assertTrue(d.placeOrder.call_args.args[2].whatIf)
        self.j.log("sending", ref=d.reference)
        self.j.log("reconciled", ref=d.reference, pair=d.pair, positions={})
        with self.assertRaises(ValueError):
            d.check_send()

    def test_identity_positions_open_orders_and_switch(self):
        d = self.d
        for accounts in ["", "DU006,U123", "U123", "DU777"]:
            with self.assertRaises(ValueError):
                d.managedAccounts(accounts)
        for field, value in [("positions", {"9":"1"}), ("open_orders", {9}), ("simulate",False),
                             ("values", {"AvailableFunds":-1,"NetLiquidation":1})]:
            with patch.object(d, field, value), self.assertRaises(ValueError):
                d.check_send()
        with patch("ibkr_demo.yaml.safe_load", return_value={}), self.assertRaises(ValueError):
            d.check_send()

    def test_scheduled_send_rechecks_window_and_bar(self):
        d = self.d
        d.scheduled_date = d.record["bar"]
        with patch("ibkr_demo.scheduled_day", side_effect=ValueError("outside submission window")):
            with self.assertRaisesRegex(ValueError, "outside submission window"):
                d.begin_preview()
        d.record["bar"] = "2026-11-30"
        with patch("ibkr_demo.scheduled_day", return_value=d.scheduled_date):
            with self.assertRaisesRegex(ValueError, "signal bar is stale"):
                d.begin_preview()
        d.placeOrder.assert_not_called()

    def test_december_3_grain_entry_cannot_request_a_preview_or_submit(self):
        d = self.d
        d.pair, d.legs = "ZW_ZS", quotes("ZW_ZS")
        d.record["bar"] = "2026-12-03"
        with self.assertRaisesRegex(ValueError, "entry bars after"):
            d.begin_preview()
        d.placeOrder.assert_not_called()
        d.record["bar"] = "2026-12-04"
        d.begin_preview()
        self.assertTrue(d.placeOrder.call_args.args[2].whatIf)

    def test_window_expires_between_reservation_and_send(self):
        d = self.d
        d.phase, d.scheduled_date = "refresh", d.record["bar"]
        d.ready.add("identity")
        d.required, d.preview_limit = 100., .25
        with patch("ibkr_demo.scheduled_day", side_effect=[d.scheduled_date, ValueError("STALE RUN")]):
            with self.assertRaisesRegex(ValueError, "STALE RUN"):
                d.advance()
        d.placeOrder.assert_not_called()
        replay = Journal(self.file)
        self.assertIn(d.reference, replay.claims)
        self.assertFalse(replay.unresolved)

    def test_margin_rejection_and_refresh(self):
        d = self.d
        for q in d.legs:
            q.update(mode="delayed", bid_feed="delayed", ask_feed="delayed",
                     bid_received=time.time(), ask_received=time.time(), delayed_bid_size="3",
                     delayed_ask_size="3")
            for k in ("last_time", "bbo", "bbo_size"):
                del q[k]
        d.phase, d.preview_id = "whatif", 8
        c, o = d.check_send()
        o.whatIf = True
        state = SimpleNamespace(warningText="", rejectReason="unsupported", status="PreSubmitted",
                                marginCurrency="USD", commissionAndFeesCurrency="USD")
        with self.assertRaises(ValueError):
            d.openOrder(8, c, o, state)
        d.placeOrder.assert_not_called()
        state.rejectReason = ""
        state.commissionAndFees, state.initMarginChange, state.maintMarginChange = 1., "150", "160"
        for field, value in (("marginCurrency", ""), ("initMarginChange", ""), ("maintMarginChange", "NaN")):
            with self.subTest(field=field), patch.object(state, field, value), self.assertRaises(ValueError):
                d.openOrder(8, c, o, state)
            self.assertEqual(d.phase, "whatif")
            d.placeOrder.assert_not_called()
        with patch.object(d,"cancelAccountSummary"), patch.object(d,"inventory"):
            d.openOrder(8, c, o, state)
        self.assertEqual(d.phase, "pre_refresh")
        with patch.object(d,"reqManagedAccts"), patch.object(d,"cancelAccountSummary"), patch.object(d,"inventory"):
            d.advance()
        d.advance()
        d.placeOrder.assert_not_called()
        d.managedAccounts(ACCOUNT)
        self.assertEqual(d.phase, "refresh")
        with patch.object(d,"required",1e8), self.assertRaises(ValueError):
            d.advance()
        d.placeOrder.assert_not_called()
        d.advance()
        self.assertEqual(d.placeOrder.call_count,1)
        self.assertFalse(d.placeOrder.call_args.args[2].whatIf)
        self.assertIn(d.reference, Journal(self.file).unresolved)

    def test_partial_cancel_and_terminal_reconciliation(self):
        d = self.d
        d.phase, d.active, d.lots = "working", 10, [3,-3]
        self.j.log("sending", ref=d.reference)
        d.orderStatus(10,"Submitted",Decimal(1),Decimal(2),.1,12,0,.1,73)
        d.cancelOrder.assert_called_once()
        d.orderStatus(10,"Cancelled",Decimal(1),Decimal(2),.1,12,0,.1,73)
        d.positions = {"1":"1","2":"-1"}
        d.positionEnd()
        d.openOrderEnd()
        d.execDetailsEnd(813)
        for con_id, side in [(1, "BOT"), (2, "SLD")]:
            execution = SimpleNamespace(execId=str(con_id), acctNumber=ACCOUNT, orderId=10,
                                        clientId=73, orderRef=d.reference, time="now", side=side,
                                        shares=Decimal(1), price=3.)
            d.execDetails(813, SimpleNamespace(conId=con_id, secType="FUT"), execution)
            d.commissionAndFeesReport(SimpleNamespace(execId=str(con_id), currency="USD",
                                                      commissionAndFees=1., realizedPNL=0.))
        d.advance()
        self.assertFalse(self.j.unresolved)
        self.assertEqual(self.j.owned["HO_HO2"], {"1":1,"2":-1})
        self.assertIn(d.reference, self.j.claims)
        d.placeOrder.assert_not_called()

    def test_unknown_disconnect_and_wrong_terminal_positions_block(self):
        d = self.d
        self.j.log("sending", ref=d.reference)
        d.phase, d.filled, d.terminal_status = "reconcile", Decimal(1), "Filled"
        d.until = time.monotonic()-1
        with self.assertRaises(ValueError):
            d.advance()
        self.assertIn(d.reference, Journal(self.file).unresolved)
        with self.assertRaises(ValueError):
            d.check_inventory()
        d.placeOrder.assert_not_called()

    def test_delayed_combos_use_fresh_snapshot_receipts_and_delayed_sizes(self):
        for pair, lots in [("HO_HO2", [1, -1]), ("ZW_ZS", [-4, 2])]:
            q = quotes(pair)
            for leg in q:
                for k in ("last", "last_time", "time_feed", "bbo", "bbo_size"):
                    del leg[k]
                leg.update(mode="delayed", bid_feed="delayed", ask_feed="delayed",
                           bid_received=time.time(), ask_received=time.time(),
                           delayed_bid_size="5", delayed_ask_size="5")
            c, o = combo(pair, q, lots, "signal")
            self.assertEqual(c.secType, "BAG")
            self.assertEqual(o.account, ACCOUNT)
            self.assertEqual(o.lmtPrice, .25 if pair == "HO_HO2" else 2.75)
            for bad in [dict(bid_received=0), dict(ask_feed="live"), dict(ask=2),
                        dict(bid=-100), dict(ask=3.123456), dict(snapshot_complete=False),
                        dict(delayed_bid_size="0", delayed_ask_size="0")]:
                with patch.dict(q[0], bad), self.assertRaises(ValueError):
                    combo(pair, q, lots, "signal")
            with self.assertRaises(ValueError):
                combo(pair, q, lots, "signal", account="U123")

    def test_unconfirmed_account_and_non_signals_never_send(self):
        for account in (None, "DU006", "U123"):
            with self.assertRaises(ValueError):
                Demo({}, {}, self.j, True, "HO_HO2", confirmed_account=account)
        d = self.d
        self.j.owned[d.pair] = {"1": 1, "2": -1}
        for action in ("hold", "flat", "blocked"):
            d.research = Mock(return_value=({d.pair: dict(action=action, reason="no transition")}, {}))
            d.plan()
            d.placeOrder.assert_not_called()
        d.positions = {"1":"1","2":"-1"}
        d.research = Mock(return_value=({d.pair: dict(action="exit", reason="exit", bar="today")},
                                        dict(zip(("HO","HO2"),d.legs))))
        d.plan()
        preview = d.placeOrder.call_args.args[2]
        self.assertTrue(preview.whatIf)
        self.assertEqual((preview.action, preview.totalQuantity), ("SELL", 1))

    def test_signal_first_skips_quotes_for_pending_pair(self):
        d = Demo({}, {}, self.j, True, None, confirmed_account=ACCOUNT)
        d.reqHistoricalData = Mock()
        d.reqMktData = Mock()
        d.reqTickByTickData = Mock()
        d.inventory = Mock()
        d.disconnect = Mock()
        for index, alias in enumerate(("HO", "HO2", "ZW", "ZS"), 101):
            c = SimpleNamespace(symbol=alias, localSymbol=alias, conId=index, exchange="NYMEX",
                                currency="USD", secType="FUT", multiplier="42000")
            details = SimpleNamespace(contract=c, minTick=.0001, priceMagnifier=1, contractMonth="202701")
            d.quotes[index] = {"alias": alias}
            d.pending[index] = alias
            d.request_selected(index, details, "2026-12-31")
        self.assertEqual(d.reqHistoricalData.call_count, 4)
        results = {"HO_HO2": dict(action="flat", state="NO SIGNAL"),
                   "ZW_ZS": dict(action="flat", state="PENDING ENTRY")}
        by_alias = {q["alias"]:q for q in d.quotes.values()}
        d.research = Mock(return_value=(results, by_alias))
        d.evaluate_signals()
        d.reqMktData.assert_not_called()
        d.reqTickByTickData.assert_not_called()
        d.inventory.assert_not_called()
        self.assertEqual(d.phase, "finished")

        results["HO_HO2"] = dict(action="enter", state="CONFIRMED ENTRY", bar="today")
        d.evaluate_signals()
        self.assertEqual([call.args[0] for call in d.reqMktData.call_args_list], [101, 102])
        d.inventory.assert_called_once()
        self.assertEqual(d.pair, "HO_HO2")
