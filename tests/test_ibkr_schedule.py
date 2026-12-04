"""Focused offline tests using the project's ibapi interpreter."""
import json
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import Mock, patch

try:
    import ibapi
except ImportError:
    raise unittest.SkipTest("requires the ibapi interpreter")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from ibkr_demo import ACCOUNT, DEFAULT_WINDOW_MINUTES, Demo, main, run_session, scheduled_day


class TestSchedule(unittest.TestCase):
    def test_new_york_calendar_and_late_wake(self):
        for instant, bar in [("2026-12-03T02:00:00+00:00", "2026-12-02"),
                             ("2026-12-03T02:03:52+00:00", "2026-12-02"),
                             ("2026-12-03T02:30:00+00:00", "2026-12-02"),
                             ("2026-12-03T02:59:59.999999+00:00", "2026-12-02"),
                             ("2026-07-11T01:45:00+00:00", "2026-07-10")]:
            self.assertEqual(scheduled_day(datetime.fromisoformat(instant), DEFAULT_WINDOW_MINUTES), bar)
        for outside in ("2026-12-03T01:59:59+00:00", "2026-12-03T03:00:00+00:00",
                        "2026-12-03T03:00:01+00:00", "2026-07-12T01:00:00+00:00"):
            with self.assertRaisesRegex(ValueError, "STALE RUN"):
                scheduled_day(datetime.fromisoformat(outside), DEFAULT_WINDOW_MINUTES)
        instant = datetime.fromisoformat("2026-12-03T02:10:00+00:00")
        with self.assertRaisesRegex(ValueError, "STALE RUN"):
            scheduled_day(instant, 10)
        for invalid in (0, -1, 2.5, True, "30"):
            with self.assertRaises(RuntimeError):
                scheduled_day(instant, invalid)

    def test_clean_shutdown_with_message_queued_during_final_callback(self):
        journal = Mock(unresolved=set())
        demo = Demo({}, {}, journal, False, None)
        conn = demo.conn = Mock()
        demo.setConnState(demo.CONNECTED)
        demo.serverVersion_ = 200

        def finish():
            demo.msg_queue.put(b"late broker message")
            demo.next_pair()

        with patch.object(demo, "connect"), patch.object(demo, "advance", side_effect=finish):
            self.assertEqual(run_session(demo), 0)
        conn.disconnect.assert_called_once()
        self.assertFalse(demo.isConnected())
        journal.log.assert_called_once_with("disconnected", phase="finished", unresolved=[])

    def test_late_start_runs_once_and_cutoff_is_journaled(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            config = root / "config"
            config.mkdir()
            (config / "ibkr_demo.yaml").write_text(
                f"simulation_enabled: true\nallowlisted_account: {ACCOUNT}\nscheduled_window_minutes: 15\n")
            (config / "pairs.yaml").write_text("legs: {}\n")
            argv = ["runner", "--scheduled", "--submit-demo", "--confirm-account", ACCOUNT]
            with (patch("ibkr_demo.ROOT", root), patch.object(sys, "argv", argv),
                  patch("ibkr_demo.subprocess.check_output", return_value="{}"),
                  patch("ibkr_demo.run_session", return_value=0) as session, patch("ibkr_demo.datetime") as clock):
                clock.now.return_value = datetime.fromisoformat("2026-12-03T02:03:52+00:00")
                self.assertEqual(main(), 0)
                self.assertEqual(main(), 0)
                clock.now.return_value = datetime.fromisoformat("2026-12-03T02:15:00+00:00")
                self.assertEqual(main(), 0)
            session.assert_called_once()
            self.assertEqual(session.call_args.args[0].scheduled_date, "2026-12-02")
            rows = [json.loads(line) for line in (root / "results/ibkr_demo" / ACCOUNT / "events.jsonl").read_text().splitlines()]
            self.assertEqual([r["event"] for r in rows], ["scheduled_start", "scheduled_skip", "scheduled_skip"])
            self.assertEqual(rows[1]["reason"], "already ran")
            self.assertIn("STALE RUN", rows[2]["reason"])
