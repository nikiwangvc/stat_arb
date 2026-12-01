"""Focused offline tests using the project's ibapi interpreter."""
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

try:
    import ibapi
except ImportError:
    raise unittest.SkipTest("requires the ibapi interpreter")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from ibkr_demo import Journal, scheduled_day


class TestSchedule(unittest.TestCase):
    def test_new_york_calendar_and_late_wake(self):
        for instant, bar in [("2026-12-02T02:00:59+00:00", "2026-12-01"),
                             ("2026-07-11T01:00:00+00:00", "2026-07-10")]:
            self.assertEqual(scheduled_day(datetime.fromisoformat(instant), starting=True), bar)
        for late in ("2026-12-02T02:01:00+00:00", "2026-07-12T01:00:00+00:00"):
            with self.assertRaises(ValueError):
                scheduled_day(datetime.fromisoformat(late), starting=True)
        self.assertEqual(scheduled_day(datetime.fromisoformat("2026-12-02T02:04:59+00:00"),
                                       starting=False), "2026-12-01")
        with self.assertRaises(ValueError):
            scheduled_day(datetime.fromisoformat("2026-12-02T02:05:00+00:00"), starting=False)

    def test_daily_claim_survives_reopening(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "journal"
            with path.open("a+") as file:
                Journal(file).log("scheduled_start", day="2026-12-01")
            with path.open("a+") as file:
                self.assertIn("2026-12-01", Journal(file).scheduled_days)
