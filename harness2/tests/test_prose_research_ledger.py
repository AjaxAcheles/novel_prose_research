# ruff: noqa: E402 - initialize the repository import path before script imports
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock

from harness2.benchmarks.novel_prose import workspace

workspace()
from scripts.research_ledger import Ledger, Pending


class Reservations(TestCase):
    def setUp(self):
        d = TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        self.send = Mock(return_value={"answer": "ok"})
        caps = {"writer": 1, "judge": 1, "research": 1, "repair": 1}
        self.ledger = Ledger(self.root, "offline", caps, caps)

    def run_call(self, arm="base", index=0, payload="x", check=bool, resource="judge"):
        return self.ledger.call(
            arm,
            "alias",
            "draft-rating",
            "mock",
            {},
            payload,
            index,
            resource,
            self.send,
            check,
            share_reference=resource == "judge",
        )

    def test_share_only_identical_reference(self):
        self.run_call()
        self.run_call("challenger")
        self.run_call()
        self.send.assert_called_once()
        with self.assertRaises(ValueError):
            self.run_call(payload="other")
        with self.assertRaises(ValueError):
            self.run_call(index=1)
        self.run_call(resource="repair")
        with self.assertRaises(ValueError):
            self.run_call("challenger", resource="repair")
        self.assertEqual(self.send.call_count, 2)

    def test_uncertain_delivery_stops(self):
        self.send.side_effect = TimeoutError()
        with self.assertRaises(TimeoutError):
            self.run_call()
        with self.assertRaises(Pending):
            self.run_call()
        self.send.assert_called_once()

    def test_reconcile_saved_reply_and_detect_change(self):
        with self.assertRaises(InterruptedError):
            self.run_call(check=Mock(side_effect=InterruptedError()))
        self.run_call()
        self.send.assert_called_once()
        record = next(self.root.glob("?" * 64 + ".json"))
        record.write_text(record.read_text().replace('"ok"', '"changed"'))
        with self.assertRaises(ValueError):
            self.run_call()
        self.send.assert_called_once()

    def test_abort_before_dispatch(self):
        with self.assertRaises(ValueError):
            self.run_call(arm="unknown")
        self.send.assert_not_called()
