"""Evidence changes are the sole branch intervention. All transports are fake."""

# ruff: noqa: E402 - repository initialization precedes script imports
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from harness2.benchmarks.novel_prose import workspace

workspace()
from scripts.candidate_isolation import probe_isolation

from scripts import matched_rehearsal as m
from scripts import wqrm_shadow


class Matched(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        # Ratings are shared within one campaign, one directory above the round.
        self.root = Path(tmp.name) / "round-000001"
        self.root.mkdir()
        self.evidence = [
            {"reason": "echo", "count": 2, "replies": 2, "total": 3, "unit": "span", "origin": "a"},
            {"reason": "copy", "count": 1, "replies": 1, "total": 3, "unit": "span", "origin": "a"},
        ]

    def test_lock_without_panel_and_order(self):
        with patch.object(m, "panel", side_effect=AssertionError), patch.object(m, "FIXTURES", None):
            locked = m.lock_editors(self.root, self.evidence)
        a, b = locked.values()
        self.assertEqual(a["shared"], b["shared"])
        self.assertFalse(a["observations"])
        self.assertEqual(a["editor"], b["editor"])
        self.assertNotEqual(a["method"], b["method"])
        self.assertEqual(b["decision"]["selection"], "recast")
        self.assertEqual(m.choose(self.evidence[::-1]), b["decision"])
        self.assertEqual(m.choose([])["selection"], "baseline")
        self.assertNotIn("dev/", json.dumps(locked))

    def test_modified_finalist_refused(self):
        locked = m.lock_editors(self.root, self.evidence)
        (self.root / "base/sandbox_candidate/pipeline.py").write_text("pass")
        with self.assertRaisesRegex(ValueError, "Frozen editor"):
            m.screen(self.root, locked)

    def test_mismatched_plans_refused(self):
        locked = m.lock_editors(self.root, self.evidence)
        locked["challenger"]["decision"]["selection"] = "broad"
        with self.assertRaisesRegex(ValueError, "Changed predictions"):
            m.screen(self.root, locked)

    def test_no_transport_retries(self):
        judge = m.FixtureJudge("base", {}, None)
        with self.assertRaises(ValueError):
            judge.call("{}", None, "repair-json-2")

    def test_immutable_receipts(self):
        (self.root / "a").write_text("a")
        before = m.receipts(self.root)
        (self.root / "a").write_text("b")
        self.assertNotEqual(before, m.receipts(self.root))

    def run_screen(self, extra):
        try:
            probe_isolation()
        except RuntimeError:
            self.skipTest("Requires host isolation")
        locked = m.lock_editors(self.root, extra)
        with (
            patch.object(wqrm_shadow.SHADOW, "score", return_value={"status": "unavailable"}),
            patch("scripts.writer_providers.external_complete", side_effect=AssertionError),
            patch("scripts.candidate_isolation.codex_isolated", side_effect=AssertionError),
        ):
            return m.screen(self.root, locked)

    def test_null_no_second_execution(self):
        result = self.run_screen([])
        self.assertEqual(result["comparison"]["reason"], "null")
        self.assertFalse((self.root / "challenger/rollouts").exists())
        self.assertEqual(result["arms"]["base"], result["arms"]["challenger"])

    def test_matched_real_worker(self):
        result = self.run_screen(self.evidence)
        self.assertEqual(result["comparison"]["common"], 2)
        self.assertFalse(result["comparison"]["passed"])
        self.assertEqual(result["simulated_requests"], {"writer": 8, "judge": 14})
        self.assertEqual(result["comparison"]["mechanism"]["before"], 1)
        self.assertEqual(result["comparison"]["mechanism"]["after"], 1)
        self.assertFalse(result["comparison"]["mechanism"]["observed_reduction"])
        for arm in result["arms"].values():
            self.assertEqual(arm["control"], "local_abstention")
            self.assertEqual(arm["metrics"]["assigned"], 5)
            self.assertEqual(arm["metrics"]["costs"]["judge"], 11)
            self.assertEqual(arm["metrics"]["useful"], 2)
            self.assertEqual(arm["metrics"]["wins"], 0)
            self.assertEqual(arm["metrics"]["shadow_count"], 0)
            self.assertIsNone(arm["rows"]["dev/synthetic-3"]["delta"])
            self.assertEqual(arm["rows"]["dev/synthetic-3"]["gate"], "fidelity")

    def test_grouped_evidence_and_duplicate_invariance(self):
        rows = self.evidence + [
            {"reason": "fidelity", "origin": "b", "count": 3, "total": 3, "unit": "selected"},
            {"reason": "invalid", "origin": "c", "count": 9, "total": 10, "unit": "legacy_reply"},
            {"reason": "veto", "origin": "c", "count": 10, "total": 10, "unit": "replay"},
        ]
        result = m.decision_audit(rows)
        self.assertEqual((result["permutations"], result["unique_decisions"]), (120, 1))
        self.assertEqual(result["without_group"]["copying"]["selection"], "baseline")
        self.assertEqual(m.choose(rows), m.choose(rows * 5))
        self.assertEqual(m.choose(rows)["proposal"]["confirm"], 4)

    def test_real_changes_alter_hypothesis(self):
        for reason, expected in [
            ("no_target", "broad"),
            ("coverage", "low-coverage"),
            ("fidelity", "fact-check"),
            ("veto", "baseline"),
        ]:
            rows = [{"reason": reason, "origin": "private", "count": 2, "total": 5, "unit": "case"}]
            d = m.choose(rows)
            self.assertEqual(d["selection"], expected)
            self.assertNotIn("private", json.dumps(d))
            if d["proposal"]:
                self.assertTrue(d["proposal"]["rationale"])
                self.assertTrue(d["proposal"]["falsifier"])
        diagnostic = m.choose(
            [{"reason": "false_veto", "origin": "x", "count": 2, "total": 2, "unit": "verified_pair"}]
        )
        self.assertIsNone(diagnostic["proposal"])
        self.assertEqual(
            next(a for a in diagnostic["alternatives"] if a["hypothesis"] == "validation")["status"],
            "diagnostic",
        )

    def test_ties_and_insufficient_replication(self):
        rows = [
            {"reason": r, "origin": "x", "count": 3, "total": 3, "unit": "case"}
            for r in ["fidelity", "no_target"]
        ]
        self.assertEqual(m.choose(rows)["reason"], "competing_evidence")
        self.assertEqual(m.choose(rows[::-1]), m.choose(rows))
        single = self.evidence[0] | {"count": 40, "total": 40, "replies": 1}
        self.assertIsNone(m.choose([single])["proposal"])
        self.assertIsNone(
            m.research_policy.propose_successor(m.ACTIVE, self.evidence, m.CAP, retired=["recast"])
        )
        self.assertIsNone(
            m.research_policy.propose_successor(m.ACTIVE, self.evidence, m.CAP | {"writer": 0})
        )

    def test_bad_evidence_is_not_counted(self):
        first, second = self.evidence
        for rows in [
            [first, first | {"replies": 1}],
            [first, second | {"total": 4}],
            [first | {"count": True}],
            [first | {"unit": "case"}],
            [first | {"replies": 3}],
            [first, second | {"count": 2}],
        ]:
            with self.assertRaises(ValueError):
                m.choose(rows)

    def test_abstaining_does_not_fix_copying(self):
        row = {"copy_observed": True, "cost": {"writer": 1}}
        a = {"rows": {"x": row}}
        b = {"rows": {"x": {"copy_observed": False, "cost": {"writer": 0}}}}
        result = m.contrast({"base": a, "challenger": b}, {"prediction": "copying"})
        self.assertFalse(result["observed_reduction"])

    def test_legacy_window_order(self):
        rows = [{"reason": "echo", "count": i} for i in range(1, 17)]
        self.assertEqual(m.research_policy.filtered(rows), m.research_policy.filtered(rows[::-1]))
