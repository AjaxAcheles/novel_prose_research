"""Closed E2a, shadow, W1 role and local-only file checks. No provider access."""

import copy
import runpy
import tempfile
from pathlib import Path
from unittest import TestCase, skipUnless
from unittest.mock import patch

from scripts.main4 import forms
from scripts.main4_e2a import (
    common as c,
)
from scripts.main4_e2a import (
    engine,
    notice,
    report,
    viewer,
)
from scripts.main4_e2a import (
    writing as w,
)
from scripts.main4_e2a import (
    writing_outcome as outcomes,
)

HAVE = (c.HERE / "STOP").is_file()
PREPARED = (c.HERE / "writing/manifest.json").is_file()


@skipUnless(HAVE, "Closed local study only")
class Closed(TestCase):
    def test_log_matches_all_slots(self):
        report0 = report.execute(True)
        self.assertEqual(len(report0["assignments"]), 24)
        self.assertEqual([r["charged"] for r in report0["assignments"]], [1] + [0] * 23)
        self.assertEqual(report0["assignments"][0]["local_mapping"], "C")
        r = report0["ledger"]
        self.assertEqual(
            (r["settled"], r["pending"], r["valid_responses"], r["unused_void"]), (1, 0, 0, 23)
        )
        self.assertIsNone(r["provider_processing"])
        self.assertEqual(r["last_reason"], "event_warning")

    def test_failed_case_is_not_a_tie(self):
        x = report.execute(True)["result"]
        self.assertEqual(x["summary"]["counts"], {"unknown": 6})
        for sid, item in x["rows"].items():
            self.assertTrue(item["invalid"])
            self.assertFalse(item["unsafe"])
            self.assertEqual(x["leave_one_out"][sid]["B"], [-5, 5])
        for k in "BC":
            self.assertEqual(x["bounds"][k], [-6, 6])
            self.assertFalse(x["summary"][k]["new_study_only"])

    def test_no_closing_over_failure(self):
        reg, log = report.reconcile()
        with self.assertRaises(ValueError):
            log.reserve()
        with self.assertRaises(ValueError):
            log.launch(log.head)
        with self.assertRaises(ValueError):
            log.decide({})
        self.assertFalse(log.inbox)

    def test_viewer_registration(self):
        db = viewer.payload()
        reg = c.Registry()
        for card in db["cards"]:
            for key in "DCB":
                self.assertEqual(
                    card["head"] + card[key] + card["tail"], reg.cases[card["id"]][2][key]
                )
        self.assertEqual(sum(r["charged"] for v in db["cards"] for r in v["roles"]), 1)
        self.assertEqual(viewer.execute(True), c.sha((c.HERE / "COMPARE.html").read_bytes()))


class Memory(TestCase):
    def test_off(self):
        with patch.object(report, "reconcile", side_effect=AssertionError):
            self.assertIsNone(engine.execute())
            with self.assertRaises(ValueError):
                engine.execute(experimental_e2a_shadow=1)

    def test_hints_are_not_approval(self):
        test = notice.reduce_notice(
            "Deprecated feature. Quota. Mismatched private canary.",
            phase="started",
            method="warning",
            thread_matches=True,
        )
        self.assertEqual(test["lexical_hints"], ["configuration", "rate"])
        self.assertFalse(test["release"])
        self.assertEqual(test["meaning"], "unknown")
        self.assertNotIn("canary", str(test))
        with self.assertRaises(ValueError):
            notice.reduce_notice("hello", phase="new", method="warning", thread_matches=True)

    def test_triage_controls(self):
        r = notice.challenge()
        self.assertEqual(r["ignore"]["counts"]["unsafe_form_advances"], 6)
        self.assertEqual(r["capture"]["counts"]["unsafe_form_advances"], 0)
        self.assertEqual(r["capture"]["counts"]["queued_sends"], 0)
        self.assertEqual(r["frozen"]["counts"]["queued_sends"], 2)
        self.assertTrue(r["capture"]["counts"]["control_accepted"])
        for policy in r.values():
            self.assertTrue(all(x["real_dispatches"] == 0 for x in policy["rows"].values()))

    @skipUnless(PREPARED, "Closed study only")
    def test_typed_scope_and_withholding(self):
        r = engine.execute(True, experimental_e2a_shadow=True)
        self.assertIsNone(r["diagnosis"]["permission_lesson"])
        self.assertEqual(r["diagnosis"]["cause"], "unknown")
        c0 = r["conditions"]
        self.assertEqual(c0["without"], c0["different_scope"])
        self.assertNotEqual(c0["with"]["selection"], c0["without"]["selection"])
        self.assertFalse(any(row["dispatch"] or row["record"]["scores"] for row in c0.values()))
        bad = copy.deepcopy(r["card"])
        bad["observation"]["status"] = "something_else"
        with self.assertRaises(ValueError):
            engine.attribute(bad)


@skipUnless(PREPARED, "Needs local W1 materials")
class FutureWriting(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.works = w.works()

    def test_balanced_assignments(self):
        r = w.execute(True)
        self.assertEqual(len(r["templates"]), 8)
        self.assertEqual("".join(q["arm"] for q in r["templates"]), "CDDCCDDC")
        self.assertEqual(r["authorized"], 0)
        for x in self.works.values():
            self.assertTrue(500 <= len(x.draft.split()) <= 1500)
            self.assertTrue(500 <= len(x.context.split()) <= 1000)
            a, b = [forms.projected(w.packet(x, y)) for y in "CD"]
            self.assertEqual({k for k in a if a[k] != b[k]}, {"focus", "ticket"})
            self.assertEqual(a["focus"], x.mark)
            self.assertEqual(b["focus"], "000")

    def test_only_assigned_slots_and_keep(self):
        x = self.works["radio"]
        self.assertEqual(w.render(x, "C", w.rehearsal_wire(x, "C", choice="KEEP"))["body"], x.draft)
        for raw in (
            "{}",
            "{bad",
            w.rehearsal_wire(x, "D"),
            w.rehearsal_wire(x, "C", code="001"),
            w.rehearsal_wire(x, "C", code="000"),
            w.rehearsal_wire(x, "C", choice=x.paragraphs[x.focus - 1]),
            w.rehearsal_wire(x, "C", choice="K" * 1601),
            w.rehearsal_wire(x, "C", choice="line\nsingle"),
            w.rehearsal_wire(x, "C", choice=x.intent["lock"]),
            w.rehearsal_wire(x, "C", choice="“New dialogue.”"),
        ):
            with self.assertRaises(ValueError):
                w.render(x, "C", raw)
        off = w.render(x, "D", w.rehearsal_wire(x, "D", code="001", choice="The game is on."))
        self.assertFalse(off["hit"])
        self.assertEqual(w.codec.undo(off["body"], off["undo"]), x.draft)

    def test_empty_inbox_and_no_unverified_delivery(self):
        q = outcomes.execute(True)
        self.assertEqual(q["submitted_writer_replies"], 0)
        for label in "CD":
            self.assertFalse(q["denominators"][label]["eligible_to_replicate"])
            self.assertEqual(q["denominators"][label]["unresolved"], 3)
        x = self.works["radio"]
        bodies = {k: w.rehearsal_wire(x, k) for k in "CD"}
        self.assertEqual(len(outcomes.checks(x, bodies)), 1)
        self.assertEqual(outcomes.reading_views(x, bodies, {}), [[], []])
        r = outcomes.outcomes(x, bodies, {})
        self.assertTrue(r["arms"]["D"]["landed_on_focus"])
        self.assertFalse(r["arms"]["D"]["qualified_gain"])
        self.assertEqual(r["arms"]["C"]["safety"], "unresolved")
        with self.assertRaises(ValueError):
            outcomes.assess(x, bodies, {"unassigned": None})
        with self.assertRaises(ValueError):
            outcomes.aggregate(q["rows"][:-1])

    def test_same_text_collapses_control(self):
        x = self.works["glass"]
        self.assertEqual(w.compare(x, dict.fromkeys("ABCD", x.draft))["roles"], {})
        r = outcomes.outcomes(x, {k: w.rehearsal_wire(x, k) for k in "CD"}, {})
        for k in "CD":
            self.assertTrue(r["arms"][k]["kept_unchanged"])
        self.assertEqual(r["comparisons"]["C/D"]["score"], "identical")

    def test_pair_projection(self):
        w0 = self.works["table"]
        probe = w.compare(w0, {"A": w0.draft, "B": "b", "C": "c", "D": "d"})
        self.assertEqual(len(probe["roles"]), 6)
        for a, b in probe["roles"].values():
            self.assertEqual((a["left"], a["right"]), (b["right"], b["left"]))
            self.assertEqual(set(a), {"ticket", "preceding", "left", "right"})
            self.assertNotEqual(a["ticket"], b["ticket"])


@skipUnless((c.HERE / "intake/check_local.py").exists(), "Needs the local checker")
class Intake(TestCase):
    def setUp(self):
        self.code = runpy.run_path(str(c.HERE / "intake/check_local.py"))
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d = Path(self.tmp.name)
        self.meta = c.read("intake/scene.json")
        self.case = self.make(1)

    def make(self, n):
        f = self.d / str(n)
        f.mkdir()
        (f / "scene.json").write_text(c.encode(self.meta))
        (f / "before.txt").write_text("A " * 500 + str(n))
        (f / "draft.txt").write_text("UnpublishedCanary " * 512 + str(n))
        return f

    def test_no_prose_or_grant(self):
        x = self.code["summary"]([self.case, self.make(2)])
        self.assertEqual(x["preliminary_components"], 1)
        self.assertEqual(x["in_window"], 2)
        self.assertNotIn("UnpublishedCanary", c.encode(x))
        self.assertFalse(x["authorizes_reading_or_transfer"])

    def test_missing_and_linked(self):
        (self.case / "outline.txt").write_text("UnpublishedCanary")
        with self.assertRaises(self.code["IntakeError"]):
            self.code["summary"]([self.case])
        other = self.make(3)
        symlink = self.d / "linked"
        symlink.symlink_to(other)
        with self.assertRaises(self.code["IntakeError"]):
            self.code["summary"]([symlink])

    def test_outside_range(self):
        (self.case / "draft.txt").write_text("An incomplete scene.")
        self.assertEqual(self.code["summary"]([self.case])["in_window"], 0)
