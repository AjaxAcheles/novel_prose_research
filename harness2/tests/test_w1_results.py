"""Pure fixture tests plus optional read-only reconciliation of the local closed W1.1 campaign."""

import copy
import tempfile
from pathlib import Path
from unittest import TestCase, skipUnless

from scripts.main4 import forms
from scripts.main4_e2a.common import exclusive
from scripts.main4_redesign import judgment as j
from scripts.main4_w1 import challenge, journal, papers, results, shadow, viewer, wire
from scripts.main4_w1 import registry as g

CLOSED = (g.RUN / "STOP").is_file()


def sample():
    a = {"A": "A dummy text.", "B": "B dummy text.", "preceding": "Context."}
    b = {"A": "Another sample one.", "B": "Another sample two.", "preceding": "Context."}
    forward = [p | {"ticket": str(i)} for i, p in enumerate((a, b))]
    backward = [
        {"A": p["B"], "B": p["A"], "preceding": p["preceding"], "ticket": "r" + p["ticket"]}
        for p in forward
    ]
    return [{"toy": f} for f in (forward, backward)]


def toy_export(page):
    return {
        "version": "W1.1-reading",
        "submission": "partial",
        "book": page["book"],
        "edition": page["edition"],
        "responses": [
            {
                "ticket": "0",
                "choice": "unable",
                "evidence": [],
                "confidence": "low",
                "extent": "unclear",
                "offset": "unsure",
            }
        ],
    }


class ReadingTests(TestCase):
    def test_partial_toy_form_only(self):
        page = papers.sheets(sample())[0]
        obj = toy_export(page)
        response = papers.submitted(page, obj)
        self.assertEqual(set(response), {"0"})
        self.assertEqual(forms.parse(j.READ, response["0"], 5000)["choice"], "unable")
        for diff in (
            {"book": "x"},
            {"edition": "wrong"},
            {"submission": "complete"},
            {"submission": "draft"},
            {"responses": []},
            {"responses": [obj["responses"][0] | {"ticket": "r1"}]},
            {"submission": "complete", "responses": obj["responses"] * 2},
            {"responses": [obj["responses"][0] | {"belief": 17}]},
            {"responses": [obj["responses"][0] | {"choice": "KEEP"}]},
        ):
            with self.assertRaises(ValueError):
                papers.submitted(page, obj | diff)

    def test_orientation_and_privacy(self):
        for change in [{"ticket": "1"}, {"role": "writer"}, {"A": "A dummy text."}, {"B": "wrong"}]:
            fixture = sample()
            fixture[1]["toy"][0].update(change)
            with self.assertRaises(ValueError):
                papers.sheets(fixture)

    def test_html_neutralizes_markup(self):
        x = {"cards": [{"A": "</script><iframe src='local'></iframe>"}]}
        for name in ("reading.html", "compare.html"):
            doc = papers.html(name, x)
            self.assertNotIn("<iframe", doc)
            self.assertIn("default-src 'none'", doc)
            self.assertNotIn("@@CSP@@", doc)
            self.assertIn("script-src 'sha256-", doc)
            self.assertEqual(doc.count("<script>"), 1)

    def test_toy_interleave(self):
        items = papers.interleave({"x": ["x"] * 6, "y": ["y"] * 3, "z": ["z"] * 3}, "opaque")
        self.assertTrue(all(i != k for i, k in zip(items, items[1:])))
        self.assertEqual(len(items), 12)

    def test_site_challenge(self):
        self.assertEqual(challenge.availability("The first word.", "The first word.")["atoms"], 0)
        r = challenge.availability(
            "The first word. The second word.", "The first word.\n\nThe second word."
        )
        self.assertEqual(r["locatable_atoms_lower_bound"], 1)

    def test_concurrent_guard(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            (root / "state").mkdir()
            with exclusive(root):
                with self.assertRaises(BlockingIOError):
                    with exclusive(root):
                        self.fail("Second writer lock")

    def test_no_default_behavior(self):
        self.assertIsNone(shadow.run(None))
        with self.assertRaises(ValueError):
            shadow.run(None, experimental_w1_shadow=1)

    def test_empty_scope_not_enough(self):
        with self.assertRaises(ValueError):
            shadow.retirement([], "test")


@skipUnless(CLOSED, "Requires local, untracked completed W1.1")
class ActualResults(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.log, cls.audit, cls.data, cls.edits, cls.decks = results.run()
        cls.markers = results.markers()
        cls.start = g.read("state/preflight.json")["session"]["thread_hash"]

    def test_sealed_and_fresh(self):
        self.assertTrue(self.log.stopped())
        self.assertEqual(self.log.phase, "closed")
        self.assertEqual(self.log.count, g.CAP)
        self.assertEqual(len(self.log.used), 2 * g.CAP)
        self.assertEqual(self.audit["events"], 33)
        self.assertEqual(self.audit["distinct_threads"], 8)
        self.assertEqual(self.audit["action_counts"], {"keep": 4, "propose": 4})
        with self.assertRaises(ValueError):
            self.log.reserve()
        with self.assertRaises(ValueError):
            self.log.issue(self.log.head)

    def test_tampered_single_use(self):
        for group, key in [
            ("send", "packet"),
            ("send", "issue"),
            ("send", "thread_hash"),
            ("use", "issue"),
            ("use", "at"),
            ("claims", "issued"),
        ]:
            items = copy.deepcopy(self.markers)
            items[group][3][key] = "changed"
            with self.assertRaises(ValueError):
                results.verify_marks(self.log.log, items, self.start)
        items = copy.deepcopy(self.markers)
        del items["send"][2]
        with self.assertRaises(ValueError):
            results.verify_marks(self.log.log, items, self.start)
        with self.assertRaises(ValueError):
            results.verify_marks(self.log.log, self.markers, self.markers["send"][1]["thread_hash"])

    def test_legacy_stop_exercise(self):
        for r in challenge.warning_exercise(self.audit)["mechanical_counterfactual"]:
            self.assertEqual(r["as_single_notice_in_old_trace"], "event_warning")
        bad = copy.deepcopy(self.audit)
        bad["rows"][1]["notices"][0]["target"] = "absent"
        with self.assertRaises(ValueError):
            challenge.warning_exercise(bad)

    def test_no_taste_substitution(self):
        self.assertFalse(self.data["reader_submissions"])
        self.assertEqual(
            [self.data["distinct_gain_bounds"][arm]["support"] for arm in "CD"], [[0, 1], [0, 3]]
        )
        for arm in "CD":
            self.assertTrue(self.data["frozen_aggregate"][arm]["clean_kept"])
            self.assertFalse(self.data["frozen_aggregate"][arm]["eligible_to_replicate"])
        for row in self.data["rows"]:
            for edge in row["comparisons"].values():
                self.assertIn(edge["score"], ("unknown", "identical"))
                self.assertEqual(edge["failed"], edge["score"] == "unknown")
        self.assertEqual(self.data["frozen_aggregate"]["unresolved_head_to_head"], 3)

    def test_sheets_no_duplicates_no_prior_labels(self):
        docs = papers.emit(self.decks)
        codes = set()
        for page in docs:
            self.assertEqual(len(page["cards"]), 12)
            full = papers.html("reading.html", page)
            self.assertTrue(
                all(
                    x not in full
                    for x in (
                        "gpt-6.2",
                        "writer",
                        "ready_to_promote",
                        "review_pass",
                        "draft_hash",
                        "proposal_digest",
                        "receipt",
                    )
                )
            )
            for c in page["cards"]:
                codes.add(c["ticket"])
                self.assertEqual(set(c), {"A", "B", "preceding", "ticket"})
            self.assertTrue(
                all(
                    a["preceding"] != b["preceding"]
                    for a, b in zip(page["cards"], page["cards"][1:])
                )
            )
        self.assertEqual(len(codes), 24)
        with self.assertRaises(ValueError):
            papers.tally(self.log, docs, supplied=[{}, {}], reviewers=["same", "same"], checks={})

    def test_adjudications_and_examples(self):
        self.assertEqual(len({r["attempt"] for c in self.edits for r in c["writers"].values()}), 8)
        self.assertEqual(len(viewer.payload(self.log, self.audit, self.edits)["cases"]), 4)
        viewer.emit(self.log, self.audit, self.edits)
        self.assertEqual(challenge.audit_pairs(self.log)["with_witness"], 12)
        for w in self.log.reg.works.values():
            bodies, inbox, _, _ = results.verified_inbox(self.log, w)
            self.assertEqual(2, len(bodies))
            self.assertTrue(all(v[1].scope_verified for v in inbox.values()))

    def test_shadow_withdrawal_and_challenge(self):
        branch = shadow.run(self.log, experimental_w1_shadow=True)
        self.assertEqual(branch["with"]["choice"], "sentence-revision")
        self.assertEqual(branch["without"], branch["different_scope"])
        self.assertEqual(branch["without"]["choice"], "passage-selector")
        self.assertTrue(all(not t["still_unreachable"] for t in branch["counterfactuals"]))
        self.assertIsNone(branch["editorial_reward"])
        self.assertEqual(branch["types"].count("untouched_control"), 1)
        bad = copy.deepcopy(branch["records"])
        bad[0]["observation"]["roles"]["C"]["action"] = "keep"
        with self.assertRaises(ValueError):
            shadow.retirement(bad, branch["scope"])
        with self.assertRaises(ValueError):
            shadow.retirement(bad[1:], branch["scope"])

    def test_notice_safety(self):
        t = wire.Timeline()
        t.phase = "acknowledged"
        t.verified = True
        t.tid = "x"
        with self.assertRaises(ValueError):
            t.on_event("warning", {"threadId": "x", "message": wire.NOTICE + " quota"})
        self.assertEqual(t.notices[0]["diagnostic"], None)
        with self.assertRaises(ValueError):
            journal.validate_session(
                g.read("state/preflight.json")["session"] | {"turns_before": 1}
            )
