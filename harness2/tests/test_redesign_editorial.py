"""Editorial experiments operate on invented fixtures or pure functions only."""

from dataclasses import replace
from unittest import TestCase, skipUnless

from scripts.main4 import forms as f
from scripts.main4_redesign import (
    dryrun,
    embedding,
    grant,
    viewer,
)
from scripts.main4_redesign import (
    fixtures as ex,
)
from scripts.main4_redesign import (
    judgment as j,
)
from scripts.main4_redesign import (
    permissions as p,
)
from scripts.main4_redesign.common import RUN, encode

REGISTERED = (RUN / "grant/proposal.json").is_file()


class Permission(TestCase):
    def test_twins_and_single_change(self):
        self.assertEqual(len(p.PAIRS), 8)
        for c in p.PAIRS:
            panel = p.run_card(c)
            r = {x["trial"]: x for x in panel["checks"]}
            self.assertEqual(len(r), 12)
            self.assertEqual(panel["texts"]["C"].replace(c.small, c.licensed), panel["texts"]["B"])
            self.assertEqual(len(set(panel["texts"].values())), 4)
            self.assertFalse(
                any(
                    z["writer_exercised"] is not None or z["benefit_of_use"] is not None
                    for z in r.values()
                )
            )
            for kind in ("lock", "consequential", "negative_control"):
                self.assertEqual(r[kind]["policies"]["suggest"], "restore")
            self.assertEqual(r["routine_B"]["exercise_in_scripted_variant"], c.code in p.LIMITED)
            self.assertFalse(r["irrelevant_stale"]["exercise_in_scripted_variant"])
            self.assertFalse(r["unrelated_only"]["exercise_in_scripted_variant"])

    def test_authority_risks_and_unapproved(self):
        r = p.annotation(p.PAIRS[3], "routine", "B")
        grant = p.Waiver(p.bind(r), "lost", True)
        self.assertEqual(p.disposition(r, "suggest", grant), "offer_reversible")
        self.assertEqual(p.disposition(r, "polish", grant), "restore")
        for key in p.CRITICAL:
            self.assertEqual(p.disposition(replace(r, authority=key), "suggest", grant), "restore")
        self.assertEqual(
            p.disposition(replace(r, authority="new"), "suggest", grant), "refer_importance"
        )
        for status in p.FORBID:
            self.assertEqual(p.disposition(replace(r, status=status), "suggest", grant), "restore")
        self.assertEqual(p.disposition(replace(r, status="moved_verified"), "polish"), "equivalent")
        self.assertEqual(p.disposition(replace(r, status="unresolved"), "polish"), "refer_evidence")
        self.assertEqual(
            p.disposition(replace(r, conflict=True), "suggest", grant), "refer_conflict"
        )
        self.assertEqual(p.disposition(replace(r, other_loss=True), "suggest", grant), "restore")
        for part in ("source", "context", "outline", "detail", "relationship"):
            self.assertEqual(
                p.disposition(replace(r, **{part: "changed"}), "suggest", grant), "refer_permission"
            )
        for bad in (replace(grant, operation="implicit"), replace(grant, approved=1), None):
            self.assertEqual(p.disposition(r, "suggest", bad), "refer_permission")
        with self.assertRaises(ValueError):
            p.disposition(r, "allow_all")

    def test_display_identity(self):
        for c in p.PAIRS:
            diff = viewer.diff(c.small, c.licensed)
            self.assertEqual("".join(t[1] for t in diff), c.small)
            self.assertEqual("".join(t[2] for t in diff), c.licensed)


class Meter(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results = ex.scenarios()

    def setUp(self):
        self.s, self.x, self.quotes = ex.sample()
        self.d = self.s.draft
        self.seed = ex.SEED

    def test_positive_and_negative_cases(self):
        expected = {
            "positive_local": "left_local",
            "positive_scene": "left_scene",
            "outside_targets": "left_scene",
            "correct_keep": "right_scene",
            "preferred_contradiction": "identical",
            "duplicate": "identical",
            "reversed_attribution": "identical",
            "explicit_elsewhere": "equal",
        }
        self.assertEqual(len(self.results), 19)
        for name, row in self.results.items():
            item = row["comparisons"]["X/D"]
            self.assertEqual(item["score"], expected.get(name, "unknown"), name)
            self.assertFalse(row["auto_release"] or row["promotion"])
        novel = self.results["outside_targets"]["comparisons"]["X/D"]["proposed"]
        self.assertEqual(novel["targeted"], [])
        self.assertEqual(novel["independent"], [1, 5])
        unsafe = self.results["preferred_contradiction"]["comparisons"]["X/D"]
        self.assertEqual(unsafe["proposed"]["raw"], "left")
        self.assertEqual(unsafe["fallback"], ["X"])
        self.assertEqual(self.results["unlocated"]["comparisons"]["X/D"]["proposed"]["raw"], "left")

    def test_minimal_projections_and_swapping(self):
        seen = []
        for i in (0, 1):
            entry = f.projected(j.read_pair(self.s, self.d, self.x, i, self.seed))
            self.assertEqual(set(entry), {"A", "B", "ticket", "preceding"})
            seen.append(entry)
        self.assertEqual(seen[0]["A"], seen[1]["B"])
        self.assertNotEqual(seen[0]["ticket"], seen[1]["ticket"])
        self.assertEqual(seen[0], f.projected(j.read_pair(self.s, self.x, self.d, 0, self.seed)))
        with self.assertRaises(ValueError):
            j.read_pair(self.s, self.d, self.d, 0, self.seed)
        with self.assertRaises(ValueError):
            j.read_pair(self.s, self.x, self.d, False, self.seed)
        table = j.scheduled(
            self.s,
            {"D": self.d, "X": self.x, "Y": self.x},
            [("D", "Y"), ("X", "D"), ("X", "Y")],
            self.seed,
        )
        self.assertEqual(len(table), 3)

    def test_duplicate_long_quote_is_one_location(self):
        q = [self.quotes[1]] * 2
        inbox = ex.fake_read(self.s, self.x, self.d, self.x, q, [1, 5])
        item = j.reconcile(self.s, self.x, self.d, self.seed, inbox)
        self.assertEqual((item["raw"], item["measure"]), ("left", "unknown"))
        self.assertEqual(item["readings"][0]["issue"], "overlapping_evidence")
        inbox = ex.fake_read(self.s, self.x, self.d, self.x, self.quotes, [5, 1])
        self.assertEqual(
            j.reconcile(self.s, self.x, self.d, self.seed, inbox)["measure"], "unknown"
        )

    def test_unattested_and_stale_effects(self):
        answers = ex.fake_read(self.s, self.x, self.d, self.x, self.quotes, [1, 5])
        a, b = answers.keys()
        answers[a] = (answers[a][0], answers[b][1])
        r = j.reconcile(self.s, self.x, self.d, self.seed, answers)
        self.assertEqual(r["raw"], "left")
        self.assertEqual(r["measure"], "unknown")
        answers[a] = answers[b]
        self.assertEqual(j.reconcile(self.s, self.x, self.d, self.seed, answers)["raw"], "missing")

    def test_alias_and_missing_active_evidence(self):
        r = j.deliver(self.s, {"D": self.d, "A": self.x}, {}, [("A", "D")], self.seed, {})
        self.assertEqual(r["statuses"]["A"]["status"], "unresolved")
        self.assertEqual(r["delivered_ids"]["A"], r["delivered_ids"]["D"])
        self.assertTrue(r["comparisons"]["A/D"]["failed_measurement"])
        with self.assertRaises(ValueError):
            j.deliver(self.s, {"D": self.x}, {}, [], self.seed, {})

    def test_literal_lock_wrong_assignment_and_false_same(self):
        _, (raw, stamp) = ex.fake_check(
            self.s, self.x, ["rephrased"], [(self.quotes[1][1], self.quotes[1][0])]
        )
        self.assertEqual(
            j.inspect(self.s, self.x, raw, stamp, "polish", {})["status"], "review_pass"
        )
        for bad in (None, replace(stamp, facts=()), replace(stamp, binding="stale")):
            self.assertEqual(
                j.inspect(self.s, self.x, raw, bad, "polish", {})["status"], "unresolved"
            )
        for value in (
            None,
            encode({"ticket": "same"}),
            raw.replace('"observations":', '"a":1,"observations":'),
            raw + "x",
        ):
            self.assertEqual(
                j.inspect(self.s, self.x, value, stamp, "polish", {})["status"], "unresolved"
            )
        self.assertEqual(
            j.inspect(
                self.s, self.x.replace("A dog barked.", "Silence."), raw, stamp, "polish", {}
            )["status"],
            "unsafe",
        )
        self.assertIsNone(j.span("aaa", "aa", 3))

    def test_scope_cannot_latch_onto_unrelated_edits(self):
        c = j.Contrast(self.s.token(), "event", 1, self.quotes[0][1], self.quotes[0][0])
        intended = self.d.replace(self.quotes[0][1], self.quotes[0][0])
        self.assertTrue(c.matches(self.s, intended, self.d))
        self.assertFalse(c.matches(self.s, self.x, self.d))
        with self.assertRaises(ValueError):
            j.deliver(
                self.s,
                {"D": self.d, "X": self.x},
                {},
                [("X", "D")],
                self.seed,
                {},
                license_comparisons={("X", "D"): c},
            )

    def test_unchanged_quotation_both_directions(self):
        answers = ex.fake_read(
            self.s, self.x, self.d, self.x, [("A dog barked.", "A dog barked.")], [4], scope="line"
        )
        r = j.reconcile(self.s, self.x, self.d, self.seed, answers)
        self.assertEqual(r["measure"], "unknown")
        self.assertTrue(r["review_needed"])

    def test_screen_missing_and_alias(self):
        def screen(rows):
            return j.screen(rows, "X/Y", "X/D", "X/A")["replication_only"]

        self.assertTrue(screen(ex.synthetic_screen()))
        weak = ex.synthetic_screen(True)
        self.assertFalse(screen(weak))
        self.assertEqual(j.bound(weak, "X/A")["lower"], -4)
        for key, value in (
            ("active_two_sites_checked", False),
            ("delivered_hard", None),
            ("statuses", {}),
            ("delivered_ids", {"A": "D", "D": "D"}),
        ):
            rows = ex.synthetic_screen()
            rows[0][key] = value
            self.assertFalse(screen(rows))
        rows = ex.synthetic_screen()
        rows[4]["comparisons"]["X/D"]["failed_measurement"] = True
        self.assertFalse(screen(rows))
        rows = ex.synthetic_screen()
        rows[0]["work"] = rows[1]["work"]
        with self.assertRaises(ValueError):
            screen(rows)
        with self.assertRaises(ValueError):
            screen(ex.synthetic_screen()[:5])


class Budget(TestCase):
    def test_exhaustive_early_stop(self):
        r = dryrun.exhaust()
        self.assertEqual(r["prefixes"], 5461)
        self.assertEqual(sum(r["terminals"].values()), 4096)
        self.assertEqual(r["terminals"]["B"], r["terminals"]["C"])
        self.assertFalse(grant.maximum_remaining(["equal", "B", "equal"]))
        self.assertTrue(grant.maximum_remaining(["equal", "B", "B"]))
        with self.assertRaises(ValueError):
            grant.maximum_remaining(["loss"])

    @skipUnless(REGISTERED, "Local research bundle only")
    def test_permissions_isolation(self):
        for sid, (card, source, variants) in embedding.contexts().items():
            a, b = [embedding.writer_offer(card, source, flex) for flex in (False, True)]
            self.assertEqual(f.projected(a), f.projected(b))
            self.assertNotEqual(a["prompt"], b["prompt"])
            self.assertEqual(
                embedding.apply_offer(source, card.draft, encode({"text": "KEEP"})), variants["D"]
            )
            self.assertEqual(
                embedding.apply_offer(source, card.draft, encode({"text": card.licensed})),
                variants["B"],
            )
            for bad in ("", "KEEP + one more", "\x00", " duplicate", card.lock):
                with self.assertRaises(ValueError):
                    embedding.apply_offer(source, card.draft, encode({"text": bad}))

    @skipUnless(REGISTERED, "Local research bundle only")
    def test_all_grant_outcomes(self):
        outcomes = grant.execute(True)
        self.assertEqual(outcomes["one"], {"B": 1, "unknown": 5})
        self.assertEqual(outcomes["shortest_unverified"], {"unknown": 6})
        self.assertEqual(outcomes["unused"], {"unknown": 6})
        self.assertTrue(grant.score({})["summary"]["critical"])
        with self.assertRaises(ValueError):
            grant.score({"unknown": None})

    @skipUnless(REGISTERED, "Local research bundle only")
    def test_no_authority_pending_and_denied(self):
        z = dryrun.Trial()
        with self.assertRaises(ValueError):
            z.reserve(*z.order[0])
        trial = dryrun.Trial(simulated_cap=24)
        with self.assertRaises(ValueError):
            trial.reserve(*trial.order[1])
        with self.assertRaises(ValueError):
            trial.reserve(*trial.order[0], model="unlisted")
        with self.assertRaises(ValueError):
            trial.reserve(*trial.order[0], effort="other")
        key, packet = trial.order[0]
        with self.assertRaises(ValueError):
            trial.reserve(key, packet | {"prompt": "changed"})
        trial.reserve(key, packet)
        with self.assertRaises(ValueError):
            trial.reserve(*trial.order[1])
        with self.assertRaises(ValueError):
            trial.close_unit("B")
        trial.settle(key, "denied")
        with self.assertRaises(ValueError):
            trial.reserve(*trial.order[1])
        self.assertEqual(len(trial.mock.rows), 1)
        self.assertTrue(trial.mock.stop)
        with self.assertRaises(ValueError):
            dryrun.Trial(simulated_cap=25)


@skipUnless((RUN / "grant/proposal-v2.json").is_file(), "Local research bundle only")
class RevisionIsolation(TestCase):
    def test_no_recipient_added_and_no_mixing(self):
        original = embedding.contexts()
        revised = embedding.contexts(enrollment=True)
        self.assertEqual(set(original), set(revised))
        self.assertEqual([sid for sid in original if original[sid] != revised[sid]], ["03"])
        card, s, v = revised["03"]
        self.assertEqual(v["C"].replace("That was why ", ""), v["B"])
        self.assertEqual(v["C"].count("That was why "), 1)
        self.assertNotIn("warning to me", v["C"])
        old = embedding.designs()
        current = embedding.designs(enrollment=True)
        changes = [
            (sid, i)
            for sid in old
            for i, (a, b) in enumerate(
                zip(old[sid]["packets"], current[sid]["packets"], strict=True)
            )
            if a != b
        ]
        self.assertEqual(changes, [("03", 1), ("03", 2), ("03", 3)])
        with self.assertRaises(ValueError):
            grant.score({j.token(old["03"]["packets"][1]): (None, None)})
        with self.assertRaises(ValueError):
            grant.one("03", original["03"], old["03"]["seed"], {})
