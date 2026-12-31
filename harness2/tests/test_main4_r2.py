"""Exercise R2 from reservation to closeout using invented paragraphs, never a provider."""

from __future__ import annotations

import tempfile
from pathlib import Path
from unittest import TestCase

from scripts.main4 import forms
from scripts.main4.common import encode
from scripts.main4_readers import r2
from scripts.main4_readers import reading_v2 as reader
from scripts.main4_readers import screen_v2 as screen
from scripts.research_ledger import Pending

CHANGES = [("clanged", "rang"), ("froze", "paused"), ("hit the tin", "struck the tin")]


def plan():
    keys, packets = [], []
    for i in range(20):
        a = f"The bell clanged. Mara froze. Rain hit the tin near gate {i}."
        b = f"The bell rang. Mara paused. Rain struck the tin near gate {i}."
        first = (i // 2 + i) % 2
        keys.append(dict(group=str(i), yes=i % 2 == 0, first=first))
        packets.extend(reader.pair("", a, b)[:: 1 - 2 * first])
    h = dict(
        keys=keys,
        version=screen.VERSION,
        reader=reader.VERSION,
        authorized=0,
        requests=[r2.token(x) for x in packets],
        reference=10,
        max_invalid=2,
        max_loops=2,
        limits=screen.thresholds(10),
    )
    return h, packets


def answer(h, i, *, mode="right", **extra):
    pair = h["keys"][i // 2]
    swap = bool(pair["first"] ^ (i % 2))
    choice = "A" if pair["yes"] != swap else "B"
    if mode == "wrong":
        choice = "A" if choice == "B" else "B"
    if mode == "equal" or mode == "unable":
        choice = mode
    if mode == "side":
        choice = "A"
    evidence = []
    for j, (a, b) in enumerate(CHANGES):
        if swap:
            a, b = b, a
        evidence.append(
            dict(
                a=a,
                b=b,
                effect=(
                    "The first verb gives a clearer sound.",
                    "The reaction becomes more definite.",
                    "The rain sounds abrupt here.",
                )[j],
            )
        )
    if mode in ("loop", "both"):
        evidence[0]["effect"] = "again " * 12
    if mode == "long":
        evidence[0]["effect"] = "x" * 241
    n = 3 if mode in ("three", "both") else 0 if mode in ("equal", "unable") else 1
    values = dict(
        choice=choice,
        evidence=evidence[:n],
        tradeoff="",
        extent="line",
        cost="none",
        confidence="medium",
        voice="equal",
        rhythm="A",
        pacing="equal",
        subtext="equal",
        repetition="equal",
        diction="B",
    )
    if mode == "malformed":
        return '{"choice":"B","choice":"A"}'
    if mode == "structural":
        values.pop("voice")
    if mode == "material":
        values.update(cost="material_or_uncertain", tradeoff="Less room to pause.")
    if mode == "weak":
        values.update(confidence="low")
    if mode == "invalid_equal":
        values["choice"] = "equal"
    return encode(values | extra)


def receipt(h, i, **kw):
    return dict(request=h["requests"][i], session="session" + str(i), response=answer(h, i, **kw))


class SessionTests(TestCase):
    def test_strict_host_boundaries(self):
        h, p = plan()
        for choice in ("equal", "unable"):
            self.assertEqual(reader.parse_form(answer(h, 0, mode=choice))["choice"], choice)
            with self.assertRaises(ValueError):
                reader.parse_form(answer(h, 0, choice=choice))
        for choice in ("A", "B"):
            with self.assertRaises(ValueError):
                reader.parse_form(answer(h, 0, choice=choice, evidence=[]))
        for options in [
            dict(mode="three"),
            dict(mode="long"),
            dict(tradeoff=" "),
            dict(cost="minor_acceptable"),
            dict(cost="disqualifying", tradeoff="t" * 241),
            dict(evidence=[dict(a="x" * 181, b="y", effect="fine")]),
        ]:
            with self.assertRaises(ValueError):
                reader.parse_form(answer(h, 0, **options))
        self.assertTrue(
            reader.parse_form(
                answer(
                    h,
                    0,
                    cost="minor_acceptable",
                    tradeoff="x" * 240,
                    evidence=[dict(a="x" * 180, b="y" * 180, effect="z" * 240)],
                )
            )
        )
        self.assertTrue(forms.projected(p[0])["A"])

    def test_loop_scope_and_repeated_required_quotes(self):
        h, _ = plan()
        quote = " ".join("noun" + str(i) for i in range(31))
        repeated = [dict(a=quote, b=quote, effect="Two distinct observations.")] * 2
        self.assertFalse(reader.judgment_loop(answer(h, 0, evidence=repeated)))
        self.assertTrue(reader.judgment_loop(answer(h, 0, mode="loop")))
        self.assertTrue(
            reader.judgment_loop(answer(h, 0, cost="minor_acceptable", tradeoff="echo " * 12))
        )
        self.assertTrue(
            reader.judgment_loop(
                answer(h, 0, evidence=[dict(a="left", b="right", effect=quote)] * 2)
            )
        )

    def test_invalid_tie_split_and_cost_are_separate(self):
        h, p = plan()
        for mode, raw, net in (
            ("equal", "equal", "tie"),
            ("unable", "unable", "withhold"),
            ("side", "split", "split"),
            ("malformed", "unavailable", "withhold"),
            ("structural", "candidate", "withhold"),
            ("invalid_equal", "equal", "withhold"),
            ("weak", "candidate", "withhold"),
            ("material", "candidate", "withhold"),
        ):
            x = [receipt(h, i, mode=mode) for i in (0, 1)]
            result = screen.reconcile(h, p, x, r2.token(h))
            row = result["diagnostics"][0]
            self.assertEqual((row["raw"], row["net"]), (raw, net))
            self.assertEqual(
                result["stop"],
                "measurement" if mode in ("invalid_equal", "malformed", "structural") else None,
            )
        x = [receipt(h, 0, mode="three"), receipt(h, 1, mode="wrong")]
        row = screen.reconcile(h, p, x, r2.token(h))["diagnostics"][0]
        self.assertEqual(
            (row["raw"], row["net"], row["faults"]), ("split", "withhold", ["invalid_evidence"])
        )

    def test_broken_bindings_are_hard_not_measurement(self):
        h, p = plan()
        x = [receipt(h, 0), receipt(h, 1)]
        for bad in (x[::-1], [x[0], x[0]], [x[0] | dict(request="bad")]):
            with self.assertRaises(ValueError):
                screen.reconcile(h, p, bad, r2.token(h))
        with self.assertRaises(ValueError):
            screen.reconcile(h, p[::-1], [], r2.token(h))
        with self.assertRaises(ValueError):
            screen.reconcile(h, p, [], "not-a-pin")
        with self.assertRaises(ValueError):
            screen.reconcile(h, p, [receipt(h, i, mode="three") for i in range(3)], r2.token(h))
        with self.assertRaises(ValueError):
            screen.decide(
                [dict(yes=True, net="candidate", raw="candidate", faults=["malformed"], loops=0)],
                10,
            )

    def test_trigger_at_exact_thresholds(self):
        self.assertEqual(screen.thresholds(10), dict(raw=8, qualified=6, net=5, false=1))

        def rows(right):
            for flag in (True, False):
                for i in range(10):
                    good, bad = ("candidate", "other") if flag else ("other", "candidate")
                    raw = good if i < right else bad
                    yield dict(
                        yes=flag,
                        raw=raw,
                        net=raw if i < 6 or i == 9 else "withhold",
                        faults=[],
                        loops=0,
                    )

        ok = list(rows(8))
        self.assertEqual(screen.decide(ok, 11)["decision"], "supervised_only")
        self.assertEqual(screen.decide(ok, 12)["failed_at"], {"baseline": 20})
        self.assertIn("candidate_raw", screen.decide(list(rows(7)), 10)["failed_at"])
        self.assertFalse(screen.decide(ok[:-1], 11)["first_failure"])
        self.assertEqual(screen.decide(ok[:-1], 11)["decision"], "incomplete")


class ExecutionTests(TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.parent = Path(t.name)
        self.h, self.ps = plan()

    def exercise(self, changes=None, *, name="test", approve=True, default="right", operator=None):
        root = self.parent / name
        seen = []
        reviews = []

        def send(n, p):
            db = r2.load(root / "attempts/reservations.json")
            self.assertEqual(len(db["attempts"]), n)
            self.assertEqual(list(db["attempts"].values())[-1]["status"], "pending")
            self.assertEqual(self.ps[n - 1], p)
            self.assertEqual(n, len(seen) + 1)
            if n == 3:
                self.assertEqual(reviews, [2])
            seen.append(n)
            if n == operator:
                (root / "STOP").touch()
            mode = (changes or {}).get(n, default)
            if mode == "interrupt":
                raise Pending("unknown")
            if mode == "quota":
                raise r2.wire.r.Failure("quota")
            return answer(self.h, n - 1, mode=mode)

        def review(stage, pin, stopped, limit):
            self.assertEqual(stage, "R2-first")
            self.assertEqual(r2.digest(r2.unpack(root / "first-pair.json")), pin)
            self.assertFalse(stopped())
            self.assertEqual(len(seen), 2)
            reviews.append(len(seen))
            return approve

        x = r2.execute(root, self.h, self.ps, fixture=send, review=review)
        self.assertTrue((root / "STOP").is_file())
        y = r2.replay(root, self.h, self.ps, r2.contract(self.h, fixture=True), terminal=True)
        self.assertEqual(y, r2.unpack(root / "results.json"))
        self.assertEqual(x["charged"], len(seen))
        self.assertEqual(x["charged"] + x["unused_closed"], 40)
        self.assertEqual(x["verified"] + x["pending"], len(seen))
        self.assertEqual(x["remaining"], 0)
        self.assertEqual(x["result"], r2.digest(y))
        with self.assertRaises(ValueError):
            r2.execute(root, self.h, self.ps, fixture=send, review=review)
        return x, y["assessment"], reviews

    def test_first_invalid_then_all_remaining(self):
        x, d, review = self.exercise({1: "three"})
        self.assertEqual(
            (x["reason"], x["charged"], x["decision"]),
            ("diagnostic_complete", 40, "supervised_only"),
        )
        self.assertEqual(
            (d["counts"]["invalid"], d["counts"]["candidate_qualified"], review), (1, 9, [2])
        )
        self.assertEqual(d["diagnostics"][0]["net"], "withhold")
        self.assertEqual(d["sessions"][0]["evidence_count"], 3)
        with self.assertRaises(ValueError):
            r2.slot(r2.contract(self.h, fixture=True), 41, self.ps[0])

    def test_partial_health_boundary_and_mixed_modes(self):
        for i, (modes, n, bad, loops) in enumerate(
            [
                ({1: "three", 2: "three"}, 2, 2, 0),
                ({1: "invalid_equal", 3: "structural"}, 3, 2, 0),
                ({1: "malformed", 4: "long"}, 4, 2, 0),
                ({1: "both", 3: "loop"}, 3, 1, 2),
                ({1: "loop", 2: "three", 4: "loop"}, 4, 1, 2),
                ({1: "loop", 2: "three", 3: "three"}, 3, 2, 1),
            ]
        ):
            x, d, g = self.exercise(modes, name=str(i))
            self.assertEqual((x["reason"], x["charged"], x["decision"]), ("measurement", n, "hold"))
            self.assertEqual((d["counts"]["invalid"], d["counts"]["loops"]), (bad, loops))
            self.assertEqual(d["partial"], n % 2)
            self.assertEqual(g, [] if n == 2 else [2])

    def test_fail_and_complete(self):
        x, d, g = self.exercise({1: "wrong", 2: "wrong", 3: "side", 4: "side"}, default="wrong")
        self.assertEqual(
            (x["reason"], x["decision"], x["charged"]), ("diagnostic_complete", "hold", 40)
        )
        self.assertIsNone(d["stop"])
        self.assertEqual(d["diagnostics"][0]["raw"], "other")
        self.assertEqual(d["diagnostics"][1]["raw"], "split")
        self.assertLess(d["first_failure"], 20)
        pin = r2.unpack(self.parent / "test/qualification-failed.json")
        self.assertEqual(pin["attempt"], d["first_failure"] * 2)
        self.assertEqual(g, [2])

    def test_stop_delivery_and_review(self):
        for i, (kwargs, why, pending, n) in enumerate(
            [
                (dict(changes={1: "interrupt"}), "delivery", 1, 1),
                (dict(changes={3: "quota"}), "quota", 1, 3),
                (dict(operator=2), "operator", 0, 2),
                (dict(approve=False), "declined", 0, 2),
            ]
        ):
            x, _, _ = self.exercise(name=str(i), **kwargs)
            self.assertEqual((x["reason"], x["pending"], x["charged"]), (why, pending, n))

    def test_clock_and_tamper(self):
        root = self.parent / "clock"
        x = r2.execute(
            root,
            self.h,
            self.ps,
            fixture=lambda *a: None,
            review=lambda *a: True,
            clock=iter([10, 2399, 2399, 2399, 2399]).__next__,
            monotonic=lambda: 1,
        )
        self.assertEqual((x["reason"], x["charged"]), ("wall", 0))
        self.exercise(approve=False)
        root = self.parent / "test"
        file = next((root / "attempts").glob("?" * 64 + ".json"))
        rec = r2.load(file)
        file.write_text(encode(rec | dict(response="changed")))
        with self.assertRaises(ValueError):
            r2.replay(root, self.h, self.ps, r2.contract(self.h, fixture=True))


class R2DiagnosticTests(TestCase):
    def test_primary_endpoint_survives_failed_screen(self):
        from scripts.main4_readers import r2_diagnostics as analysis

        h, p = plan()
        rows = [
            dict(
                yes=i % 2 == 0,
                consensus="unanimous" if i < 10 else "split",
                size="expanded" if i >= 18 else "shortened",
                scores={k: 1 for k in screen.SHORTCUTS},
            )
            for i in range(20)
        ]
        items = [receipt(h, i, mode="right" if i < 8 else "wrong") for i in range(40)]
        decision = screen.reconcile(h, p, items, r2.token(h))
        self.assertEqual(decision["decision"], "hold")
        self.assertIsNone(decision["stop"])
        s = analysis.describe(rows, decision, ["A more precise image."] * 40)
        self.assertEqual(s["complete_dyads"], 10)
        self.assertEqual(s["methods"]["accept"]["natural_net"], 99)
        self.assertEqual(s["methods"]["net"]["false_approvals"], 8)
        self.assertEqual(s["methods"]["net"]["balanced"], 0.2)
        self.assertEqual(s["effect_mentions"]["diverge_specificity"], 16)
        self.assertEqual(s["slices"]["expanded"]["n"], 2)
        odd = screen.reconcile(h, p, items[:3], r2.token(h))
        q = analysis.describe(rows, odd)
        self.assertEqual(q["compared"], 1)
        self.assertEqual(q["slices"]["draft_won"]["n"], 0)
        self.assertNotIn("balanced", q["methods"]["net"])

    def test_direction_and_health_do_not_hide_each_other(self):
        h, p = plan()
        items = [receipt(h, i, mode="side" if i < 14 else "loop") for i in range(16)]
        s = screen.reconcile(h, p, items, r2.token(h))
        self.assertEqual(s["first_failure"], 5)
        self.assertEqual(s["stop"], "measurement")
        self.assertEqual(s["counts"]["loops"], 2)
        self.assertEqual(s["counts"]["invalid"], 0)
        self.assertEqual(s["counts"]["split"], 7)
        self.assertFalse(s["promotion"])
