"""Invented R3 controls only. No corpus, prior answer or provider required."""

from __future__ import annotations

import random
from unittest import TestCase

from scripts.datasets.local_research.view import token
from scripts.main4 import alignment, forms
from scripts.main4.common import encode
from scripts.main4_readers import reading_v3 as reader


def response(code="C1", **extra):
    obj = dict(
        choice="A",
        confidence="medium",
        grounding="local",
        cost="none",
        tradeoff="",
        evidence=[dict(id=code, effect="The sound feels closer to the narrator.")],
    )
    return encode(obj | extra)


def item(p, n, raw):
    return dict(request=token(p), response=raw, session=f"t{n}")


def example(i=0):
    return (
        f"The gates clanged. We waited at pier {i}. Rain fell on the glass.",
        f"The gates rang. We waited at pier {i}. Rain beat on the glass.",
    )


def panel():
    packets = []
    keys = []
    for i in range(12):
        arm = "human_ai" if i % 2 == 0 else "ai_draft"
        first = (i // 2) % 2
        keys.append(
            dict(
                arm=arm,
                winner="first" if i % 2 == 0 or i < 6 else "second",
                group=str(i),
                first=first,
            )
        )
        packets.extend(reader.pair(*example(i))[:: 1 - 2 * first])
    host = dict(
        reader=reader.VERSION,
        authorized=0,
        keys=keys,
        requests=list(map(token, packets)),
        cap=24,
        wall_seconds=1500,
        model="gpt-6.2-sol",
        effort="medium",
        retries=0,
        subscription_only=True,
        max_invalid=2,
        max_loops=2,
        first_pair_review=True,
        promotion=False,
        roles=dict(literary=24, writer=0, repair=0, fidelity=0, research=0),
    )
    return host, packets


class Symmetry(TestCase):
    def check_reversal(self, a, b):
        ps = reader.pair(a, b)
        self.assertEqual(ps, [reader.packet(a, b), reader.packet(b, a)])
        self.assertEqual(reader.pair(b, a), ps[::-1])
        x, y = map(forms.projected, ps)
        self.assertEqual((x["A"], y["B"]), (a, a))
        self.assertEqual((x["B"], y["A"]), (b, b))
        self.assertEqual(set(x), {"A", "B", "references", "preceding"})
        self.assertEqual(ps[0]["schema"], ps[1]["schema"])
        self.assertEqual(len(x["references"]), len(y["references"]))
        for i, (before, after) in enumerate(zip(x["references"], y["references"], strict=True), 1):
            self.assertEqual(set(before), {"id", "A", "B"})
            self.assertEqual(before["id"], f"C{i}")
            self.assertEqual(before, dict(id=after["id"], A=after["B"], B=after["A"]))
            self.assertNotEqual(before["A"], before["B"])
            for k in ("A", "B"):
                t = before[k]
                self.assertTrue(t.strip() and len(t) <= 180)
                self.assertEqual(x[k].find(t), x[k].rfind(t))
                self.assertIn(t, x[k])
        return x["references"]

    def test_edges_and_whitespace(self):
        for x, y in [
            ("A ferry.", "A blue ferry."),
            ("Rain.", "Hard rain."),
            ("Please wait.", "Please wait. Stay."),
            ("Rain…", "Rain!"),
            ("It stopped. Go.", "It stopped.\n\nGo."),
            ("Go. Go.", "Go."),
            ("Then Jo called for Kit.", "Jo then called for Kit."),
            ("“Go,” said Renée.", "“Stay,” said Renée."),
            ("Walk home now.", "Now walk home."),
        ]:
            with self.subTest(x=x):
                self.assertTrue(self.check_reversal(x, y))
        with self.assertRaises(ValueError):
            reader.catalog("No.", "No.")

    def test_misses_are_not_invented_evidence(self):
        a = "A" * 190
        b = "B" * 191
        self.assertFalse(self.check_reversal(a, b))
        q = reader.packet(a, b)
        for reason in ("missing", "nonlocal"):
            v = reader.assess(q, item(q, 1, response(grounding=reason, evidence=[])), 0)
            self.assertFalse(v["invalid"])
            self.assertEqual((v["raw"], v["problem"]), ("first", reason))
            abstain = reader.assess(
                q, item(q, 2, response(choice="unable", grounding=reason, evidence=[])), 1
            )
            self.assertFalse(abstain["invalid"])
            self.assertEqual(abstain["raw"], "unable")
        self.assertTrue(reader.assess(q, item(q, 1, response()), 0)["invalid"])

    def test_many_ambiguous_alignments(self):
        ran = random.Random(831)
        count = 0
        for _ in range(90):
            a, b = (
                " ".join(ran.choices(["red", "tile", "door", "she", "ran"], k=14)) for _ in range(2)
            )
            one = alignment.atoms(a, b)
            two = [alignment.Patch(z.new, z.old) for z in alignment.atoms(b, a)]
            count += one != two
            self.check_reversal(a, b)
        self.assertGreater(count, 10)

    def test_unique_opaque_keys_and_explanations(self):
        p = reader.packet(*example())
        self.assertEqual(len(forms.projected(p)["references"]), 2)
        test_id = dict(id="C1", effect="The echo sharpens the cadence.")
        for raw in [
            response("C3"),
            response(evidence=[]),
            response(evidence=[test_id] * 2),
            response(evidence=[test_id] * 3),
            response(evidence=[dict(id="C1", effect="[C1].")]),
            response(choice="equal"),
            response(choice="unable"),
            response(grounding="missing"),
            response(cost="none", tradeoff="Voice"),
            response(cost="minor_acceptable"),
            "{}",
            '{"choice":"A","choice":"B"}',
        ]:
            self.assertTrue(reader.assess(p, item(p, 5, raw), 0)["invalid"])
        for choice in ("unable", "equal"):
            self.assertFalse(
                reader.assess(
                    p, item(p, 4, response(choice=choice, grounding="none", evidence=[])), 0
                )["invalid"]
            )
        forged = p | {"prompt": p["prompt"].replace('"C1"', '"X1"')}
        with self.assertRaises(ValueError):
            reader.assess(forged, item(forged, 6, response()), 0)


class Workflow(TestCase):
    def setUp(self):
        self.h, self.p = panel()
        self.receipts = []
        for i, p in enumerate(self.p):
            key = self.h["keys"][i // 2]
            win = key["winner"] == "first"
            a_first = key["first"] == i % 2
            self.receipts.append(item(p, i, response(choice="A" if win == a_first else "B")))

    def run_prefix(self, n):
        return reader.reconcile(self.h, self.p, self.receipts[:n], token(self.h))

    def test_complete_diagnostic_separate_arms(self):
        q = self.run_prefix(24)
        self.assertEqual(q["measured"], {"human_ai": 6, "ai_draft": 6})
        self.assertTrue(all(x["net_hit"] and x["shared"] == ["C1"] for x in q["rows"]))
        self.assertFalse(q["promotion"])
        self.assertIsNone(q["stop"])

    def test_two_strikes_and_distinct_counters(self):
        self.receipts[0]["response"] = response("C9")
        q = self.run_prefix(6)
        self.assertEqual(q["rows"][0]["net"], "withhold")
        self.assertIsNone(q["stop"])
        loop = [dict(id="C1", effect="again " * 10)]
        self.receipts[3]["response"] = response(evidence=loop)
        self.assertIsNone(self.run_prefix(4)["stop"])
        self.receipts[4]["response"] = response(evidence=loop)
        self.assertEqual(self.run_prefix(5)["stop"], "measurement")
        self.assertEqual(self.run_prefix(5)["partial"], 1)
        with self.assertRaises(ValueError):
            self.run_prefix(6)
        self.receipts[1]["response"] = "{}"
        self.assertEqual(self.run_prefix(2)["invalid"], 2)
        self.assertEqual(self.run_prefix(2)["stop"], "measurement")

    def test_nonlocal_split_and_unshared(self):
        self.receipts[0]["response"] = response(grounding="nonlocal", evidence=[])
        self.receipts[2]["response"] = response("C2")
        self.receipts[4]["response"] = response(choice="A")
        q = self.run_prefix(6)
        self.assertEqual(q["invalid"], 0)
        self.assertEqual([r["net"] for r in q["rows"]], ["withhold", "withhold", "split"])
        self.assertTrue(all(not r["net_hit"] for r in q["rows"]))

    def test_boundaries(self):
        original = token(self.h)
        self.h["cap"] = 25
        with self.assertRaises(ValueError):
            self.run_prefix(0)
        self.h["cap"] = 24
        self.receipts[0]["session"] = self.receipts[1]["session"]
        with self.assertRaises(ValueError):
            self.run_prefix(2)
        self.receipts[0]["session"] = "extra"
        self.receipts.reverse()
        with self.assertRaises(ValueError):
            self.run_prefix(2)
        self.h["keys"][0]["group"] = self.h["keys"][1]["group"]
        with self.assertRaises(ValueError):
            self.run_prefix(0)
        with self.assertRaises(ValueError):
            reader.validate(self.h, self.p, original)

    def test_review_and_hard_stops(self):
        self.receipts[0]["response"] = response("C9")
        a = self.run_prefix(2)
        self.assertEqual(reader.boundary(a, charged=2, elapsed=44), "first_pair_review")
        self.assertEqual(
            reader.boundary(a, charged=2, elapsed=44, review=True), "eligible_subject_to_grant"
        )
        for reason in ("scope", "quota", "delivery", "privacy", "operator", "route", "accounting"):
            self.assertEqual(
                reader.boundary(a, charged=2, elapsed=44, review=True, fault=reason), "hard_stop"
            )
        self.assertEqual(reader.boundary(a, charged=3, elapsed=44, review=True), "hard_stop")
        self.assertEqual(reader.boundary(a, charged=2, elapsed=1500, review=True), "hard_stop")
        self.assertEqual(reader.boundary(a, charged=2, elapsed=44, review=False), "hard_stop")
        self.assertEqual(
            reader.boundary(self.run_prefix(24), charged=24, elapsed=1210, review=True), "complete"
        )
        self.receipts[1]["response"] = response("C8")
        self.assertEqual(reader.boundary(self.run_prefix(2), charged=2, elapsed=40), "measurement")
