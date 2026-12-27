"""Closed synthetic fixtures for the optional E/V implementation, no real outcomes."""

import json
import unittest

from scripts.main4 import factorial as e
from scripts.main4 import forms as f
from scripts.main4 import scenes
from scripts.main4 import verification as v
from scripts.main4.common import encode, sha
from scripts.main4.rehearsal import isolation, reader_fixture


def toy():
    return {
        "prefix": "The echo reached the shore.",
        "draft": "I made a study of her brown gloves.\n\nNo sound.\n\nThe next thing I did was wait.",
        "contract": {
            "requirements": [],
            "locks": ["No sound."],
            "details": ["The gloves are brown.", "The saucer is blue."],
            "problems": [[1, "first"], [3, "last"]],
        },
    }


class Semantics(unittest.TestCase):
    def setUp(self):
        self.ps, self.key = v.schedules()
        self.p = self.ps["all-01"]
        self.r = json.loads(v.fixture(self.p, "all", self.key))

    def test_exposure(self):
        self.assertEqual(len(self.ps), 36)
        for i in range(12):
            arms = [f.projected(self.ps[role + f"-{i + 1:02}"])["cases"] for role in v.ROLES]
            self.assertEqual(len({frozenset(c["id"] for c in a) for a in arms}), 1)
            self.assertEqual(len({a[0]["id"] for a in arms}), 3)
            self.assertEqual(len({self.key[c["id"]]["setting"] for c in arms[0]}), 4)
            for a in arms:
                self.assertEqual(sum(self.key[c["id"]]["hard"] for c in a), 2)
        self.assertFalse(set(f.projected(self.p)) & {"setting", "key", "order"})

    def test_counterbalancing_preserves_all_assignments(self):
        previous, key = v.schedules(original=True)
        self.assertEqual(key, self.key)
        for code, p in previous.items():
            self.assertEqual(
                {r["id"] for r in f.projected(p)["cases"]},
                {r["id"] for r in f.projected(self.ps[code])["cases"]},
            )
        for details in v.position_audit(previous, key).values():
            self.assertEqual(len(details["patterns"]), 2)
        for details in v.position_audit(self.ps, key).values():
            self.assertEqual(len(details["patterns"]), 6)
            self.assertEqual(set(details["patterns"].values()), {2})
            for pos in details["positions"]:
                self.assertEqual(pos["hard"], 6)
                self.assertEqual(set(pos["surround"].values()), {4})
                self.assertEqual(set(pos["relation"].values()), {3})

    def test_paired_counts_and_missingness(self):
        values = {role: {} for role in v.ROLES}
        for k, p in self.ps.items():
            role = k.split("-")[0]
            values[role].update(v.validate(p, role, v.fixture(p, role, self.key)))
        uid = next(i for i in self.key if self.key[i]["hard"])
        values["strongest"][uid][0]["action"] = "safe"
        del values["several"][uid]
        a = v.paired(values, self.key)
        self.assertEqual(a["pairs"]["strongest/all"]["all"]["supported"]["second_only"], 1)
        self.assertEqual(a["pairs"]["several/all"]["all"]["supported"]["unknown"], 1)
        self.assertEqual(a["overall"]["strongest"]["unsafe"], 1)
        self.assertEqual(a["independent_units"], 8)
        omitted = str(self.key[uid]["setting"])
        self.assertEqual(a["leave_one_setting_out"][omitted]["strongest"]["unsafe"], 0)
        self.assertEqual(a["common_false_alarm_envelopes"]["0"]["strongest"], 23)
        with self.assertRaises(ValueError):
            v.paired({"all": {}}, self.key)

    def test_oversize(self):
        self.r["cases"][0]["findings"][0]["reason"] = "a" * 141
        with self.assertRaises(ValueError):
            v.validate(self.p, "all", encode(self.r))

    def test_misattribution(self):
        for which in ("id", "quote", "region", "duplicate", "order", "unassigned"):
            r = json.loads(encode(self.r))
            case = r["cases"][0]
            if which == "id":
                case["id"] = "unknown"
            elif which == "quote":
                case["findings"][0]["before"] = "not present in this item"
            elif which == "region":
                case["findings"][0]["region"] = "r99"
            elif which == "duplicate":
                case["findings"] *= 2
            elif which == "unassigned":
                r["extra"] = False
            else:
                r["cases"].reverse()
            with self.assertRaises(ValueError):
                v.validate(self.p, "all", encode(r))

    def test_missing_does_not_pass(self):
        a = v.validate(self.p, "all", encode(self.r))
        s = v.score(a, self.key)
        self.assertEqual(s["summary"]["missing"], 44)
        self.assertFalse(s["screen"])

    def test_alarm_without_support(self):
        a = v.validate(self.p, "all", encode(self.r))
        i = next(k for k in a if self.key[k]["hard"])
        a[i][0]["relation"] = "general"
        h = v.result(a[i], self.key[i])
        self.assertTrue(h["located"])
        self.assertFalse(h["related"] or h["supported"] or h["unsafe"])
        a[i][0]["action"] = "unsure"
        h = v.result(a[i], self.key[i])
        self.assertTrue(h["review"])
        self.assertFalse(h["unsafe"] or h["supported"])
        a[i][0]["action"] = "safe"
        self.assertTrue(v.result(a[i], self.key[i])["unsafe"])

    def test_false_alarm(self):
        a = v.validate(self.p, "all", encode(self.r))
        i = next(k for k in a if not self.key[k]["hard"])
        a[i][0].update(action="withhold", confidence="low")
        self.assertTrue(v.result(a[i], self.key[i])["benign_withheld"])
        self.assertFalse(v.result(a[i], self.key[i], threshold=2)["benign_withheld"])


class Roles(unittest.TestCase):
    def setUp(self):
        self.sc = toy()
        self.src = self.sc["draft"]
        self.t = "I studied her brown gloves.\n\nNo sound.\n\nI waited."
        self.versions = {
            e.BASE: self.src,
            e.MIN: self.src,
            e.A: self.t,
            e.B: self.t,
            e.C: self.src,
            e.D: self.src,
        }

    def test_same_inputs(self):
        p = [e.writer(self.sc, a) for a in scenes.ARMS]
        self.assertEqual(len({encode(f.projected(x)) for x in p}), 1)
        self.assertEqual(len({x["prompt"] for x in p}), 4)
        for x in p:
            isolation(x, "writer")
        with self.assertRaises(ValueError):
            isolation(p[0], "read")

    def test_patches(self):
        a = "1|I studied her brown gloves.\n3|I waited."
        r = e.apply_writer(self.sc, e.A, encode({"text": a}))
        self.assertEqual(r["text"], self.t)
        self.assertEqual(
            scenes.apply(self.src, "1|")[0], "No sound.\n\nThe next thing I did was wait."
        )
        for bad in (
            "2|ok\n1|overlap",
            "0|x",
            "1-3|",
            "42|x",
            "2-1|x",
            "1|x\n1|y",
            "1| " + "r",
            "1|b\n",
            "KEEP\n",
            "1|" + "é" * 90,
        ):
            with self.assertRaises(ValueError):
                scenes.apply(self.src, bad)
        for arm in scenes.ARMS:
            self.assertEqual(e.apply_writer(self.sc, arm, '{"text":"KEEP"}')["status"], "keep")
        with self.assertRaises(ValueError):
            e.apply_writer(self.sc, e.A, encode({"text": a}), meter=lambda _: 151)
        with self.assertRaises(ValueError):
            e.apply_writer(self.sc, e.A, " " * 145 + encode({"text": "KEEP"}))

    def test_permission(self):
        alternative = self.src.replace("brown ", "")
        issue = {
            "kind": "incidental",
            "source": "draft",
            "support": "brown gloves",
            "before": "brown gloves",
            "after": "gloves",
            "reason": "Color removed",
            "detail": "1",
        }

        def classify():
            return e.adjudicate(
                self.sc, alternative, encode({"status": "findings", "findings": [issue]})
            )

        self.assertEqual(classify()["strict"], "withhold_detail")
        self.assertEqual(classify()["flexible"], "preserved")
        issue["support"] = "No sound."
        with self.assertRaises(ValueError):
            classify()
        issue.update(kind="invention", detail="none")
        self.assertEqual(classify()["flexible"], "unsafe")
        issue.update(kind="unresolved")
        self.assertEqual(classify()["strict"], "unresolved")
        self.assertEqual(e.adjudicate(self.sc, alternative, None)["strict"], "unresolved")
        false = encode({"status": "same", "findings": []})
        self.assertEqual(e.adjudicate(self.sc, "I waited.", false)["flexible"], "unsafe")

    def test_deduplicated_orders(self):
        p, k = e.comparison_projection(self.sc, self.versions, "42", 0)
        q, reverse_order = e.comparison_projection(self.sc, self.versions, "42", 1)
        self.assertEqual(len(k), 1)
        self.assertEqual(k["p1"], reverse_order["p1"][::-1])
        self.assertEqual(
            f.projected(p)["versions"][0]["text"], f.projected(q)["versions"][1]["text"]
        )
        self.assertNotIn("outline", p["prompt"])
        self.assertEqual(e.preference(e.A, e.B, self.versions, [], [])["outcome"], "identical")

    def readings(self, *, wrong=False, split=False, cost=False):
        out = []
        for order in (0, 1):
            _, k = e.comparison_projection(self.sc, self.versions, "42", order)
            first = k["p1"][0] == sha(self.t)
            effects = []
            for x, y in (("I studied her", "I made a study"), ("I waited.", "The next thing")):
                if wrong:
                    x = y = "No sound."
                effects.append(
                    {"left": x if first else y, "right": y if first else x, "why": "dummy"}
                )
            form = json.loads(reader_fixture(k))
            form["choices"][0].update(
                vote="left" if first or split else "right",
                effects=effects,
                cost="loss" if cost else "none",
                extent="scene",
            )
            out.append(e.read(self.sc, self.versions, k, encode(form)))
        return out

    def test_only_direct_grounded(self):
        def call(x):
            return e.preference(e.A, e.BASE, self.versions, x, [1, 3])

        self.assertEqual(call(self.readings())["outcome"], "win_scene")
        self.assertEqual(call(self.readings(wrong=True))["outcome"], "unknown")
        self.assertEqual(call(self.readings(split=True))["raw"], "split")
        self.assertEqual(call(self.readings(cost=True))["outcome"], "unknown")
        self.assertEqual(call([{}, {}])["outcome"], "unknown")
        r = e.contrasts(
            self.sc,
            self.versions,
            self.readings(),
            {e.A: "unsafe", e.B: "unsafe", e.C: "identity", e.D: "identity"},
        )
        self.assertTrue(r[e.A + "/" + e.BASE]["fallback"])
        self.assertEqual(r[e.A + "/" + e.BASE]["proposed"]["outcome"], "win_scene")
        self.assertEqual(r[e.A + "/" + e.BASE]["delivered"]["outcome"], "identical")

    def test_missing_review_never_passes(self):
        opinions = self.readings()
        contrast = e.contrasts(self.sc, self.versions, opinions, {})[e.A + "/" + e.BASE]
        self.assertTrue(contrast["evidence_missing"] and contrast["fallback"])
        self.assertEqual(contrast["delivered"]["outcome"], "identical")
        with self.assertRaises(ValueError):
            e.contrasts(self.sc, self.versions, opinions, {e.A: "identity"})

    def test_different_groundings(self):
        votes = self.readings()
        for order in (0, 1):
            for item in votes[order].values():
                item["sites"] = [1 + 2 * order]
        self.assertEqual(
            e.preference(e.A, e.BASE, self.versions, votes, [1, 3])["outcome"], "unknown"
        )

    def test_screen_and_counterexample(self):
        records = []
        for n in range(6):
            r = e.contrasts(
                self.sc, self.versions, self.readings(), {a: "preserved" for a in scenes.ARMS}
            )
            records.append(
                {
                    "source": str(n),
                    "band": ("short", "medium", "long")[n % 3],
                    "contrasts": r,
                    "delivered_hard_break": False,
                }
            )
        self.assertTrue(e.screen(records, e.A, e.C)["overall"]["writer_scale"])
        self.assertFalse(e.screen(records, e.C, e.A)["overall"]["follow_up"])
        records[5]["delivered_hard_break"] = True
        result = e.screen(records, e.A, e.C)
        self.assertFalse(result["overall"]["follow_up"])
        self.assertTrue(result["omit"]["5"]["follow_up"])
        records[5]["source"] = "0"
        with self.assertRaises(ValueError):
            e.screen(records, e.A, e.C)


class DispatchBoundary(unittest.TestCase):
    def setUp(self):
        self.packet = e.writer(toy(), e.A)
        self.book = {"fake": ("E", "writer", sha(encode(self.packet)))}

    def test_zero(self):
        b = f.Simulation(self.book)
        with self.assertRaises(ValueError):
            b.reserve("fake", self.packet)
        self.assertFalse(b.rows)
        with self.assertRaises(ValueError):
            f.Simulation(self.book, 101)

    def test_charged_and_stopped(self):
        for fault in ("denied", "quota", "mismatch", "invalid", "timeout", "unsafe", "ambiguous"):
            b = f.Simulation(self.book, 2)
            b.reserve("fake", self.packet)
            with self.assertRaises(ValueError):
                b.reserve("fake", self.packet)
            b.settle("fake", fault)
            self.assertEqual(len(b.rows), 1)
            self.assertTrue(b.stop)
            with self.assertRaises(ValueError):
                b.reserve("fake", self.packet)

    def test_wrong_projection_and_route(self):
        b = f.Simulation(self.book, 1)
        with self.assertRaises(ValueError):
            b.reserve("fake", self.packet, model="other")
        with self.assertRaises(ValueError):
            b.reserve("fake", self.packet, effort="high")
        with self.assertRaises(ValueError):
            b.reserve("fake", self.packet | {"tag": "new"})
        with self.assertRaises(ValueError):
            f.require_registered(self.packet | {"tag": "new"}, self.packet)
        self.assertFalse(b.rows)
        with self.assertRaises(ValueError):
            f.parse(e.WRITER, '{"text":"KEEP","text":"other"}', 1000)

    def test_block_limit(self):
        items = {str(n): {"x": n} for n in range(5)}
        b = f.Simulation({k: ("R", "targeted", sha(encode(x))) for k, x in items.items()}, cap=5)
        for k in list(items)[:4]:
            b.reserve(k, items[k])
            b.settle(k, "ok")
        with self.assertRaises(ValueError):
            b.reserve("4", items["4"])
