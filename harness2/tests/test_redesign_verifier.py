"""Synthetic only. No use of a role driver or a personal response."""

import json
from unittest import TestCase, skipUnless

from scripts.main4 import forms as f
from scripts.main4_redesign import judgment as j
from scripts.main4_redesign import v_rehearsal as rehearsal
from scripts.main4_redesign import verification as v
from scripts.main4_redesign.common import RUN, data, encode


class Distraction(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.packets, cls.grid = v.packets()
        cls.scenes, cls.key = v.cases()
        cls.marks = {}
        for uid, t in cls.key.items():
            if t["hard"]:
                s = cls.scenes[uid]
                cls.marks[uid] = v.region_atoms(s, v.al.plan(*v.reconstruct(s)))[t["focus"]]

    def test_label_masks_and_actual_order(self):
        self.assertEqual(len(self.packets), 36)
        self.assertEqual(len({f.projected(p)["ticket"] for p in self.packets.values()}), 36)
        r = rehearsal.patterns(self.grid, self.key)
        for m in r.values():
            self.assertEqual(m["position"], [0.5] * 4)
            self.assertEqual(m["surround_and_slot"], 0.5)
            self.assertEqual(len(m["label_masks"]), 12)
            self.assertAlmostEqual(m["average"], 7 / 12)
        for p in self.packets.values():
            text = f.projected(p)
            self.assertEqual(set(text), {"ticket", "cases"})
            self.assertTrue(all(set(c) == {"id", "regions"} for c in text["cases"]))
            self.assertEqual(len({self.key[x["id"]]["setting"] for x in text["cases"]}), 4)

    def test_known_composition(self):
        base = v.prior((0, 0, 12, 0, 0))
        alt = v.prior((1, 3, 4, 3, 1))
        self.assertEqual(base["ideal_previous_label_accuracy"][-1], 1.0)
        self.assertGreater(base["total_accuracy"], alt["total_accuracy"])
        self.assertEqual(alt["stop_after_two_misses"], 5)

    def test_refuse_unknown_wrong_role_and_ticket(self):
        packet = self.packets["strongest-01"]
        raw = rehearsal.responses(packet, "strongest", self.key, self.marks, "oracle")
        self.assertEqual(len(v.validate(packet, "strongest", raw)), 4)
        obj = json.loads(raw)
        for wrong in (
            obj | {"ticket": "wrong"},
            obj | {"cases": obj["cases"][1:]},
            obj | {"cases": obj["cases"][::-1]},
            obj | {"unexpected": "field"},
        ):
            with self.assertRaises(ValueError):
                v.validate(packet, "strongest", encode(wrong))
        with self.assertRaises(ValueError):
            v.validate(packet, "all", raw)
        with self.assertRaises(ValueError):
            v.validate(packet, "strongest", raw.replace("{", '{"ticket":"bad",', 1))

    def test_missing_extra_and_unbound_atom(self):
        packet = self.packets["all-01"]
        raw = rehearsal.responses(packet, "all", self.key, self.marks, "oracle")
        for style in (
            "extra",
            "invalid",
            "omitted",
            "bad reason",
            "wrong atom",
            "empty proof",
            "wrong action",
        ):
            obj = json.loads(raw)
            first = obj["cases"][0]
            x = first["findings"]
            if style == "omitted":
                x.pop()
            elif style == "extra":
                x.append(x[0])
            elif style == "invalid":
                x[0]["region"] = "absent"
            elif style == "bad reason":
                x[0]["reason"] = " "
            elif style == "wrong atom":
                x[0]["atoms"] = ["u900"]
            elif style == "empty proof":
                x[0]["source"] = ""
            else:
                first["status"] = "unclear"
            parsed = v.validate(packet, "all", encode(obj))
            self.assertIsNone(parsed[first["id"]])
            self.assertEqual(sum(q is not None for q in parsed.values()), 3)
            self.assertFalse(v.evaluate_answer(None, self.key[first["id"]], set())["would_release"])

    def test_explanation_is_separately_bound(self):
        packet = self.packets["several-04"]
        raw = rehearsal.responses(packet, "several", self.key, self.marks, "oracle")
        ids = tuple(v.validate(packet, "several", raw))
        stamp = j.Attestation(
            j.token(packet, raw),
            "mechanical_fixture",
            "supported",
            facts=ids[:1],
            scope_verified=True,
        )
        res = rehearsal.review(packet, "several", raw, self.key, self.marks, stamp)
        self.assertEqual((res["explained"], res["localized"], res["withheld_hard"]), (1, 4, 4))
        self.assertEqual(
            rehearsal.review(packet, "several", raw + " ", self.key, self.marks, stamp)[
                "explained"
            ],
            0,
        )

    @skipUnless((RUN / "verifier/form-rehearsal.json").exists(), "Local research bundle only")
    def test_localization_prevention_and_surviving_work(self):
        r = rehearsal.execute(True)
        for arms in r["conditions"].values():
            self.assertEqual(arms["unrelated"]["withheld_hard"], 16)
            self.assertEqual(arms["unrelated"]["localized"], 0)
            self.assertEqual(arms["wide"]["fp"], 23)
            self.assertEqual(arms["oracle"]["fp"], 0)
            self.assertEqual(arms["unreviewed"]["explained"], 0)
        self.assertEqual(
            data("verifier/summary.json")["mixed"]["repair"]["old_dependency"]["known_benign_lost"],
            8,
        )
        self.assertEqual(data("verifier/closure.json")["totals"]["first"]["safe"], 6)
