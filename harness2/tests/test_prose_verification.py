"""Synthetic development examples. Never import or enumerate a manuscript panel."""

import json
from unittest import TestCase

from scripts import prose_relation_audit as check
from scripts import prose_verify_study as study


class Probe(TestCase):
    def test_preference_and_outcome_cannot_reach_inference(self):
        with self.assertRaises(TypeError):
            check.inspect("a", "b", family="motion")
        with self.assertRaises(TypeError):
            check.inspect("a", "b", status="pass")
        with self.assertRaises(ValueError):
            check.inspect("", "text")
        with self.assertRaises(ValueError):
            check.inspect("too " * 1801, "text")

    def test_precedence_and_history(self):
        args = {"context_before": "Andi owned the key.", "outline": "The key belonged to Moro."}
        old = "Moro owned the key."
        r = check.inspect(old, old, **args)["typed"]
        self.assertEqual(r["action"], "allow")
        self.assertEqual(r["history"][0]["status"], "inherited")
        self.assertEqual(r["history"][0]["authority"], "context_before")
        self.assertEqual(
            check.inspect("Andi owned the key.", old, **args)["typed"]["action"], "block"
        )

    def test_source_addresses(self):
        a, b = "It vanished. She left.", "It nearly vanished. She walked out."
        x = check.inspect(a, b)
        self.assertTrue(x["edits"])
        for rec in x["edits"]:
            self.assertNotEqual(a[slice(*rec["source"])], b[slice(*rec["revision"])])
            self.assertLessEqual(rec["source"][1], len(a))
            self.assertLessEqual(rec["revision"][1], len(b))

    def test_scope_and_retrieval(self):
        a, b = "We always ate, and we paid.", "We ate, and we always paid."
        r = check.inspect(a, b)
        self.assertFalse(r["generic"]["alerts"])
        self.assertIn("frequency", {a["family"] for a in r["typed"]["alerts"]})
        self.assertTrue(all(a in r["typed"]["retrieved"] for a in r["typed"]["alerts"]))

    def test_general_review_is_not_detection(self):
        r = check.inspect("A bowl cracked.", "A bowl melted.")
        self.assertTrue(r["typed"]["unlocalized"])
        self.assertFalse(r["typed"]["alerts"])
        self.assertFalse(r["review_all"]["alerts"])

    def test_canonical_contraction(self):
        self.assertEqual(
            check.inspect("We did not go.", "We didn't go.")["typed"]["action"], "allow"
        )

    def test_unchanged(self):
        for arm in ("typed", "literal", "generic", "review_all"):
            r = check.inspect("Nothing.", "Nothing.")[arm]
            self.assertFalse(r["alerts"])
            self.assertEqual(r["action"], "allow")


class Natural(TestCase):
    def test_blinded_input(self):
        args = ("She came. He ran.", "She came. He walked.")
        prompt, schema, spans = study.material(*args)
        data = json.loads(prompt)
        self.assertEqual(set(data), {"regions"})
        self.assertNotIn("gate", prompt)
        self.assertNotIn("round", prompt)
        self.assertEqual(schema["properties"]["id"]["enum"], ["2"])
        self.assertEqual(set(data["regions"][0]), {"id", "both"})
        for k, t in zip(("D", "R"), args, strict=True):
            self.assertEqual("".join(t[slice(*s[k])] for s in spans), t)

    def test_rotation_deduplication(self):
        pool = {
            s: {
                g: [{"output": s + g + str(i), "receipt": s + str(i), "tag": g} for i in range(3)]
                for g in "abc"
            }
            for s in ("pass", "reject", "small")
        }
        a = study.sample(pool, 3)
        self.assertEqual(len(a), 9)
        self.assertEqual(len({r["output"] for r in a}), 9)
        self.assertTrue(all(sum(r["tag"] == g for r in a) == 3 for g in "abc"))
        self.assertEqual(study.sample(pool, 3), a)
        with self.assertRaises(ValueError):
            study.sample(pool, 10)

    def test_missing_stays_missing(self):
        class Empty:
            def call(self, *args):
                return None

        r = study.annotate(Empty(), {}, {"k": ("One.", "Two.")})
        self.assertEqual(r["k"]["status"], "missing")

    def test_only_accepted_address_receives_quotation(self):
        class Note:
            def call(self, *args):
                return {
                    "id": "2",
                    "source_claim": "he ran",
                    "new_claim": "he walked",
                    "reason": "pace",
                    "status": "changed",
                }

        a = "She came. He ran."
        b = "She came. He walked."
        r = study.annotate(Note(), {}, {"k": (a, b)})
        self.assertEqual(a[slice(*r["k"]["region"]["D"])], " He ran.")


class Metrics(TestCase):
    def test_requires_right_family_and_intersection(self):
        from scripts.prose_verification_results import localization

        important = {"source": [2, 7]}
        flag = {"family": "degree", "source": [1, 4], "revision": [0, 4]}
        self.assertFalse(localization("motion", important, [flag]))
        self.assertFalse(localization("degree", important, [flag | {"source": [7, 10]}]))
        self.assertFalse(localization("degree", important, [flag | {"source": [4, 4]}]))
        self.assertTrue(localization("degree", important, [flag]))

    def test_fixtures_distinct_and_nonvacuous(self):
        from scripts.prose_verification_results import controls, structural

        data = controls()
        self.assertEqual(len(data["items"]), 96)
        self.assertEqual(len(data["craft"]["items"]), 24)
        self.assertEqual(data["summary"]["review_all"]["localized"], 0)
        self.assertEqual(len(data["summary"]["review_all"]["benign_withheld"]), 24)
        self.assertFalse(data["memory"]["live_store_changed"])
        self.assertEqual(structural(data), structural(controls()))

    def test_no_model_dependent_metadata(self):
        from scripts.prose_context_preflight import FIELDS, FLAGS, screen

        phase = {"admit_contextual_trial": True}

        def item(n):
            return (
                {k: k + str(n) for k in FIELDS}
                | dict.fromkeys(FLAGS, True)
                | {
                    "draft_words": [500, 750, 1500][n % 3],
                    "prefix_words": 900,
                    "scope": "local_development",
                    "split": "new_development",
                }
            )

        data = [item(n) for n in range(24)]
        self.assertTrue(screen(phase, data, set())["eligible_to_preflight"])
        self.assertFalse(screen({}, data, set())["eligible_to_preflight"])
        self.assertFalse(screen(phase, data, {"work20"})["eligible_to_preflight"])
        data[4]["creator_group"] = data[1]["creator_group"]
        data[5]["ancestry_record"] = ""
        data[6]["consent"] = False
        decision = screen(phase, data, set())
        self.assertEqual(decision["missing"], [1, 1, 1])
        self.assertEqual(decision["calls"], 0)
        with self.assertRaises(ValueError):
            screen(phase, [item(2) | {"draft": "not permitted"}], set())
        with self.assertRaises(ValueError):
            screen(phase, [item(0)] * 25, set())

    def test_analyst_view_quotes_are_escaped(self):
        from scripts.prose_proxy_report import painted

        before, after = painted("He sat.", "He <ran> & wept.")
        self.assertIn("<del>", before)
        self.assertIn("<ins>", after)
        self.assertIn("&amp;", after)
        self.assertNotIn("<ran>", after)
