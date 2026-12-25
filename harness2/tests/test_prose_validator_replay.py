"""Offline validator controls. No benchmark scenes, external calls or judges."""
import unittest

from scripts import connected_validator_replay as replay
from scripts import b15_linguistics as ling


class Transport(unittest.TestCase):
    def test_complete_and_recoverable(self):
        for closing in ("", "[/P1]"):
            body = 'Rain fell.\n\n“Come in.”'
            self.assertEqual(replay.recover("[P1]" + body + closing, "stop"), body)

    def test_ambiguous_truncated_or_meta(self):
        for ans in ("[P1]Rain fell", "[P1]Rain. [P1]Snow.", "Here it is. [P1]Rain.",
                    "[P1]Rain.\nNote: a change.", "[P2]Rain.", "[P1]Rain.[/P2]",
                    "[P1]Rain.\n# Summary.", "[P1]Rain.\n<end>."):
            self.assertIsNone(replay.recover(ans, "stop"))
        self.assertIsNone(replay.recover("[P1]Rain.", "length"))

    def test_cosmetic(self):
        text = "Rain fell.\n\nHe ran."
        self.assertEqual(replay.selector(text, 0, len(text), "Rain fell. He ran."), "cosmetic")

    def test_rejections_in_denominator(self):
        zero = dict(scene_edit=0, passage_edit=0, scene_delta=0, passage_delta=0)
        change = dict(scene_edit=.04, passage_edit=.2, scene_delta=.08, passage_delta=.5)
        rows = [dict(arm=arm, decisions=dict.fromkeys(replay.VARIANTS, decision),
                     raw=change, unchanged=zero) for arm in replay.ARMS
                for decision in ("accepted", "roles")]
        totals = replay.aggregate(rows)["T"]["both"]
        self.assertEqual((totals["changed"], totals["substantial"]), (2,2))
        self.assertEqual(totals["scene_delta"], .04)
        self.assertEqual(totals["scene_edit"], .02)


class Safety(unittest.TestCase):
    risks = [
        ("She did not take the letter.", "She did take the letter.", "negation"),
        ("She did not turn but waited.", "She turned but did not wait.", "negation"),
        ("She took the letter.", "She takes the letter.", "tense"),
        ("They carried fifteen bags.", "They carried fifty bags.", "quantity"),
        ("They carried two bags and three boxes.", "They carried two boxes and three bags.", "quantity"),
        ("She suspected he had left.", "She knew he had left.", "uncertainty"),
        ("He might leave by noon.", "He must leave by noon.", "uncertainty"),
        ("He left before she arrived.", "He left after she arrived.", "logic"),
        ("He followed her.", "She followed him.", "roles"),
    ]
    safe = [
        ("She waited. Quietly she left.", "She waited. Silently she left."),
        ("He slowly opened the door.", "He opened the door slowly."),
    ]
    name = ("Mara opened the door.", "Julia opened the door.")

    @classmethod
    def setUpClass(cls):
        try:
            replay.b1.probe_isolation()
        except RuntimeError as exc:
            raise unittest.SkipTest(str(exc))
        cls.docs = ling.parse(s for pair in cls.risks+cls.safe+[cls.name] for s in pair[:2])

    def trial(self, a, b):
        return replay.decisions(a, 0, len(a), "[P1]"+b, "stop", self.docs)[0]

    def test_specific_risks(self):
        for a,b,risk in self.risks:
            with self.subTest(risk=risk,source=a):
                self.assertIn(risk, ling.factual_flags(self.docs[a], self.docs[b]))
                self.assertNotEqual(self.trial(a,b)["T+C+F"], "accepted")

    def test_initial_name_substitution(self):
        self.assertEqual(self.trial(*self.name)["T+C"], "name_sequence")

    def test_harmless_rewrites(self):
        for a,b in self.safe:
            self.assertEqual(self.trial(a,b)["T+C+F"], "accepted")
        self.assertEqual(self.trial(*self.safe[0])["T"], "added_capitalized_token")
