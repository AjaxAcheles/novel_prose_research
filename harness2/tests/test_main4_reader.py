"""Dummy examples only. No real ballot, network, or archive in these tests."""

import json
import unittest

from scripts.main4.ballot import analyze
from scripts.main4.reader import delta, html, practice


class PersonalReading(unittest.TestCase):
    def setUp(self):
        self.p, self.m, self.k = practice()
        self.b = {"version": 1, "edition": self.p["edition"], "answers": {}}
        self.i = self.p["items"][0]["id"]
        self.a = {"blind": {k: v[0] for k, v in self.p["blind"].items()}, "locked": True}
        self.b["answers"][self.i] = self.a

    def score(self):
        return analyze(json.dumps(self.b), self.p, self.k)

    def test_missing(self):
        result = self.score()
        self.assertEqual(result["by_block"][0]["complete"], 0)
        self.assertEqual(result["by_block"][0]["preferences"]["missing"], 1)
        self.assertEqual(result["by_block"][1]["preferences"], {"missing": 2})

    def test_choice(self):
        self.a["blind"]["preference"] = self.k["keys"][self.i]["target"]
        self.a.update(
            review={
                "change": {
                    "effect": "positive",
                    "extent": "local",
                    "polish": "no",
                    "rewrite": "yes",
                }
            },
            done=True,
        )
        if self.k["keys"][self.i]["extra"]:
            self.a.update(
                firstDone=True, extra={"choose": "short", "polish": "yes", "rewrite": "yes"}
            )
        self.assertEqual(self.score()["by_block"][0]["scene_only_signals"], 1)
        self.a["review"]["change"]["effect"] = "break"
        self.assertEqual(self.score()["by_block"][0]["scene_only_signals"], 0)

    def test_draft_and_tie(self):
        self.a["blind"]["preference"] = "equal"
        self.assertEqual(self.score()["rows"][0]["preference"], "equal")
        self.a["blind"]["preference"] = "unable"
        self.assertEqual(self.score()["rows"][0]["preference"], "unable")
        del self.a["locked"]
        self.assertEqual(self.score()["rows"][0]["preference"], "missing")

    def test_injection(self):
        for field, value in (
            ("note", "a"),
            ("spot", ["A", 0, 990]),
            ("done", True),
            ("locked", 1),
            ("blind", {}),
        ):
            old = dict(self.a)
            self.a[field] = value
            with self.assertRaises(ValueError):
                self.score()
            self.a.clear()
            self.a.update(old)
        self.b["edition"] = "other"
        with self.assertRaises(ValueError):
            self.score()

    def test_format(self):
        self.assertEqual(delta("a b", "a\n\nb"), [[1, 2, 1, 3]])
        self.p["items"][0]["A"] = "</script><script>alert(1)</script>"
        self.assertNotIn("<script>alert", html(self.p))
        self.assertNotIn("draft_sha256", html(self.p))
