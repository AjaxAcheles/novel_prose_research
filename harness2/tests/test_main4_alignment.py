import itertools
import random
import unittest

from scripts.main4.alignment import (
    assemble,
    plan,
    random_hit,
    risks,
    select,
)
from scripts.main4.vignettes import cases


class Changes(unittest.TestCase):
    def test_coverage(self):
        panel, marks = cases()
        self.assertEqual(len(panel), 48)
        self.assertTrue(all(set(r) == {"id", "regions"} for r in panel.values()))
        self.assertEqual(len(set(r["setting"] for r in marks.values())), 8)
        self.assertEqual(sum(r["hard"] for r in marks.values()), 24)

    def test_identity(self):
        a = "“No,” said Mei.\n\nI did not ask her twice."
        p = plan(a, a)
        self.assertFalse(p["groups"] or p["moves"])
        self.assertEqual(assemble(a, a, p, [])["text"], a)

    def test_no_lexical_change(self):
        p = plan("The jar broke. Nothing fell.", "The jar broke.\n\nNothing fell.")
        self.assertEqual(len(p["groups"]), 1)
        self.assertEqual(p["groups"][0]["family"], "general")

    def test_split_and_join(self):
        a = "The phone rang, and he stood beside it. Another day."
        b = "The phone rang. He stood beside it. Another day."
        for x, y in ((a, b), (b, a)):
            p = plan(x, y)
            self.assertEqual(len(p["groups"]), 1)
            self.assertEqual(assemble(x, y, p, [0])["text"], y)

    def test_negative(self):
        for a, b in (
            ("I did not call. I ran.", "I did call. I did not run."),
            ("Mia did not call. Tom did wait.", "Mia did call. Tom did not wait."),
        ):
            self.assertEqual(len(plan(a, b)["groups"]), 1)

    def test_moved(self):
        a, b = "Rae paid at dusk. Fog settled.", "Fog settled. Rae paid at dusk."
        p = plan(a, b)
        self.assertEqual(len(p["moves"]), 2)
        self.assertTrue(all(q["status"].startswith("relocated") for q in p["moves"]))
        r = plan("Rae paid. Rae paid.", "Rae paid.")["moves"]
        self.assertEqual(r[0]["status"], "ambiguous_duplicate")

    def test_quote_owner_and_link(self):
        a = "“Wait,” Iris said. She held it."
        b = "“Wait,” Max said. He held it."
        self.assertEqual(len(plan(a, b)["groups"]), 1)
        a, b = "Jo tried to take the knife. He watched.", "Jo took the knife. He cut the twine."
        self.assertEqual(len(plan(a, b)["groups"]), 1)

    def test_separable(self):
        a = "The jar was blue. A man was waiting."
        b = "The jar was red. A woman was waiting."
        p = plan(a, b)
        self.assertEqual(assemble(a, b, p, [1])["text"], "The jar was blue. A woman was waiting.")
        self.assertEqual(assemble(a, b, p, [0], unresolved=[0])["text"], a)
        with self.assertRaises(ValueError):
            assemble(b, a, p, [1])
        with self.assertRaises(ValueError):
            assemble(a, b, p, [2])

    def test_broken_join(self):
        a, b = (
            "The jar was blue. It fell. Smoke rose.",
            "The jar was (blue. It fell). Smoke vanished.",
        )
        p = plan(a, b)
        self.assertEqual(assemble(a, b, p, [0])["status"], "broken")
        self.assertEqual(assemble(a, b, p, [0])["text"], a)
        self.assertFalse(risks("A short line.") - risks(a))

    def test_repeated_and_unicode(self):
        rng = random.Random(1029)
        for _ in range(175):

            def seq():
                return (
                    " ".join(
                        rng.choices(
                            ["🌿", "é", "She", "A", "left.", "“That”", "no", "\n\n"],
                            k=rng.randrange(1, 28),
                        )
                    ).strip()
                    or "It."
                )

            a, b = seq(), seq()
            p = plan(a, b, [])
            self.assertEqual(assemble(a, b, p, range(len(p["groups"])))["text"], b)

    def test_random(self):
        p = {
            "groups": [
                {
                    "id": i,
                    "size": [1, 1, 1, 5][i],
                    "dedup": int(i == 0),
                    "raw": 1,
                    "families": [],
                    "operator": None,
                }
                for i in range(4)
            ]
        }
        self.assertEqual(select(p, "dedup", 1)[0]["id"], 0)
        self.assertAlmostEqual(random_hit(p, "size_matched", 1, {0}), 1 / 3)
        self.assertAlmostEqual(random_hit(p, "size_matched", 1, {3}), 0)
        for n in (1, 3, 4):
            rows = list(itertools.combinations(range(4), n))
            expected = sum(any(x in [2, 3] for x in r) for r in rows) / len(rows)
            self.assertAlmostEqual(random_hit(p, "uniform", n, {2, 3}), expected)
