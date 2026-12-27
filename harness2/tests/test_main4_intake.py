import unittest

from scripts.main4 import intake as x
from scripts.main4.common import encode, sha


def record(i, **override):
    def make(k):
        return sha(str(i) + k)[:18]

    return {
        **{k: make(k) for k in x.OPAQUE},
        **{k: sha(make(k)) for k in x.HASH},
        **{k: [] for k in x.LIST},
        **{k: k not in ("remote_ok", "withdrawn", "prior_exposure") for k in x.FLAGS},
        "series": None,
        "split": "development",
        "genre": "mystery",
        "pov": "first",
        "prefix_words": 990,
        "draft_words": [500, 750, 1500][i % 3],
        "outline_hash": None,
        **override,
    }


def proof(r):
    return {
        "binding": sha(encode(r)),
        "reviewer": "fixture_only_01",
        "checked": "2026-01-01",
        "expires": "2027-01-01",
        "checks": dict.fromkeys(x.CHECKS, True),
    }


def intake(rows):
    return x.screen(rows, {r["id"]: proof(r) for r in rows}, "2026-12-27")


class Admission(unittest.TestCase):
    def test_balanced(self):
        rows = [record(i) for i in range(18)]
        a = intake(rows)
        self.assertEqual(a, intake(rows[::-1]))
        self.assertEqual(len(a["provisional_ids"]), 12)
        self.assertTrue(a["minimum_development_coverage"])
        self.assertFalse(a["dispatch_allowed"] or a["phase_c_unlocked"])

    def test_transitive_rejected(self):
        a = record(1)
        b = record(2, author=a["author"], withdrawn=True)
        c = record(3, ancestors=[b["lineage"]], split="training")
        self.assertFalse(intake([a, b, c])["provisional_ids"])

    def test_generators_and_overlap(self):
        a = record(1)
        b = record(2, generator=a["generator"])
        result = intake([a, b])
        self.assertEqual(result["creator_work_components"], 2)
        self.assertEqual(result["including_generator_links"], 1)
        b["split"] = "confirmation"
        self.assertFalse(intake([a, b])["provisional_ids"])
        b = record(2, prefix_hash=a["draft_hash"])
        self.assertEqual(len(intake([a, b])["provisional_ids"]), 1)

    def test_no_rights(self):
        for k in ("withdrawn", "prior_exposure"):
            self.assertFalse(intake([record(1, **{k: True})])["provisional_ids"])
        a = record(7, remote_ok=True)
        self.assertFalse(intake([a])["dispatch_allowed"])
        for day in ("2025-12-31", "2027-01-01"):
            self.assertFalse(x.screen([a], {a["id"]: proof(a)}, day)["provisional_ids"])
        old = proof(a)
        a["draft_words"] += 1
        self.assertFalse(x.screen([a], {a["id"]: old}, "2026-12-27")["provisional_ids"])
        self.assertFalse(x.screen([a], {}, "2026-12-27")["provisional_ids"])

    def test_schema_and_windows(self):
        for r in (
            record(1, prose="no text"),
            record(1, local_ok=1),
            record(1, series=".."),
            record(1, draft_words=True),
        ):
            with self.assertRaises(ValueError):
                intake([r])
        for r in (
            record(1, prefix_words=899),
            record(2, prefix_words=1101),
            record(3, draft_words=1501),
        ):
            self.assertFalse(intake([r])["provisional_ids"])
        with self.assertRaises(ValueError):
            intake([record(1), record(1)])
