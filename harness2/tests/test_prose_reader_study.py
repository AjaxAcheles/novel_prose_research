"""Offline freeze checks using invented inputs, no real ballots."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from scripts.research_cases import digest

from scripts import prose_reader_study as study


def fixtures():
    groups, subset = {}, []
    for i in range(16):
        task = f"dev/edit-{i:064x}"

        def row(n, arm, method, gate, edit, text, veto=""):
            return dict(
                n=n,
                arm=arm,
                method=method,
                gate=gate,
                edit=edit,
                text=text,
                output=digest(text),
                receipt=f"{i}-{n}-{arm}",
                veto=veto,
            )

        d = row(1, "base", "slots", "skipped", 0, f"{i} " + "bird " * (i // 2 + 1))
        r = row(5, "base", "two_pass", "fidelity", 0.32, f"rejected {i}")
        group = [
            row(1, "probe", "two_pass", "fidelity", 0.44, "wrong phase"),
            row(1, "base", "hybrid", "passed", 0.3, "wrong phase"),
            row(2, "base", "hybrid", "passed", 0.1, "vetoed", "marker_count"),
            row(3, "probe", "image", "skipped", 0.01, "later small"),
            row(2, "probe", "image", "skipped", 0.005, "small"),
            row(5, "challenger", "two_pass", "fidelity", 0.31, "later arm"),
            r,
            d,
        ]
        if i >= 3:
            group.extend(
                [
                    row(6, "base", "slots", "passed", 0.15, "later"),
                    row(3, "probe", "hybrid", "passed", 0.2, "also later"),
                    row(3, "base", "hybrid", "passed", 0.05, "focused"),
                ]
            )
        groups[task] = group
        subset.append(
            dict(
                source=task,
                draft_digest=d["output"],
                rejected_digest=r["output"],
                checkpoint=5,
                arm="base",
                receipt=r["receipt"],
            )
        )
    return groups, subset


class ReaderPanelTests(TestCase):
    def setUp(self):
        self.groups, self.subset = fixtures()

    def test_fixed_order_and_scope(self):
        cases = study.panel(self.groups, self.subset, "fixed")
        self.assertEqual(len(cases), 16)
        for c in cases:
            v = c["versions"]
            self.assertEqual(v["M"]["output"], digest("small"))
            self.assertTrue(v["R"]["receipt"].endswith("5-base"))
            if c["focused_fallback"]:
                self.assertEqual(v["F"], v["D"])
            else:
                self.assertEqual(v["F"]["output"], digest("focused"))
        self.assertEqual(sum(c["focused_fallback"] for c in cases), 3)

    def test_repeatable_four_from_each_half(self):
        c = study.panel(self.groups, self.subset, "one")
        self.assertEqual(c, study.panel(self.groups, self.subset[::-1], "one"))
        self.assertNotEqual(c, study.panel(self.groups, self.subset, "two"))
        for half in ["short", "long"]:
            block = [item for item in c if item["length_half"] == half]
            self.assertEqual(len(block), 8)
            self.assertEqual(sum(x["human_control"] for x in block), 4)

    def test_no_outcome_or_control_metadata_for_curator(self):
        v = study.curator_view(study.panel(self.groups, self.subset, "a"), self.groups, "a")
        self.assertEqual(len({x["id"] for x in v}), 16)
        self.assertTrue(all(set(x) == {"id", "draft"} for x in v))
        for x in v:
            self.assertIn("bird", x["draft"])
            self.assertNotIn("rejected", x["draft"])

    def test_missing_and_substituted_cases_abort(self):
        for change in (
            dict(draft_digest="changed"),
            dict(checkpoint=1),
            dict(arm="other"),
            dict(rejected_digest="changed"),
            dict(receipt="changed"),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                study.panel(self.groups, [self.subset[0] | change] + self.subset[1:], "x")
        with self.assertRaises(ValueError):
            study.panel(self.groups, self.subset[:-1], "x")

    def test_zero_and_three_percent_not_small(self):
        group = self.groups[self.subset[0]["source"]]
        for x in group:
            if x["method"] == "image":
                x["edit"] = 0.03
        with self.assertRaisesRegex(ValueError, "subthreshold"):
            study.panel(self.groups, self.subset, "x")

    def test_rerun_never_reallocates_or_repairs_tampering(self):
        with (
            TemporaryDirectory() as td,
            patch.dict(os.environ, {"HARNESS2_NO_DOTENV": "1"}),
            patch.object(study, "pinned"),
            patch.object(study, "archive_rows", return_value=fixtures()),
        ):
            root = Path(td)
            record = study.freeze(root, create=True)
            with patch.object(study.secrets, "token_hex", side_effect=AssertionError):
                self.assertEqual(study.freeze(root, create=True), record)
                self.assertEqual(study.freeze(root), record)
            target = root / study.NAME / "admin/allocation.json"
            data = json.loads(target.read_text())
            self.assertNotIn("bird", target.read_text())
            data["content"]["cases"][0]["human_control"] = None
            data["receipt"] = digest(data["content"])
            target.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "assignments"):
                study.freeze(root, create=True)

    def test_no_linked_output_or_archive(self):
        with (
            TemporaryDirectory() as td,
            patch.dict(os.environ, {"HARNESS2_NO_DOTENV": "1"}),
            patch.object(study, "pinned"),
            patch.object(study, "archive_rows", return_value=fixtures()),
        ):
            root = Path(td)
            (root / study.NAME).symlink_to(root, target_is_directory=True)
            with self.assertRaises(ValueError):
                study.freeze(root, create=True)

    def test_changed_archive_rejected(self):
        with TemporaryDirectory() as td:
            p = Path(td) / "ALL_ROWS.csv"
            p.write_text("altered")
            with self.assertRaisesRegex(ValueError, "changed"):
                study.archive_rows(Path(td))
