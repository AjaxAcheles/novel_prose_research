"""Offline synthetic contract checks for the Phase 0 portfolio."""
import hashlib
from pathlib import Path
import tempfile
from unittest import TestCase
from unittest.mock import patch

from scripts.datasets import adapters, fetch, ingest, isolation, overlap


class PortfolioTests(TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.assets = ingest.locked()
        self.raw = dict.fromkeys(adapters.LAMP, "fixture")
        self.raw.update(sample_type="lamp-test", paragraph1="one two three four five six seven eight",
                        paragraph2="the draft", reference_preference="1")
        self.rows = list(adapters.normalize(self.assets[0], [self.raw]))
        isolation.group(self.rows)

    def test_deny_by_default(self):
        row = self.rows[0]
        for source in ["lamp", "wpb", "storysumm", "unregistered"]:
            index = {"x": dict(row, source=source)}
            for purpose in ("fit", "feature_fit", "reference", "few_shot", "judge", "writer"):
                with self.assertRaises(PermissionError):
                    isolation.authorize("x", index, purpose, "local")
            with self.assertRaises(PermissionError):
                isolation.authorize("x", index, "audit", "remote")
        index = {"x": row}
        self.assertNotIn("sides", isolation.authorize("x", index, "audit", "local"))
        index["child"] = dict(row, parents=["x"])
        row["partition"] = "quarantine"
        with self.assertRaises(PermissionError):
            isolation.authorize("child", index, "audit", "local")

    def test_limits(self):
        for size in (None, -1, fetch.FILE_LIMIT + 1):
            with self.assertRaises(ValueError):
                fetch.check_sizes([dict(bytes=size, source="x")])
        fetch.check_sizes([dict(bytes=fetch.FILE_LIMIT, source="x")] * 2)
        with self.assertRaises(ValueError):
            fetch.check_sizes([dict(bytes=fetch.FILE_LIMIT, source="x")] * 4)
        with self.assertRaises(ValueError):
            fetch.budget(self.root, fetch.TOTAL_LIMIT + 1)
        with patch.object(fetch, "RESERVE", 10**20), self.assertRaises(ValueError):
            fetch.budget(self.root, 10)

    def test_path_and_redirects(self):
        for url in ["https://huggingface.co.evil.invalid/", "http://huggingface.co", "file:///etc/hosts"]:
            with self.assertRaises(ValueError):
                fetch.check_url(url)
        with self.assertRaises(ValueError):
            fetch.acquire(self.root, dict(self.assets[0], path="../escape"))
        (self.root / "raw").symlink_to(self.root)
        with self.assertRaises(ValueError), ingest.private_store(self.root):
            pass

    def test_hash_size_and_format(self):
        path = self.root / "asset"
        for value in (b"[]", b"{}", b"<html>", b"PK", b"[]long"):
            path.write_bytes(value)
            digest = hashlib.sha256(b"[]").hexdigest()
            if value == b"[]":
                self.assertEqual(fetch.validate(path, 2, digest), digest)
            else:
                with self.assertRaises(ValueError):
                    fetch.validate(path, 2, digest)

    def test_schema(self):
        for row in [dict(self.raw, paragraph1=1), dict(self.raw, extra="x"),
                    dict(self.raw, reference_preference="unknown")]:
            with self.assertRaises(ValueError):
                list(adapters.normalize(self.assets[0], [row]))
        answer = dict(response="text", score=1, model="x", completion_tokens=1, prompt_tokens=1, word_len=1)
        wpb = dict(chosen=answer, rejected=dict(answer, score=0), prompt="hi", prompt_id="a", tag="x")
        self.assertEqual(len(list(adapters.normalize(self.assets[1], [wpb]))), 1)
        answer["score"] = False
        with self.assertRaises(ValueError):
            list(adapters.normalize(self.assets[1], [wpb]))

    def test_transitive_grouping(self):
        rows = [dict(self.rows[0], id=str(i), sides=[str(i), str(i + 5)],
                     prompt=str(i // 2), writer=str((i + 1) // 2)) for i in range(3)]
        self.assertEqual(isolation.group(rows)["groups"], 1)
        rows[2]["partition"] = "train"
        with self.assertRaises(ValueError):
            isolation.group(rows)

    def test_overlap_quarantines_whole_group(self):
        rows = self.rows + [dict(self.rows[0], id="other", sides=["new", "newer"])]
        report = overlap.audit(rows, [("book", self.raw["paragraph1"].upper())])
        self.assertEqual(report["quarantined_groups"], 1)
        self.assertTrue(all(row["partition"] == "quarantine" for row in rows))

    def test_offline_rebuild_and_corruption(self):
        with patch.object(ingest, "prepare", return_value=(self.rows, {})):
            first = ingest.build(self.root)
            self.assertEqual(first, ingest.build(self.root, verify=True))
            release = self.root / first["release"]
            (release / "COMPLETE.json").unlink()
            with self.assertRaises(ValueError):
                ingest.build(self.root, verify=True)

    def test_interruption(self):
        with patch.object(ingest, "prepare", return_value=(self.rows, {})), \
                patch.object(ingest, "sync", side_effect=OSError("interrupted")):
            with self.assertRaises(OSError):
                ingest.build(self.root)
        self.assertEqual(list(self.root.glob("*/COMPLETE.json")), [])

    def test_offline_verify_never_downloads(self):
        with patch.object(fetch, "acquire", side_effect=AssertionError), self.assertRaises(FileNotFoundError):
            ingest.build(self.root, verify=True)

    def test_verified_view_and_tampering(self):
        with self.assertRaises(PermissionError):
            isolation.audit_view(self.root, "few_shot", "local")
        with patch.object(ingest, "prepare", return_value=(self.rows, {})):
            report = ingest.build(self.root)
            view = isolation.audit_view(self.root, "audit", "local")
            self.assertEqual(set(view[0]), {"source", "id", "partition", "group"})
            (self.root / report["release"] / "eval.jsonl").write_text("[]")
            with self.assertRaises(ValueError):
                isolation.audit_view(self.root, "audit", "local")

    def test_private_root(self):
        self.root.chmod(0o755)
        with self.assertRaises(ValueError), ingest.private_store(self.root):
            pass

    def test_bounded_staging(self):
        import io
        item = next(iter(ingest.inventory()))
        response = io.BytesIO(b"[]")
        response.status = 200
        response.headers = {"Content-Length": "2"}
        with patch("urllib.request.build_opener") as opener:
            opener.return_value.open.return_value = response
            with self.assertRaisesRegex(ValueError, "size mismatch"):
                fetch.acquire(self.root, item)
        self.assertFalse(list(self.root.rglob("*.json")))

    def test_blocked_mirror_and_verified_assets(self):
        from scripts.datasets.seal import validate_files
        blocked = {"files": {}, "issue": "401"}
        validate_files(self.root, {"mirror": blocked})
        with self.assertRaises(ValueError):
            validate_files(self.root, {"missing": {"files": {}}})
        path = self.root / "file"
        path.write_bytes(b"data")
        item = dict(path="file", bytes=4, sha256=hashlib.sha256(b"data").hexdigest())
        index = {"source": {"files": {"file": item}}}
        validate_files(self.root, index)
        path.write_bytes(b"edit")
        with self.assertRaises(ValueError):
            validate_files(self.root, index)
        item["path"] = "../file"
        with self.assertRaises(ValueError):
            validate_files(self.root, index)

    def test_professional_split_and_id_reuse(self):
        rows = [dict(id="repeated", source="fixture", editor="edit", instruction=str(i),
                     preedit=f"draft {i}", postedit=f"edit {i}", type="fiction",
                     fine_grained_edits=[], **{"data-split": split})
                for i, split in enumerate(["train"]*1000 + ["validation"]*67 + ["test"]*215)]
        result = list(adapters.professional_test(self.assets[0], rows))
        self.assertEqual(len({r["id"] for r in result}), 215)
        self.assertTrue(all(r["partition"] == "eval" for r in result))
        rows[-1]["postedit"] = rows[0]["preedit"]
        with self.assertRaises(ValueError):
            list(adapters.professional_test(self.assets[0], rows))

    def test_sketch_is_secondary(self):
        text = self.raw["paragraph1"]
        report = overlap.audit(self.rows, [("book", text)])
        self.assertEqual(report["bottom_128_candidates"], 1)
        self.assertEqual(report["quarantined_groups"], 1)
