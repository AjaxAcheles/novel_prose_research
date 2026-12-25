"""Phase 0 invariants at the actual sweep entry point."""
import hashlib
import io
import json
import tempfile
import unittest
from contextlib import ExitStack, redirect_stdout, redirect_stderr
from pathlib import Path
from unittest.mock import patch

from harness2.benchmarks import novel_prose
from harness2.cli.run_sweep import main
from scripts import evolution, research_cases as cases


class RehearsalTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        stack.enter_context(patch.object(novel_prose, "workspace", return_value=self.root))
        self.argv = ("--bench novel_prose --substrate cx --rewrite-research --split dev "
                     "--workers 1 --campaign-id pilot").split()
        self.folder = self.root / "runs/novel_prose/rewrite-research/pilot"
        for name in ("used", "unknown", "protected", "reserved"):
            task = "dev/" + name
            control = name == "protected"
            src = dict(schema_version=1, scene_id=name, split="dev", metadata={"book_id": name},
                       source=dict(char_start=100, char_end=120), human_gold="private-" + name,
                       context_before="before", context_after="FUTURE", outline="SECRET")
            raw = json.dumps(src).encode()
            self.put("benchmark_data/" + task + ".json", raw)
            d = dict(task=task, source_sha256=hashlib.sha256(raw).hexdigest(),
                     quality_tier="strong" if control else "poor", human_control=control,
                     ai_draft=src["human_gold"] if control else name + " draft.",
                     anti_memorization=dict(flagged=False))
            self.put("runs/benchmarks/challenge-v2/drafts/" + task + ".json", json.dumps(d).encode())
        cases.pin_dev(self.root)
        self.put("runs/novel_prose/cx-old/round-1/a/evaluations/dev/used.json", b"{}")
        self.cost = self.put("cost.json", json.dumps(dict(campaign_id="pilot", **cases.ZERO)).encode())
        self.execute = self.argv + ["--cost-manifest", str(self.cost)]

    def put(self, name, content):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        return path

    def invoke(self, args, code=0):
        with redirect_stdout(io.StringIO()) as result, redirect_stderr(io.StringIO()) as error:
            self.assertEqual(main(args), code, error.getvalue())
        return json.loads(result.getvalue()) if not code else None

    def test_sealed_sweep_and_resume(self):
        def forbidden(*args, **kwargs):
            self.fail("Forbidden access")
        def trap(method):
            def guarded(path, *args, **kwargs):
                if "test" in path.parts or path.name in ("split_manifest.json", "manifest.json"):
                    forbidden()
                return method(path, *args, **kwargs)
            return guarded

        with ExitStack() as stack:
            for name in ("open", "iterdir", "glob", "stat", "lstat"):
                stack.enter_context(patch.object(Path, name, trap(getattr(Path, name))))
            for target in ("socket.socket.connect", "socket.getaddrinfo", "subprocess.Popen",
                           "scripts.writer_providers.model_names", "scripts.writer_providers.activation",
                           "scripts.run_prose._scene_identity", "scripts.evolution.run_round",
                           "scripts.prose_checkpoint.export_composition", "scripts.prose_experience.retrieve",
                           "scripts.build_benchmark.sources"):
                stack.enter_context(patch(target, forbidden))
            original = cases.inventory
            stack.enter_context(patch.object(cases, "inventory", lambda s, h: original(
                s, h, verified_unused={"dev/reserved"})))
            samples = stack.enter_context(patch.object(evolution, "_samples", wraps=evolution._samples))
            dry = self.invoke(self.argv + ["--dry-run"])
            self.assertFalse(self.folder.exists())
            self.assertEqual(dry["exposure"], dict(used=1, unavailable=1, reserved=1, unknown=1))
            self.assertEqual(dry["heldout"], [])
            self.assertFalse(dry["adoption_allowed"])
            self.assertEqual(dry["physical"], cases.ZERO)
            self.assertTrue(dry["composition"].startswith("disabled"))
            self.assertEqual(self.invoke(self.execute), dry)
            path = self.folder / "round-000001/report.json"
            prior = path.stat().st_mtime_ns
            self.assertEqual(self.invoke(self.execute + ["--resume"]), dry)
            self.assertEqual(prior, path.stat().st_mtime_ns)
            for call in samples.call_args_list:
                self.assertEqual(call.args[0].samples, {"sample-0": "used draft."})
            self.assertEqual(samples.call_count, 3)
            for marker in ("FUTURE", "private-", "SECRET", "dev/", "draft."):
                self.assertNotIn(marker, path.read_text())

    def test_invalid_options_and_state(self):
        for suffix in ("--split test", "--split all", "--continuous", "--workers 2", "--rounds 0",
                       "--campaign-id ../bad", "--resume", "--mini-dev-only", "--max-tasks 2"):
            self.invoke(self.execute + suffix.split(), 1)
        self.invoke(self.argv, 1)
        self.invoke(self.execute)
        self.invoke(self.execute, 1)
        self.invoke(self.execute + ["--resume", "--rounds", "2"], 1)
        state = self.folder / "state.json"
        state.write_text(json.dumps(dict(json.loads(state.read_text()), champion="legacy")))
        self.invoke(self.execute + ["--resume"], 1)

    def test_no_confirmation_or_dispatch_on_missing_history(self):
        self.assertEqual(self.invoke(self.argv + ["--dry-run"])["confirmation_books"], 0)
        for value in (1, False, -1):
            self.cost.write_text(json.dumps({**cases.ZERO, "writer": value, "campaign_id": "pilot"}))
            self.invoke(self.execute, 1)
        self.assertFalse(self.folder.exists())

    def test_project_and_integrity(self):
        adapter = novel_prose.NovelProseAdapter(rewrite_research=True)
        adapter.preflight_dev()
        for name in ("test/x", "dev/protected", "dev/../x"):
            with self.assertRaises(ValueError):
                adapter.revision_inputs(name)
        scene = adapter._scenes["dev/used"]
        for context in (True, False):
            for outline in (None, "supplied"):
                data = cases.project_inputs(scene, context=context, supplied_outline=outline)
                self.assertEqual("outline" in data, bool(outline))
                self.assertEqual("context_before" in data, context)
                self.assertNotIn("SECRET", str(data))
                self.assertNotIn("FUTURE", str(data))
        with self.assertRaises(ValueError):
            cases.project_inputs(dict(scene, ai_draft=" "))
        self.put("benchmark_data/dev/used.json", b"{}")
        self.invoke(self.argv + ["--dry-run"], 1)

    def test_legacy_layout(self):
        self.put("runs/novel_prose/cx-old/round-1/evaluations/b/dev/unknown.json", b"{}")
        self.put("runs/novel_prose/rollouts/cx-old/round-1/b/dev/unknown/result.json", b"{}")
        hits = cases.prior_exposure(self.root, cases.load_dev(self.root))
        self.assertEqual(hits["dev/unknown"], {"probe": 1, "rollout_cache": 1})

    def test_context_overlap_blocks_reservation(self):
        scenes = cases.load_dev(self.root)
        a, b = scenes["dev/used"], scenes["dev/reserved"]
        b.update(book=a["book"], start=123, end=155)
        for _ in range(2):
            rows = cases.inventory(scenes, {"dev/used": {"probe": 1}}, verified_unused={"dev/reserved"})
            self.assertFalse(cases.reserve_panels(rows)["confirmation"])
            a["body"] = b["context_before"] = "a b c d e f g h i"
            b["book"] = "another"
