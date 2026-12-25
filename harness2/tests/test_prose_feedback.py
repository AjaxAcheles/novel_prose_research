"""Check offline campaign memory at both the import and the proposer boundaries."""
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import patch

from harness2.benchmarks.novel_prose import NovelProseAdapter, workspace
from scripts import evolution, prose_experience as memory, research_cases, research_diagnostics
from scripts.prose_common import write_json

ROOT = workspace()


class CampaignTests(TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.store = self.folder / "memory"
        self.adapter = SimpleNamespace(rewrite_research=True, exploration={"dev/sample", "dev/hidden"},
            catalog=lambda: ["dev/sample", "dev/held", "dev/hidden"],
            _scenes={"dev/sample": {"unavailable": False}, "dev/held": {"unavailable": False},
                     "dev/hidden": {"unavailable": True}})

    def test_pending_queue_survives_quota_and_preserves_previous_evidence(self):
        def save(index, gate):
            trial = self.folder / f"round-{index:06d}"
            for task in self.adapter.catalog():
                write_json(trial / "branch/evaluations" / (task+".json"),
                           dict(task=task, judge=dict(gate=gate, reason="minimum_edit"),
                                result=dict(runtime_error="PRIVATE ERROR", llm_calls=0)))
            write_json(trial / "summary.json", {"dev": {}})
            return memory.prepare_reflection(self.adapter, trial, self.store)
        first = save(1, "failed")
        self.assertEqual(first, save(1, "failed"))
        self.assertEqual(first["counts"], {"failed": 1})
        frozen = {}
        memory.freeze_experience(frozen, self.store, ["hybrid"])
        before = json.dumps(frozen)
        second = save(2, "skipped")
        third = save(2, "noop")
        self.assertNotEqual(second["id"], third["id"])

        def quota(*args):
            raise RuntimeError("quota")
        ids = memory.pending_reflections(self.adapter, self.store, reflector=quota)
        self.assertEqual(ids, [r["id"] for r in (first, second, third)])
        gates = []
        def recover(prompt, export):
            text = (export / "evidence.json").read_text()
            for private in ("PRIVATE", "dev/", "pointer", "held", "hidden"):
                self.assertNotIn(private, text)
            obj, = json.loads(text)
            gates.append(obj["observation"]["gate"])
            return "[]"
        for _ in range(2):
            self.assertEqual(memory.pending_reflections(self.adapter, self.store, reflector=recover), [])
        self.assertEqual(gates, ["failed", "skipped", "noop"])
        memory.freeze_experience(frozen, self.store, ["hybrid"])
        self.assertEqual(before, json.dumps(frozen))

    def test_reject_unrecognized_flags(self):
        with self.assertRaises(ValueError):
            research_diagnostics.flags(dict(protocol="private", factual_flags=[], lexical_flags=[], names_changed=False))

    @skipUnless((ROOT/"runs/rewrite-research/_history/history.sha256").is_file(), "private B-series fixture")
    def test_verified_history_at_proposal_boundary(self):
        adapter = NovelProseAdapter(rewrite_research=True)
        adapter.preflight_dev()
        inventory = research_cases.inventory(adapter._scenes, research_cases.prior_exposure(ROOT, adapter._scenes))
        panels = research_cases.reserve_panels(inventory)
        adapter.exploration = frozenset(panels["exploration"])
        def forbidden(*args, **kwargs):
            self.fail("unexpected dispatch or mixed split")
        with patch("socket.socket.connect", forbidden), patch("subprocess.Popen", forbidden), \
                patch("scripts.build_benchmark.sources", forbidden), patch.object(adapter, "tasks", forbidden):
            record = memory.backfill(adapter, self.store)
            files = {p: p.read_bytes() for p in self.store.iterdir()}
            self.assertEqual(record, memory.backfill(adapter, self.store))
            self.assertEqual(files, {p: p.read_bytes() for p in self.store.iterdir()})
            data = record["diagnostic"]
            self.assertEqual(data["counts"], dict(writer_responses=20, replays=10, judgments=3,
                fidelity_rejected=3, exact=12, copied_neighbors=6, spans=18, missing_close=9))
            self.assertTrue(all(j["parent"] in {r["id"] for r in data["responses"]} for j in data["judgments"]))
            self.assertTrue(any(len(r["flags"]) > 4 for r in data["spans"]))
            self.assertEqual(memory.retrieve(self.store), [])
            result = research_cases.feedback_round(adapter, self.folder, panels, 1, {})
            snapshot = json.loads((self.folder / "round-000001/snapshot.json").read_text())
            self.assertEqual(len(result["feedback"]), 1)
            for forbidden_text in ("dev/", "test/", "human_control", "human_gold", "pointer", "issues", "answer"):
                self.assertNotIn(forbidden_text, json.dumps(snapshot))
            seed = self.folder / "seed"
            seed.mkdir()
            (seed / "NORTH_STAR.md").write_text("Offline fixture")
            with patch("scripts.stylometrics.reference_statistics", return_value={}), \
                    patch.object(evolution, "codex_isolated", side_effect=InterruptedError) as call:
                with self.assertRaises(InterruptedError):
                    evolution.propose(self.folder, "fixture", "hybrid", seed, [],
                                      evolution.proposal_history(snapshot, "hybrid"), "", {}, [], "fixture", 1)
            self.assertEqual(call.call_args.args[1].count(record["id"][:20]), 1)
            adapter.exploration = set()
            with self.assertRaises(ValueError):
                memory.backfill(adapter, self.store)
            adapter.exploration = frozenset(panels["exploration"])
            original = Path.read_bytes
            def tamper(path):
                raw = original(path)
                return raw+b" " if path.parent.name == "writer-audit" else raw
            with patch.object(Path, "read_bytes", tamper), self.assertRaises(ValueError):
                memory.backfill(adapter, self.store)
            self.assertEqual(len(memory._read_records(self.store)), 1)
