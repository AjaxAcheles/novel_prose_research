"""Regression tests for grounded editing and retaining narrow craft improvements."""
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from harness2.benchmarks.novel_prose import workspace

workspace()
from sandbox.edit_policy import select_edits, source_id, tagged_blocks
from scripts import evolution, specialists, local_rewriter
from scripts.candidate_isolation import execute_candidate, probe_isolation, _verify_splices
from scripts.prose_reward import RUBRIC_VERSION


class GroundedEditingTests(unittest.TestCase):
    def test_only_empty_tool_roots_allowed(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for name in evolution.EMPTY_TOOL_DIRS:
                (root / name).mkdir()
            self.assertEqual(evolution.tree_files(root), {})
            (root / ".agents" / "payload").touch()
            with self.assertRaisesRegex(ValueError, "hidden path: .agents"):
                evolution.tree_files(root)
            (root / ".agents" / "payload").unlink()
            (root / ".other").mkdir()
            with self.assertRaisesRegex(ValueError, "hidden"):
                evolution.tree_files(root)
            (root / ".other").rmdir()
            (root / ".aws").rmdir()
            (root / ".aws").symlink_to(root / ".git")
            with self.assertRaisesRegex(ValueError, "symbolic"):
                evolution.tree_files(root)

    def test_alignment_rejects_cross_scene_copy_and_keeps_good_sibling(self):
        source = "I spoke slowly and deliberately, maintained an enigmatic expression, and cultivated a sense of profound mystery."
        later = "The organizers were ingenious; facing imaginary dangers side-by-side turns strangers into genuine friends with startling speed."
        weak = "The rain was loud on the roof."
        draft = source + " " + weak + " " + later
        edits = []
        for before, after in [(source, later), (weak, "Rain drummed on the roof.")]:
            start = draft.index(before)
            end = start + len(before)
            edits.append(dict(start=start, end=end, text=after, gain=.8, weakness=.8, risk=.05,
                              source_id=source_id(draft, start, end)))
        result = select_edits(draft, edits, policy="legacy")
        self.assertEqual(result["rewritten_text"], draft.replace(weak, edits[1]["text"]))
        self.assertEqual(result["edit_stats"]["rejected"], {"duplicate": 1})
        message = {"text": result["rewritten_text"], "applied": result["applied"]}
        self.assertEqual(len(_verify_splices(draft, message, 1)), 1)
        message["applied"][0]["source_id"] = edits[0]["source_id"]
        with self.assertRaisesRegex(ValueError, "binding"):
            _verify_splices(draft, message, 1)
        self.assertEqual(select_edits(draft, message["applied"])["rewritten_text"], draft)

    def test_no_positional_rescue_or_repeated_model_ids(self):
        targets = {"P1": "first", "P2": "second"}
        self.assertEqual(list(tagged_blocks("bare\n\nparagraph", targets)), [])
        reply = "[P2]Good. Still good.[/P2] [P1]Wrong[/P1] [P1]Also wrong[/P1] [P4]Unknown[/P4]"
        self.assertEqual(list(tagged_blocks(reply, targets)), [("second", "Good. Still good.")])
        self.assertEqual(list(tagged_blocks("[P1]bad[/P2]", targets)), [])

    def test_keyed_ollama_output_ignores_duplicate_or_incomplete_ids(self):
        decode = local_rewriter._structured_blocks
        allowed = {"P1", "P2"}
        reply = '{"P1":"first", "P2":"second", "P1":"wrong","P4":"unknown"}'
        self.assertEqual(decode(reply, allowed, truncated=False), [("P2", "second")])
        self.assertEqual(decode('{"P2":"safe","P1":"cut', allowed, truncated=True), [("P2", "safe")])
        self.assertEqual(decode('{"P2":"safe","P2":"cut', allowed, truncated=True), [])
        self.assertEqual(decode('{"P1":"[P2]wrong[/P2]"}', allowed, truncated=False), [])
        with tempfile.TemporaryDirectory() as td, patch.object(local_rewriter, "_request") as api:
            api.return_value = {"message": {"content": reply}, "done_reason": "stop"}
            result = local_rewriter.complete("ollama/test", "[P1]x[/P1][P2]y[/P2]", audit=Path(td)/"data.json",
                                            tagged=True, structured=True)
            self.assertEqual(result, "[P2]second[/P2]")
            self.assertEqual(api.call_args.args[1]["format"]["required"], ["P1", "P2"])
            api.assert_called_once()

    def test_truncated_reply_keeps_only_valid_requested_blocks(self):
        request = {"message": {"content": "[P3]unknown[/P3][P1]clear[/P1][P2]cut"}, "done_reason": "length"}
        with tempfile.TemporaryDirectory() as td, patch.object(local_rewriter, "_request", return_value=request):
            audit = Path(td) / "writer.json"
            answer = local_rewriter.complete("ollama/test", "[P1]a[/P1][P2]b[/P2]", audit=audit, tagged=True)
            self.assertEqual(answer, "[P1]clear[/P1]")
            counts = json.loads(audit.read_text())
            self.assertEqual((counts["requested_blocks"], counts["valid_blocks"], counts["truncated"]), (2, 1, True))
            self.assertNotIn("clear", audit.read_text())
            with self.assertRaisesRegex(ValueError, "truncated"):
                local_rewriter.complete("ollama/test", "input", audit=audit)

    def test_only_paired_reference_controls(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "ref.txt"
            passage = "Rain drummed on the little tin roof until the children woke."
            path.write_text(passage)
            check = dict(book="unknown", clean=passage, degraded=passage,
                         clean_result="0 routed", degraded_result="1 routed")
            report = {"observations": {"reference_check": check}}
            with self.assertRaisesRegex(ValueError, "reference_pool"):
                evolution._reference_check(report, {"ref": path})
            check["book"] = "ref"
            with self.assertRaisesRegex(ValueError, "distinct"):
                evolution._reference_check(report, {"ref": path})
            check["degraded"] = "It was raining a lot and the children woke."
            evolution._reference_check(report, {"ref": path})
            self.assertNotIn(passage, str(report))
            self.assertIn("degraded_sha256", check)

    def test_roles_certainty_logic_and_faithful_reconstruction(self):
        for draft, replacement in [
            ("She was aware of the kitchen clock ticking.", "I could hear the kitchen clock ticking."),
            ("Mira suspects Jack.", "Jack suspects Mira."),
            ("Forced onward, the narrator walks and suspects a lie.", "Forced onward, the narrator walks. And Forced suspects a lie."),
            ("“Run!” Mira said.", "“Run!” Jon said."),
            ("Roughly twelve people now fill the bar.", "Twelve people now fill the bar."),
            ("He might arrive before noon.", "He will arrive before noon."),
            ("She left because he arrived.", "She left after he arrived."),
        ]:
            edit = dict(start=0, end=len(draft), text=replacement, gain=.9, weakness=1, risk=0)
            self.assertEqual(select_edits(draft, [edit], policy="legacy")["rewritten_text"], draft)
        a = "The letter sat on the table and Marcus sat opposite it."
        b = "The letter sat on the table. Marcus sat opposite it."
        c = "The letter sat on the table. Opposite it sat Marcus."
        for draft, replacement in [(a, b), (c, a)]:
            edit = dict(start=0, end=len(draft), text=replacement, gain=.9, weakness=1, risk=0)
            self.assertEqual(select_edits(draft, [edit], policy="legacy")["rewritten_text"], replacement)


class SpecialistTests(unittest.TestCase):
    def test_single_win_five_abstentions_and_restart(self):
        adapter = Mock(judge_model="codex_cli/default", executor_model="fixture", proposer_model="fixture")
        draft = "Rain hit the roof. We waited."
        rewrite = "Rain drummed overhead. We waited."
        adapter.scene.return_value = {"ai_draft": draft, "metadata": {}, "quality_tier": "poor"}
        tasks = [f"dev/{i}" for i in range(6)]
        base = dict(llm_calls=0, local_cpu_seconds=.02, rewritten_text=draft)
        results = [dict(base, rewritten_text=rewrite, spans=[dict(start=0, end=18, replacement_length=22)])] + [base]*5
        vote = {"candidate_side": "B", "dimensions": {"immersion": -1, "voice": 0},
                "evidence": [{"dimension": "immersion", "A": "hit", "B": "drummed"}]}
        verdict = {"gate": "passed", "quality_delta": .48, "composite": .48, "comparisons": {
            "draft": {"delta": .48, "score": .5, "material_win": True,
                      "tradeoff_acceptable": True, "wins": ["immersion"], "votes": [vote]}}}
        spec = {"family": "algorithmic", "specialist": True, "target_defect": "distance", "planned_llm_calls": 0}
        with tempfile.TemporaryDirectory() as td, patch.object(evolution, "_run_result", side_effect=results), \
                patch.object(evolution, "evaluate", return_value=verdict) as judge:
            root = Path(td)
            candidate = root / "candidate"
            candidate.mkdir()
            (candidate / "pipeline.py").write_text("# fixture")
            rows = evolution.evaluate_tasks(adapter, root, "trial", candidate, spec, tasks, {"calibration": ""},
                                            None, gold=False, timeout=2, screen_noop=True)
            judge.assert_called_once()
            trial = dict(key="trial", candidate=candidate, spec=spec, rows=rows, metrics=evolution.metrics(rows))
            self.assertEqual(trial["metrics"]["outcomes"], {"win": 1, "abstention": 5})
            self.assertIsNone(evolution.choose([trial], threshold=.8))
            state = {}
            for _ in range(2):
                specialists.retain(state, trial, "pilot", evolution.tree_files)
                state = json.loads(json.dumps(state))
            self.assertEqual(list(state["specialists"]), ["pilot/trial"])
            self.assertEqual(state["specialists"]["pilot/trial"]["status"], "provisional")
            vote["evidence"][0]["B"] = "waited"
            empty = {}
            specialists.retain(empty, trial, "pilot", evolution.tree_files)
            self.assertEqual(empty, {})

    def test_unchanged_specialist_spends_no_judge_calls(self):
        adapter = Mock(judge_model="codex_cli/default", executor_model="fixture", proposer_model="fixture")
        draft = "Rain hit the roof. We waited."
        adapter.scene.return_value = {"ai_draft": draft, "metadata": {}, "quality_tier": "poor"}
        spec = dict(specialist=True, target_defect="distance")
        result = dict(llm_calls=0, local_cpu_seconds=.02, rewritten_text=draft)
        with tempfile.TemporaryDirectory() as td, patch.object(evolution, "_run_result", return_value=result), \
                patch.object(evolution, "evaluate") as judge:
            rows = evolution.evaluate_tasks(adapter, Path(td), "trial", None, spec,
                                            [f"dev/{i}" for i in range(6)], {"calibration": ""},
                                            None, gold=False, timeout=2, screen_noop=True)
            judge.assert_not_called()
            self.assertEqual({r["judge"]["gate"] for r in rows}, {"skipped"})
            rows[-1]["quality_tier"] = "strong"
            metrics = evolution.metrics(rows)
            self.assertTrue(metrics["noop"])
            self.assertFalse(metrics["quality_eligible"])
            self.assertEqual(metrics["strong_control_losses"], 0)

    def test_incompatible_or_unavailable_components_do_not_block_research(self):
        library = {key: dict(id=key, target=key, digest=key, budget=1, bytes=100, rubric=RUBRIC_VERSION,
                             failures=[], wins=[{}], metrics=dict(fidelity_failures=0, severe_voice_losses=0))
                   for key in ("x", "y")}
        state = {"specialists": library}
        self.assertIsNotNone(specialists.schedule(state, evolution.MAX_TREE_BYTES))
        library["x"]["budget"] = 2
        self.assertIsNone(specialists.schedule(state, evolution.MAX_TREE_BYTES))
        library["x"]["budget"] = 0
        plan = specialists.schedule(state, evolution.MAX_TREE_BYTES)
        specialists.record_experiment(state, plan, {"proposal_error": "missing"}, "first", ["dev/x"])
        self.assertIsNone(specialists.schedule(state, evolution.MAX_TREE_BYTES))
        self.assertEqual(state["combinations"]["first"]["combination_error"], "missing")

    def test_composition_and_matched_ablation_in_worker(self):
        try:
            probe_isolation()
        except RuntimeError as exc:
            self.skipTest(str(exc))
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            library = {}
            for key, word, replacement in [("a", "fell", "drummed"), ("b", "stopped", "froze")]:
                candidate = root / key
                candidate.mkdir()
                shutil.copy2(evolution.SANDBOX / "edit_policy.py", candidate / "edit_policy.py")
                (candidate / "pipeline.py").write_text(
                    "from .edit_policy import select_edits, source_id\n"
                    "def rewrite_scene(ai_draft, **kwargs):\n"
                    f"    start = ai_draft.index({word!r})\n"
                    f"    end = start + {len(word)}\n"
                    f"    edit = dict(start=start, end=end, text={replacement!r}, weakness=.9, gain=.7, risk=.1,\n"
                    "                source_id=source_id(ai_draft, start, end))\n"
                    "    return select_edits(ai_draft, [edit])\n")
                library[key] = dict(id=key, target=word, budget=0, bytes=15000, candidate=str(candidate),
                                    digest=specialists._fingerprint(evolution.tree_files(candidate)),
                                    failures=[], wins=[{}], rubric=RUBRIC_VERSION,
                                    metrics=dict(fidelity_failures=0, severe_voice_losses=0))
            state = {"specialists": library}
            scene = {"ai_draft": "Rain fell. I stopped."}
            self.assertIsNone(specialists.schedule(state, 100))
            for kind, name, expected in [("combination", "both", "Rain drummed. I froze."),
                    ("ablation", "left", "Rain drummed. I stopped."), ("ablation", "right", "Rain fell. I froze.")]:
                plan = specialists.schedule(state, evolution.MAX_TREE_BYTES)
                self.assertEqual(plan["kind"], kind)
                folder, spec = specialists.assemble(root / name, plan, library, evolution.tree_files)
                result = execute_candidate(folder, scene, budget=spec["planned_llm_calls"], complete=None, verify_splices=True)
                self.assertEqual(result["rewritten_text"], expected, result)
                trial = {"rows": [{"task": "dev/1", "result": {"llm_calls": 0}, "judge": {"quality_delta": .5}}],
                         "metrics": {"mean_model_calls": 0}}
                specialists.record_experiment(state, plan, trial, kind, ["dev/1"])
            self.assertIsNone(specialists.schedule(state, evolution.MAX_TREE_BYTES))
            self.assertEqual(state["combinations"]["combination"]["paired_gains"], {"dev/1": 0})

