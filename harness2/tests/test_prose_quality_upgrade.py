"""Regression checks for challenge benchmark and signed editorial reward."""
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from harness2.benchmarks.novel_prose import workspace

workspace()
from sandbox.edit_policy import select_edits
from scripts import evolution, challenge_benchmark, prose_calibration
from scripts.candidate_isolation import _edit_stats
from scripts.evaluate_prose import _check_fidelity, add_gold, pairwise
from scripts.prose_reward import DIMENSIONS, cohort_reward, craft_result
import random


class QualityTests(unittest.TestCase):
    @staticmethod
    def row(tier, delta, calls=0, gate="passed"):
        return {"quality_tier": tier, "judge": {"gate": gate, "comparisons": {"draft": {"delta": delta}}},
                "result": {"llm_calls": calls}}

    def test_quality_floors_and_explicit_efficiency(self):
        def trial(poor, mid, strong, calls):
            return cohort_reward([self.row("poor", poor, calls), self.row("mediocre", mid, calls),
                                  self.row("strong", strong, calls)])
        weak = trial(0, 0, 0, 0)
        self.assertFalse(weak["quality_eligible"])
        self.assertEqual(weak["efficiency_bonus"], 0)
        self.assertLess(trial(-.5, -.2, 0, 0)["quality"], 0)
        self.assertFalse(trial(.8, .5, -.5, 0)["quality_eligible"])
        fast = trial(.6, .3, 0, 0)
        single = trial(.6, .3, 0, 1)
        double = trial(.6, .3, 0, 2)
        self.assertTrue(fast["quality_eligible"])
        self.assertAlmostEqual(fast["quality"], .39)
        self.assertAlmostEqual(fast["ranking_score"] - double["ranking_score"], .20)
        self.assertAlmostEqual(single["ranking_score"] - double["ranking_score"], .15)
        self.assertGreater(trial(.9, .7, .2, 2)["ranking_score"], fast["ranking_score"])

    def test_severe_voice_loss_blocks_advancement_in_both_ab_orders(self):
        row = self.row("poor", .65)
        votes = [{"candidate_side": "A", "dimensions": {"voice": -2}},
                 {"candidate_side": "B", "dimensions": {"voice": 1}}]
        row["judge"]["comparisons"]["draft"]["votes"] = votes
        reward = cohort_reward([row])
        self.assertEqual(reward["severe_voice_losses"], 1)
        self.assertFalse(reward["quality_eligible"])
        self.assertEqual(reward["efficiency_bonus"], 0)
        votes[1]["dimensions"]["voice"] = -1
        self.assertTrue(cohort_reward([row])["quality_eligible"])

    def test_substantial_reconstruction_depends_on_weakness_and_gain(self):
        draft = "The sound of his boots was loud as he walked across the floor."
        rewrite = "His boots thundered across the floor with each step he took."
        edit = dict(start=0, end=len(draft), text=rewrite, weakness=.9, gain=.3, risk=.1)
        self.assertGreater(evolution._word_edit_ratio(draft, rewrite), .50)
        self.assertEqual(select_edits(draft, [edit], policy="legacy")["rewritten_text"], rewrite)
        for change in ({"weakness": .1}, {"risk": .4}, {"conflict": "voice"}, {"conflict": "story"}):
            self.assertEqual(select_edits(draft, [edit | change], policy="legacy")["rewritten_text"], draft)

    def test_partial_splicing_stops_unsafe_edits_without_blocking_valid_siblings(self):
        weak = "She was aware of rain hitting the roof."
        tail = ' “Stay here,” she said. He might not arrive before 6.'
        original = weak + tail
        def edit(source, text, gain=.8):
            start = original.index(source)
            return dict(start=start, end=start + len(source), text=text, gain=gain, weakness=.85, risk=.1)
        edits = [
            edit(weak, "Rain drummed on the roof."),
            edit(weak, "She heard rain hitting the roof.", .4),
            edit("Stay here", "Come along"),
            edit("might not", "might"),
            edit("might", "will"),
            edit("before", "after"),
            edit("6", "10"),
            edit("she said.", "She said!"),
        ]
        result = select_edits(original, edits, policy="legacy")
        self.assertEqual(result["rewritten_text"], "Rain drummed on the roof." + tail)
        stats = _edit_stats(result["edit_stats"])
        self.assertEqual(stats["accepted"], 1)
        self.assertEqual(stats["generated"], 8)
        self.assertEqual(set(stats["rejected"]),
                         {"dialogue", "polarity", "modality", "logic", "quantity", "cosmetic", "overlap"})
        self.assertEqual(evolution._edit_diagnostics([result, result])["accepted"], 2)
        for invalid in (None, stats | {"generated": 0}, stats | {"rejected": {"untrusted text": 7}}):
            with self.assertRaises(ValueError):
                _edit_stats(invalid)

    def test_poor_sample_retry_is_bounded_and_control_edits_do_not_count(self):
        samples = [{"draft_excerpt": "Rain came down hard on the roof.", "genre": "fiction",
                    "era": "modern", "quality_tier": tier} for tier in ("poor", "poor", "poor", "strong")]
        def run(candidate, scene, *, budget, complete, require_edits):
            self.assertTrue(require_edits)
            self.assertEqual(budget, 0)
            draft = scene["ai_draft"]
            text = "Rain drummed against the roof." if proposer.call_count == 2 or run_mock.call_count == 4 else draft + "!"
            return dict(runtime_error="", budget_exceeded=False, rewritten_text=text)
        def generate(model, prompt, *, candidate, **kwargs):
            self.assertTrue((candidate / "edit_policy.py").exists())
            (candidate / "pipeline.py").write_text("# new proposal")
            return json.dumps(dict(family="algorithmic", hypothesis="Restructure weak sentences",
                                   expected_mechanism="Replace filler", metadata_used=[], planned_llm_calls=0))
        with tempfile.TemporaryDirectory() as td, patch.object(evolution, "codex_isolated", side_effect=generate) as proposer, \
                patch.object(evolution, "execute_candidate", side_effect=run) as run_mock:
            seed = Path(td) / "seed"
            seed.mkdir()
            (seed / "pipeline.py").write_text("# original")
            _, spec = evolution.propose(Path(td), "algorithmic-1", "algorithmic", seed, samples,
                                        [], "", {}, [], "codex_cli/default", 30)
            self.assertEqual(proposer.call_count, 2)
            self.assertIn("Too few substantive revisions", proposer.call_args.args[1])
            self.assertEqual(len(spec["offline_self_check"]["poor_word_edits"]), 3)
            self.assertEqual(spec["edit_policy"], evolution.EDIT_POLICY)

    def test_craft_win_on_one_axis_with_reader_tie_and_ab_swap(self):
        def vote(side, **axes):
            return {"raw_preference": "Tie", "candidate_side": side,
                    "dimensions": dict.fromkeys(DIMENSIONS, 0) | axes}

        result = craft_result([vote("A", immersion=1), vote("B", immersion=-1)])
        self.assertAlmostEqual(result["delta"], .125)
        self.assertEqual(result["wins"], ["immersion"])
        rhythm_only = craft_result([vote("A", rhythm=2)])
        self.assertAlmostEqual(rhythm_only["delta"], .10)
        self.assertFalse(rhythm_only["material_win"])
        tradeoff = craft_result([vote("B", characterization=-2, voice=1)])
        self.assertGreater(tradeoff["delta"], 0)
        self.assertFalse(tradeoff["material_win"])
        self.assertTrue(tradeoff["protected_regression"])
        self.assertEqual(craft_result([vote("A", voice=1), vote("B", voice=1)])["delta"], 0)
        self.assertFalse(cohort_reward([self.row("poor", .25, 0)])["quality_eligible"])
        judge = Mock()
        scene = {"scene_id": "one", "metadata": {"era": "modern"}, "outline": ["A scene"]}
        result = pairwise(scene, "same", "same", judge, "identity", rng=random.Random(0), calibration="")
        self.assertEqual(result["delta"], 0)
        judge.call.assert_not_called()

    def test_differential_fidelity_inherited_versus_new(self):
        scene = {"outline": ["A", "B", "C"], "ai_draft": "draft"}
        judge = Mock()
        judge.call.return_value = SimpleNamespace(text=json.dumps({"baseline_scores": [1, 1, 0], "scores": [1, 1, 0],
                                       "baseline_issues": ["Missing C already"], "new_issues": []}))
        fidelity, issues, baseline, inherited = _check_fidelity(scene, "rewrite", judge, "fidelity")
        self.assertEqual(issues, [])
        self.assertEqual(fidelity, baseline)
        self.assertEqual(len(inherited), 1)
        judge.call.assert_called_once()
        judge.call.return_value = SimpleNamespace(text=json.dumps({"baseline_scores": [1, 1, 0], "scores": [0, 1, 1],
                                       "baseline_issues": [], "new_issues": []}))
        self.assertTrue(_check_fidelity(scene, "rewrite", judge, "fidelity")[1])

    def test_tier_stratification_and_fixed_split(self):
        adapter = Mock()
        tasks = [f"dev/{b}-{i}" for b, n in (("a", 7), ("b", 7), ("c", 6)) for i in range(n)]
        adapter.tasks.return_value = tasks
        adapter.scene.side_effect = lambda task: {"metadata": {"book_id": task[4]}}
        allocation = dict(challenge_benchmark.schedule(adapter, "dev"))
        self.assertEqual(Counter(allocation.values()), {"poor": 10, "mediocre": 6, "strong": 4})
        adapter.scene.side_effect = lambda task: {"metadata": {"book_id": task[4]}, "quality_tier": allocation[task]}
        for index in range(4):
            mini = evolution.stratified(adapter, tasks, index)
            self.assertEqual(Counter(allocation[t] for t in mini), {"poor": 3, "mediocre": 2, "strong": 1})
            self.assertEqual(Counter(t[4] for t in mini), {"a": 2, "b": 2, "c": 2})

    def test_human_control_is_hidden_from_proposer_and_reuses_draft_comparison(self):
        adapter = Mock()
        adapter.scene.side_effect = lambda task: {
            "ai_draft": "Protected published text." if task == "dev/strong" else "Weak fictional prose.",
            "human_control": task == "dev/strong", "quality_tier": "strong" if task == "dev/strong" else "poor",
            "metadata": {"genre": "fiction", "era": "modern"},
        }
        samples = evolution._samples(adapter, ["dev/strong", "dev/poor"])
        self.assertEqual([sample["scene_id"] for sample in samples], ["dev/poor"])
        judge = Mock()
        comparison = {"score": .5, "delta": 0.0}
        verdict = {"gate": "passed", "comparisons": {"draft": comparison}, "fidelity": 1, "style": {}}
        result = add_gold({"human_control": True}, {"llm_calls": 0}, verdict, judge, label="strong", seed=0)
        self.assertEqual(result["comparisons"]["gold"], comparison)
        judge.call.assert_not_called()

    def test_report_agenda_covers_every_family(self):
        self.assertEqual(set(evolution.CRAFT_TASKS), set(evolution.FAMILIES))
        self.assertTrue(set(evolution.REPORT_AGENDA) <= set(evolution.FAMILIES))
        self.assertTrue(all(len(ideas) == 2 and ideas[0] != ideas[1] for ideas in evolution.REPORT_AGENDA.values()))

    def test_generator_records_seed_and_does_not_modify_frozen_source(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data, dest = root / "original", root / "derived"
            source = data / "dev/example.json"
            source.parent.mkdir(parents=True)
            source.write_text('{"unchanged": true}')
            original = source.read_bytes()
            adapter = Mock()
            adapter.scene.return_value = {"ai_draft": "original", "human_gold": "private reference", "metadata": {},
                                           "outline": ["A plot event"], "context_before": "", "context_after": ""}
            with patch.object(challenge_benchmark, "DATA", data), patch.object(challenge_benchmark, "schedule", return_value=[("dev/example", "poor")]), \
                    patch.object(challenge_benchmark, "check_model"), patch.object(challenge_benchmark, "complete", return_value="unpolished prose " * 300) as model:
                self.assertEqual(challenge_benchmark.generate(adapter, dest, limit=1), 1)
            record = json.loads((dest / "drafts/dev/example.json").read_text())
            self.assertEqual(source.read_bytes(), original)
            self.assertIsNone(record["quality_tier"])
            self.assertEqual(record["generation_seed"], 1001)
            self.assertNotIn("private reference", model.call_args.args[1])
            self.assertNotIn("human_gold", record)
            (dest / "manifest.json").write_text('{"status": "frozen"}')
            with self.assertRaisesRegex(ValueError, "frozen"):
                challenge_benchmark.generate(adapter, dest, limit=1)

    def test_segmented_heldout_draft_preserves_model_and_all_assigned_beats(self):
        scene = {"outline": [f"beat-{i}" for i in range(6)], "metadata": {},
                 "context_before": "prior context", "context_after": "following context"}
        with tempfile.TemporaryDirectory() as td, patch.object(challenge_benchmark, "complete", return_value="narrative word " * 150) as model:
            text, prompts, seeds = challenge_benchmark._segmented_draft("ollama/qwen3.5:9b", scene, 900, 42,
                                                                      Path(td), "test/scene", 0, 1)
        self.assertEqual(len(text.split()), 600)
        self.assertEqual(seeds, [42, 43])
        self.assertEqual(model.call_count, 2)
        self.assertTrue(all(call.args[0] == "ollama/qwen3.5:9b" for call in model.call_args_list))
        assigned = [json.loads(prompt.split("\n\n", 1)[1])["assigned_beats"] for prompt in prompts]
        self.assertEqual(sum(assigned, []), scene["outline"])

    def test_calibration_requires_unique_non_skip_votes(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "human_feedback.jsonl").write_text("\n".join(json.dumps(r) for r in [
                {"type": "vote", "pair_id": "a", "calibration": True, "preference": "candidate"},
                {"type": "vote", "pair_id": "a", "calibration": True, "preference": "tie"},
                {"type": "vote", "pair_id": "b", "calibration": True, "preference": "skip"},
                {"type": "vote", "pair_id": "c", "calibration": False, "preference": "other"},
            ]))
            self.assertEqual(prose_calibration.ready(root), 1)


if __name__ == "__main__":
    unittest.main()
