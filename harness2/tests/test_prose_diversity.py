"""CPU-only style-collapse controls and their integration with research selection."""
import json
import tempfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import Mock, patch

from harness2.benchmarks.novel_prose import workspace

workspace()
from scripts import evolution, stylometrics  # noqa: E402
from scripts.diversity import audit_corpus  # noqa: E402

DRAFTS = (
    "I was late. I ran down the hill. Rain hit me. I kept my head low. My coat was wet. "
    "I missed the bus. I had no money. I looked up. There was no answer. I waited.",
    "Although the hall had been empty all morning, the caretaker stayed near the window, where he could "
    "see the old station across the road; he wondered whether the next train, which was usually late, "
    "would arrive before the lamps were lit.",
    '“Can you see it?” Mina asked. “No, it has gone,” Sam replied. They both watched the shore. '
    '“Shall we leave?” she said. “Wait until morning.” The water moved past the rocks as they sat quietly.',
)


def corpus(rewrites, drafts=DRAFTS):
    return [{"scene_id": f"dev/{i}", "book_id": str(i), "draft": draft, "rewrite": rewrite}
            for i, (draft, rewrite) in enumerate(zip(drafts, rewrites))]


class DiversityTests(TestCase):
    def test_preserved_differences_and_existing_repetitions_are_not_penalized(self):
        rows = corpus(DRAFTS)
        audit = audit_corpus(rows)
        self.assertTrue(audit["passed"])
        self.assertEqual(audit["voice_preservation"], 1)
        self.assertAlmostEqual(audit["cross_book_retention"], 1)
        phrase = "The world seemed to hold its breath."
        repeated = tuple(text + " " + phrase for text in DRAFTS)
        self.assertTrue(audit_corpus(corpus(repeated, repeated))["passed"])
        quoted = tuple(text + ' "The world seemed to hold its breath," she said.' for text in DRAFTS)
        self.assertEqual(audit_corpus(corpus(quoted))["new_shared_phrases"], 0)

    def test_rejects_new_repeated_phrases_across_books(self):
        rewrites = tuple(text + " The world seemed to hold its breath." for text in DRAFTS)
        result = audit_corpus(corpus(rewrites))
        self.assertFalse(result["passed"])
        self.assertGreater(result["new_shared_phrases"], 0)
        self.assertTrue(any("five-word" in reason for reason in result["reasons"]))

    def test_rejects_voice_convergence_even_without_new_shared_phrases(self):
        # All scenes adopt the same short third-person sentence pattern with different words.
        rewrites = (
            "She ran down the hill. She missed her bus. The rain struck her. Her coat was soaked. "
            "She had no cash. She watched the road. She stood on the pavement. She waited there.",
            "He stood by a window. He saw a station. The corridor was vacant. He watched the track. "
            "He expected a delay. The lamps were dark. He remained inside. He waited patiently.",
            "They sat by rocks. They watched the sea. Mina asked a question. Sam gave his reply. "
            "They considered leaving. They waited for dawn. The water moved. They remained silent.",
        )
        audit = audit_corpus(corpus(rewrites))
        self.assertEqual(audit["new_shared_phrases"], 0)
        self.assertTrue(audit["template_collapse"])
        self.assertLess(audit["cross_book_retention"], .60)
        self.assertFalse(audit["passed"])
        self.assertTrue(any("collapsed" in reason for reason in audit["reasons"]))
        contextual = audit_corpus([dict(scene, context=scene["draft"] * 4) for scene in corpus(rewrites)])
        self.assertGreater(contextual["mean_context_voice_drift"], .12)
        self.assertTrue(any("surrounding narrative voice" in reason for reason in contextual["reasons"]))

    def test_flat_reference_range_and_source_exception(self):
        references = [{"sentence_burstiness": float(i)} for i in range(11)]
        book = {"book_id": "fiction", "era": "modern", "genre": "fiction"}
        metadata = {"era": "modern", "genre": "fiction"}
        with (patch.object(stylometrics, "_reference_books", return_value=[book]),
              patch.object(stylometrics, "_book_vectors", return_value=references),
              patch.object(stylometrics, "features", side_effect=lambda x: {"sentence_burstiness": float(x)})):
            self.assertEqual(stylometrics.style_score("2", metadata)["score"], 1)
            self.assertEqual(stylometrics.style_score("8", metadata)["score"], 1)
            self.assertLess(stylometrics.style_score("25", metadata)["score"], 1)
            self.assertEqual(stylometrics.style_score("25", metadata, draft="25")["score"], 1)

    def test_diversity_failure_skips_all_model_judging_and_preserves_mini_cache(self):
        adapter = Mock(judge_model="codex_cli/default")
        tasks = [f"dev/{i}" for i in range(3)]
        drafts = {task: DRAFTS[i] for i, task in enumerate(tasks)}
        adapter.scene.side_effect = lambda task: {"ai_draft": drafts[task], "metadata": {"book_id": task}}
        result = lambda task: {"rewritten_text": drafts[task] + " The world seemed to hold its breath.",
                               "llm_calls": 0, "local_cpu_seconds": .01, "runtime_error": ""}
        with tempfile.TemporaryDirectory() as tmp, patch.object(evolution, "_run_result", side_effect=
                lambda _a, _c, _s, task, _p, _t: result(task)), patch.object(evolution, "CodexJudge") as judge:
            root = Path(tmp)
            rows = evolution.evaluate_tasks(adapter, root, "one", root, {}, tasks, {"calibration": ""},
                                            None, gold=False, timeout=30, screen_noop=True)
            self.assertTrue(all(row["judge"]["gate"] == "diversity" for row in rows))
            judge.assert_not_called()
            trial = {"metrics": evolution.metrics(rows)}
            self.assertFalse(trial["metrics"]["diversity_passed"])
            self.assertIsNone(evolution.choose([trial], threshold=0))
            mini = root / "one/evaluations/dev/0.json"
            old = mini.read_text()
            evolution.evaluate_tasks(adapter, root, "one", root, {}, tasks, {"calibration": ""},
                                     None, gold=True, timeout=30)
            self.assertEqual(mini.read_text(), old)
            self.assertFalse(json.loads((root / "one/diversity-audits/full-dev.json").read_text())["passed"])

    def test_mini_dev_rotates_without_growing_and_covers_each_book(self):
        adapter = Mock()
        tasks = [f"dev/{book}-{i}" for book in ("a", "b", "c") for i in range(7)]
        adapter.scene.side_effect = lambda task: {"metadata": {"book_id": task.split("/")[1][0]}}
        all_seen = set()
        for round_index in range(7):
            mini = evolution.stratified(adapter, tasks, round_index)
            self.assertEqual(len(set(mini)), 6)
            self.assertEqual(mini, evolution.stratified(adapter, tasks, round_index))
            all_seen.update(mini)
        self.assertEqual(all_seen, set(tasks))

    def test_proposer_history_omits_heldout_feedback(self):
        text = 'Dev hypothesis\n- **measured** {"held_out": {"score": 0.9}}\n- **failures** [{"scene": "test/book"}]\nDev result\n'
        self.assertEqual(evolution._dev_history(text), "Dev hypothesis\nDev result\n")

    def test_archive_preserves_distinct_verified_objective_winners(self):
        def trial(name, family, quality, voice, calls, passed=True):
            return {"key": name, "stage": "full-dev", "candidate": Path(name), "spec": {"family": family},
                    "metrics": {"composite": quality, "voice_preservation": voice, "diversity_score": voice,
                                "mean_model_calls": calls, "mean_local_seconds": .1, "pass_rate": 1,
                                "draft_win_rate": .9, "noop": False, "diversity_passed": passed}}
        state = {}
        evolution.archive_candidates(state, [trial("prompt", "prompt", .9, .7, 1),
                                              trial("classifier", "classifier", .8, .98, 0),
                                              trial("collapse", "algorithmic", .99, 1, 0, False)], "run/round")
        self.assertEqual(state["archive"]["quality"]["id"], "run/round/prompt")
        self.assertEqual(state["archive"]["voice"]["id"], "run/round/classifier")
        self.assertEqual(state["archive"]["efficiency"]["id"], "run/round/classifier")
        self.assertNotIn("family:algorithmic", state["archive"])
