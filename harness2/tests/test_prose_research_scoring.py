"""Regression coverage for the continuous, reader-verified editorial policy."""
import json
import random
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from harness2.benchmarks.novel_prose import workspace

workspace()
from scripts import prose_calibration as calibration
from scripts.diversity import audit_corpus
from scripts.evaluate_prose import _check_fidelity, pairwise
from scripts.prose_reward import DIMENSIONS, RUBRIC_VERSION, cohort_reward, craft_result


def vote(side="A", **axes):
    return {"candidate_side": side, "dimensions": dict.fromkeys(DIMENSIONS, 0) | axes}


def row(tier, comparison, calls=1):
    return {"quality_tier": tier, "judge": {"gate": "passed", "rubric": comparison["rubric"],
                                           "comparisons": {"draft": comparison}},
            "result": {"llm_calls": calls}}


class ContinuousRewardTests(TestCase):
    def test_large_gain_absorbs_minor_rhythm_loss(self):
        gain = craft_result([vote(immersion=2, characterization=2, voice=2, rhythm=-1)])
        self.assertAlmostEqual(gain["delta"], .60)
        self.assertTrue(gain["material_win"])
        self.assertTrue(gain["tradeoff_acceptable"])
        self.assertEqual(gain["losses"], ["rhythm"])
        minor = craft_result([vote(specificity=1, rhythm=-1)])
        self.assertAlmostEqual(minor["delta"], .025)
        self.assertFalse(minor["material_win"])
        self.assertFalse(minor["tradeoff_acceptable"])
        self.assertFalse(cohort_reward([row("poor", minor)])["quality_eligible"])

    def test_protected_axes_and_efficiency(self):
        voice_loss = craft_result([vote(immersion=2, characterization=2, voice=-1)])
        self.assertTrue(voice_loss["protected_regression"])
        self.assertFalse(cohort_reward([row("poor", voice_loss)])["quality_eligible"])
        win = craft_result([vote(voice=1)])
        self.assertEqual(win["delta"], .10)
        no_change = craft_result([vote()])
        self.assertTrue(cohort_reward([row("poor", win), row("strong", no_change)])["quality_eligible"])
        self.assertEqual(cohort_reward([row("poor", win, 0)])["ranking_score"],
                         cohort_reward([row("poor", win, 2)])["ranking_score"])
        self.assertFalse(cohort_reward([row("poor", win), row("strong", craft_result([vote(rhythm=-1)]))])["quality_eligible"])

    def test_swap_normalizes_fractional_scores(self):
        result = craft_result([vote(voice=1), vote("B")])
        self.assertAlmostEqual(result["delta"], .05)
        self.assertFalse(result["material_win"])
        self.assertEqual(result, craft_result([vote("B", voice=-1), vote()]))


class SemanticJudgeTests(TestCase):
    def test_context_and_confident_forced_swap(self):
        judge = Mock()
        judge.call.return_value = SimpleNamespace(text=json.dumps({
            "preference": "A", "margin": .9,
            "dimensions": dict.fromkeys(DIMENSIONS, 0), "evidence": [],
        }))
        scene = {"metadata": {"era": "modern"}, "outline": [],
                 "context_before": "BEGIN " + ("word " * 500), "context_after": ("word " * 500) + " END"}
        verdict = pairwise(scene, "She waited by the wall.", "She waited by the door.", judge,
                           "fixture", rng=random.Random(1), calibration="", always_swap=True)
        self.assertEqual(judge.call.call_count, 2)
        payload = json.loads(judge.call.call_args_list[0].args[0].split("\n\n", 1)[1])
        self.assertEqual(payload["context"]["before"], scene["context_before"])
        self.assertEqual(payload["context"]["after"], scene["context_after"])
        self.assertEqual(verdict["score"], .5)

    def test_quoted_new_fidelity_error_and_uncertain_coverage(self):
        scene = {"outline": ["Mara arrives"], "ai_draft": "Mara arrived."}
        judge = Mock()
        base = {"baseline_scores": [1], "scores": [0], "baseline_issues": [], "new_issues": []}
        judge.call.return_value = SimpleNamespace(text=json.dumps(base))
        verdict = _check_fidelity(scene, "Theo arrived.", judge, "test")
        self.assertTrue(verdict[1][0].startswith("Uncertain:"))
        base["new_issues"] = [{"category": "actor", "claim": "Theo acts in Mara's place",
                               "original": "Mara", "rewrite": "Theo", "beats": [1], "certainty": "confirmed"}]
        judge.call.return_value = SimpleNamespace(text=json.dumps(base))
        verdict = _check_fidelity(scene, "Theo arrived.", judge, "test")
        self.assertTrue(verdict[1][0].startswith("actor:"))

    def test_voice_anchor_does_not_force_weak_draft_similarity(self):
        draft = "She heard the rain. She went out. She saw the tree. She watched the branches. She opened her hand. " * 5
        prose = "Rain from the black eaves scattered as she crossed beneath the tree, then gathered in the hand she held out. " * 5
        result = audit_corpus([{"book_id": "one", "scene_id": "dev/1", "draft": draft,
                                "rewrite": prose, "context": prose, "quality_tier": "poor"}])
        self.assertGreater(result["mean_voice_drift"], 0)
        self.assertEqual(result["voice_preservation"], 1)


class VerificationTests(TestCase):
    def test_controls_leave_space_for_real_writer_comparison(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            passages = []
            for index in range(5):
                original = f"Opening of scene {index} that gets a paragraph break.\n\nI don't know."
                passages.append({"author_id": "writer-a", "scene_id": f"a-{index}", "original": original,
                                 "context_before": "Earlier", "context_after": "Later", "metadata": {"era": "modern"}})
            with patch("scripts.reference_expansion.verification_passages", return_value=passages):
                self.assertEqual(len(calibration.prepare_verification(root)), 2)
                mocked_writer = Mock(return_value="A meaningful alternative from the local writer.")
                new = calibration.prepare_editor_verification("ollama/fixture:tag", root=root, complete=mocked_writer)
                self.assertEqual(len(new), 1)
                self.assertEqual(len(calibration.prepare_editor_verification(
                    "ollama/fixture:tag", root=root, complete=mocked_writer)), 0)
                self.assertEqual(mocked_writer.call_count, 1)
            self.assertEqual(len(calibration._queue_records(root, "verification")), 3)

    @staticmethod
    def fixture(root):
        cases = []
        for author in range(8):
            for scene in range(3):
                prefix = f"author {author}, scene {scene}"
                cases.append({"author_id": f"author-{author}", "scene_id": prefix,
                              "candidate": prefix + " saw the cat.",
                              "comparison": prefix + " saw the quiet cat.",
                              "context_before": "Previous page.", "context_after": "Following page.",
                              "metadata": {"era": "modern"}, "outline": []})
        calibration.queue_verification_cases(cases, root=root)
        records = calibration._queue_records(root, "verification")
        votes = []
        for batch in (1, 2):
            for index, pair in enumerate(record for record in records if record["verification_batch"] == batch):
                votes.append({"type": "vote", "pair_id": pair["id"],
                              "preference": "candidate" if index % 2 else "other", "strength": .5})
        (root / "human_feedback.jsonl").write_text("\n".join(json.dumps(vote) for vote in votes))
        return records

    def verify(self, root, correct):
        batches = calibration._selected_batches(root, "verification")
        predictions = {}
        for batch, pairs in batches.items():
            for index, (pair, choice) in enumerate(pairs):
                expected = choice["preference"]
                predictions[pair["id"]] = expected if index < correct[batch - 1] else "Tie"
        def choose(scene, candidate, other, judge, label, **kwargs):
            self.assertEqual(kwargs["calibration"], "guidance")
            self.assertEqual(scene["context_before"], "Previous page.")
            return {"decision": predictions[label], "score": .5, "delta": 0., "votes": []}
        with (patch("scripts.evaluate_prose.independent", side_effect=choose) as call,
              patch.object(calibration, "_safety_check", return_value=[{"passed": True}])):
            report = calibration.refresh_verification("codex_cli/test", "guidance", identity="version",
                                                       root=root, judge=Mock())
        self.assertEqual(call.call_count, 24)
        return report

    def test_9_in_each_batch_passes_and_binding_invalidates(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            records = self.fixture(root)
            authors = [{row["author_id"] for row in records if row["verification_batch"] == batch}
                       for batch in (1, 2)]
            self.assertEqual(len(records), 24)
            self.assertFalse(authors[0] & authors[1])
            report = self.verify(root, (9, 9))
            self.assertTrue(report["passed"])
            self.assertTrue(calibration.promotion_allowed("codex_cli/test", "guidance", identity="version", root=root))
            self.assertFalse(calibration.promotion_allowed("codex_cli/test", "new notes", identity="version", root=root))
            self.assertFalse(calibration.promotion_allowed("codex_cli/test", "guidance", identity="different", root=root))
            self.assertEqual(calibration.refresh_verification("codex_cli/test", "new notes", identity="version", root=root)["status"],
                             "pending")

    def test_10_and_8_fails_despite_18_total_matches(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self.fixture(root)
            report = self.verify(root, (10, 8))
            self.assertFalse(report["passed"])
            self.assertEqual([batch["matches"] for batch in report["batches"]], [10, 8])
            self.assertFalse(calibration.promotion_allowed("codex_cli/test", "guidance", identity="version", root=root))
