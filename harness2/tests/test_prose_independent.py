import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from scripts import evaluate_prose as evaluator
from scripts.prose_reward import DIMENSIONS, independent_result, cohort_reward, RUBRIC_VERSION, PAIRWISE_VERSION


class IndependentTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.judge = evaluator.bind_ratings(Mock(model="codex_cli/test"), self.root, "id")

        def vote(prompt, context, label):
            text = json.loads(prompt.split("\n\n")[1])["passage"]
            return SimpleNamespace(text=json.dumps(dict(
                evidence=text, effect="An audible beat", dimension="voice",
                scores=dict.fromkeys(DIMENSIONS, 5 if text.startswith("B") else 4))))
        self.judge.call.side_effect = vote

    def compare(self, a, b):
        return evaluator.independent({}, a, b, self.judge, "test")

    def test_order_and_identity(self):
        self.assertEqual(self.compare("A", "A")["decision"], "Tie")
        self.judge.call.assert_not_called()
        a, b = self.compare("B", "A"), self.compare("A", "B")
        self.assertEqual((a["delta"], b["delta"]), (1, -1))
        self.assertEqual((a["decision"], b["decision"]), ("candidate", "other"))
        self.assertTrue(a["material_win"])
        self.assertFalse(b["material_win"])
        self.assertEqual(self.judge.call.call_count, 4)

    def test_cache(self):
        self.compare("B", "A")
        self.compare("B", "C")
        self.assertEqual(self.judge.call.call_count, 6)
        self.judge.model = "different"
        self.compare("B", "A")
        self.judge.evaluation_identity = "new"
        self.compare("B", "A")
        with patch.object(evaluator, "RUBRIC_VERSION", "new"):
            self.compare("B", "A")
        self.assertEqual(self.judge.call.call_count, 18)
        for path in (self.root/RUBRIC_VERSION).glob("*.json"):
            path.write_text("{}")
        self.compare("B", "A")
        self.assertEqual(self.judge.call.call_count, 22)

    def test_material(self):
        base = dict.fromkeys(DIMENSIONS, 4)
        tie = independent_result(base | dict(immersion=5, momentum=5), base)
        self.assertEqual((tie["decision"], tie["delta"], tie["material_win"]), ("Tie", .35, False))
        self.assertTrue(independent_result(base | dict(immersion=6, rhythm=3), base)["material_win"])
        for change in (dict(immersion=7, voice=3), dict(immersion=7, rhythm=2), dict.fromkeys(DIMENSIONS, 4.5)):
            self.assertFalse(independent_result(base | change, base)["material_win"])
        with self.assertRaises(ValueError):
            cohort_reward([{"judge": {"rubric": r}} for r in (PAIRWISE_VERSION, RUBRIC_VERSION)])

    def test_fidelity_first(self):
        for issue in ("invented event", "Uncertain: event"):
            with patch.object(evaluator, "_check_fidelity", return_value=(.9, [issue], .95, [])):
                v = evaluator.evaluate({"ai_draft": "A"}, dict(rewritten_text="B", llm_calls=1, local_cpu_seconds=1),
                                       "A", self.judge, label="test", seed=1)
            self.assertIsNone(v["composite"])
            self.assertNotIn("comparisons", v)
        self.judge.call.assert_not_called()

    def test_reference_reuse_and_raw_quality_delta(self):
        scene = {"ai_draft": "A", "human_gold": "G", "metadata": {}}
        def assess(text):
            return evaluator.evaluate(scene, dict(rewritten_text=text, llm_calls=1, local_cpu_seconds=.1),
                                      "C", self.judge, label=text, seed=1, include_gold=True)
        with patch.object(evaluator, "_check_fidelity", return_value=(1., [], 1., [])) as fidelity, \
                patch.object(evaluator, "style_score", return_value={}):
            first = assess("B")
            self.assertEqual(self.judge.call.call_count, 8)
            second = assess("Better")
            self.assertEqual(self.judge.call.call_count, 10)
            self.assertEqual(fidelity.call_count, 2)
        for verdict in (first, second):
            self.assertEqual(verdict["quality_delta"], 1.)
            self.assertEqual(verdict["composite"], 1.)
            self.assertEqual(set(verdict["comparisons"]), {"champion", "draft", "gold"})

    def test_invalid_reply_does_not_become_a_rating(self):
        self.judge.call.side_effect = None
        self.judge.call.return_value = SimpleNamespace(text=json.dumps({
            "scores": dict.fromkeys(DIMENSIONS, 8), "dimension": "voice",
            "effect": "Evidence", "evidence": "B"}))
        from scripts.prose_common import InvalidModelReply
        with self.assertRaises(InvalidModelReply):
            self.compare("B", "A")
        self.assertEqual(self.judge.call.call_count, 3)
        self.assertFalse(list(self.root.rglob("*.json")))

    def test_reflection_distinguishes_positive_tie_from_material_win(self):
        from scripts.prose_experience import _row_observation
        for gap, decision in ((.05, "Tie"), (1.5, "candidate")):
            row = {"judge": {"rubric": RUBRIC_VERSION, "quality_delta": gap, "gate": "passed",
                             "abstained": False, "comparisons": {"draft": {
                                 "decision": decision, "material_win": decision == "candidate"}}}}
            evidence = _row_observation(row)
            self.assertEqual(evidence["rubric"], RUBRIC_VERSION)
            self.assertEqual(evidence["quality_delta"], gap)
            self.assertEqual(evidence["decision"], decision)
            self.assertEqual(evidence["material_win"], gap > .35)
