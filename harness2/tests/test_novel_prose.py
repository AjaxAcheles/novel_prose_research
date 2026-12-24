"""Offline checks for novel-prose research and standalone human review."""
from __future__ import annotations

import asyncio
import json
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from harness2.benchmarks.novel_prose import workspace
from harness2.cli._common import BENCHES, make_adapter
from harness2.cli.run_sweep import main as run_sweep
from harness2.core.spec import BenchmarkAdapter
from harness2.preflight import check

workspace()
from sandbox.llm_client import CallBudgetExceeded, LLMClient  # noqa: E402
from sandbox.pipeline import rewrite_scene  # noqa: E402
from scripts import run_prose  # noqa: E402
from scripts.build_benchmark import build_scene, compare_draft, replace_names  # noqa: E402
from scripts.evaluate_prose import constraints, evaluate, pairwise  # noqa: E402
from telegram_hitl.bot import ReviewBot, dry_run, public_pair  # noqa: E402
from telegram_hitl.html_builder import build_html  # noqa: E402


class NovelProseTests(unittest.TestCase):
    def test_local_rewriter_and_codex_research_roles_preflight(self):
        roles = {f"NOVEL_PROSE_{role}_MODEL": "" for role in ("EXECUTOR", "JUDGE", "PROPOSER")}
        with patch.dict("os.environ", roles):
            cx = make_adapter("novel_prose", None, "cx")
        self.assertIsInstance(cx, BenchmarkAdapter)
        self.assertIn("novel_prose", BENCHES)
        self.assertEqual(cx.spec.name, "novel_prose")
        self.assertTrue(cx.executor_model.startswith("ollama/"))
        self.assertEqual((cx.judge_model, cx.proposer_model), ("codex_cli/gpt-6.2-sol",) * 2)
        self.assertEqual(cx.substrate.surface().always_on, ("pipeline.py",))
        with (
            patch("harness2.benchmarks.novel_prose.shutil.which", return_value="/bin/codex") as which,
            patch("scripts.local_rewriter.check_model") as check_local,
            patch.object(cx, "catalog", return_value={}),
            patch.object(cx, "tasks", return_value=["fixture"]),
        ):
            self.assertEqual(check(cx), [])
            which.assert_called_once_with("codex")
            check_local.assert_called_once_with(cx.executor_model)
        for role in roles:
            with patch.dict("os.environ", roles | {role: "agy_cli/default"}):
                with self.assertRaisesRegex(RuntimeError, role):
                    make_adapter("novel_prose", None, "cx")

    def test_call_cap_and_zero_call_baseline(self):
        proposer = Mock()
        proposer.call.return_value = SimpleNamespace(text="Revision", channel="agy_cli", cached=False)
        client = LLMClient(proposer, "s01")
        for _ in range(2):
            self.assertEqual(client.complete("Rewrite"), "Revision")
        with self.assertRaises(CallBudgetExceeded):
            client.complete("Rewrite again")
        self.assertEqual(proposer.call.call_count, 2)
        self.assertEqual([entry["status"] for entry in client.log], ["ok"] * 2)
        self.assertEqual(rewrite_scene("Opening.  \n\n\nEnding.")["rewritten_text"], "Opening.\n\nEnding.")
        self.assertEqual(rewrite_scene("Opening.")["llm_calls"], 0)

    def test_memorization_threshold_and_anonymization(self):
        gold = " ".join(["Nora found the envelope in the ferry office and spoke to Max."] * 55)
        fresh = " ".join(["A traveler waited on the other side of the harbor until midnight."] * 55)
        self.assertTrue(compare_draft(gold, gold)["flagged"])
        self.assertFalse(compare_draft(fresh, gold)["flagged"])
        self.assertEqual(replace_names("Nora and Noralee", {"Nora": "Alias"}), "Alias and Noralee")
        excerpt = {"excerpt_id": "one", "book_id": "book", "genre": "fiction",
                   "era": "modern", "word_count": 700, "dialogue_ratio": 0.1}
        info = {"pov": "third", "tense": "past", "tone": "quiet", "character_notes": "Nora waits.",
                "outline": ["Nora opens the envelope."], "proper_nouns": ["Nora", "Max"]}
        outliner, drafter = Mock(), Mock()
        outliner.call.return_value = SimpleNamespace(text=json.dumps(info))
        drafter.call.side_effect = [SimpleNamespace(text=gold), SimpleNamespace(text=fresh)]
        with patch("scripts.build_benchmark.extract", return_value=(gold, "Nora arrives.", "Max leaves.")):
            scene = build_scene("dev", excerpt, {}, outliner, drafter)
        self.assertTrue(scene["anti_memorization"]["initial"]["flagged"])
        self.assertFalse(scene["anti_memorization"]["final"]["flagged"])
        prompt = drafter.call.call_args.args[0]
        self.assertIn("Norvella1Alias arrives", prompt)
        self.assertNotIn("Nora", prompt)

    def test_gate_bounds_and_feedback_input_when_swapping(self):
        text = "word " * 600
        scene = {"ai_draft": text, "metadata": {"era": "modern"}, "outline": ["Wait."]}
        self.assertTrue(constraints(scene, {"rewritten_text": text, "llm_calls": 4, "local_cpu_seconds": 60}))
        judge = Mock()
        fail = evaluate(scene, {"rewritten_text": "short", "llm_calls": 0, "local_cpu_seconds": 1},
                        text, judge, label="sample", seed=0)
        self.assertEqual(fail["gate"], "constraints")
        judge.call.assert_not_called()
        judge.call.return_value = SimpleNamespace(text='{"preference": "A", "margin": 0.1, "dimensions": {"immersion": 0, "specificity": 0, "characterization": 0, "voice": 0, "momentum": 0, "rhythm": 0}, "evidence": []}')
        decision = pairwise(scene, "candidate", "other", judge, "sample",
                            rng=random.Random(0), calibration="Understated dialogue")
        self.assertEqual(decision["score"], 0.5)
        self.assertNotEqual(decision["votes"][0]["candidate_side"], decision["votes"][1]["candidate_side"])
        self.assertIn("Understated dialogue", judge.call.call_args.args[0])
        self.assertIn("primary stylistic standard", judge.call.call_args.args[0])
        self.assertIn("flattened character or narrative voice", judge.call.call_args.args[0])

    def test_cli_baseline_pilot_records_one_dev_pair_and_reuses_evaluation(self):
        adapter = Mock(executor_model="codex_cli/default", judge_model="codex_cli/default",
                       proposer_model="codex_cli/default")
        adapter.substrate.name = "cx"
        task = "dev/fixture"
        adapter.tasks.return_value = [task]
        draft = "A dusty ferry waited near the pier. " * 90
        gold = draft.replace("dusty", "weathered")
        adapter.scene.return_value = {
            "scene_id": "fixture", "ai_draft": draft.strip(), "human_gold": gold.strip(),
            "metadata": {"era": "modern", "genre": "fiction"}, "outline": ["A ferry waits."],
            "context_before": "", "context_after": "",
        }
        judge = Mock()
        judge.model = adapter.judge_model
        judge.call.return_value = SimpleNamespace(text=json.dumps({
            "scores": dict.fromkeys(("immersion", "characterization", "voice", "specificity", "momentum", "rhythm"), 4),
            "evidence": "ferry", "dimension": "specificity", "effect": "Names the vessel."}))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            adapter.spec.runs_root = root / "research"
            adapter.base_harness.return_value = root
            (root / "recipe.json").write_text('{"family": "baseline"}', encoding="utf-8")
            (root / "result.json").write_text(json.dumps(rewrite_scene(draft)), encoding="utf-8")
            adapter.execute_recipe.return_value = root
            argv = ["--bench", "novel_prose", "--substrate", "cx", "--workers", "1",
                    "--rounds", "1", "--baseline-pilot", task]
            with (
                patch("harness2.cli._common.make_adapter", return_value=adapter),
                patch("scripts.evaluate_prose.style_score", return_value={
                    "score": .8, "reference_match": "era-and-genre", "reference_book_ids": ["ref"],
                }),
                patch.object(run_prose, "CodexJudge", return_value=judge) as proposer,
                patch.object(run_prose, "RUNS", root),
                patch.object(run_prose, "SANDBOX", root),
            ):
                self.assertEqual(run_sweep(argv), 0)
                first_calls = judge.call.call_count
                self.assertEqual(first_calls, 4)
                self.assertEqual(run_sweep(argv), 0)
            adapter.execute_recipe.assert_called_once()
            self.assertEqual(adapter.execute_recipe.call_args.args[0], task)
            self.assertEqual(proposer.call_args.args[0], "codex_cli/default")
            self.assertEqual(judge.call.call_count, first_calls)
            self.assertEqual(len((root / "EXPERIMENTS.tsv").read_text().splitlines()), 2)
            paths = list((root / "hitl_queue").glob("*.json"))
            self.assertEqual(len(paths), 1)
            pair = json.loads(paths[0].read_text())
            self.assertEqual((pair["candidate"], pair["comparison"]), (draft.strip(), gold.strip()))
            self.assertFalse(pair["promoted"])
            self.assertFalse(run_prose.research_root(adapter, k=1, seed=None).exists())



class TelegramReviewTests(unittest.TestCase):
    def test_html_is_offline_blind_and_escaped(self):
        data = {"scene_id": "s1", "candidate": "<script>bad()</script>", "comparison": "Other",
                "candidate_id": "SECRET_PROVENANCE", "outline": ["<b>Beat</b>"]}
        pair = public_pair(data, "A")
        html = build_html([pair, pair, pair])
        self.assertIn("<h3>A</h3>", build_html([pair, pair]))
        self.assertIn("&lt;script&gt;bad()", html)
        self.assertIn("&lt;b&gt;Beat", html)
        self.assertNotIn("SECRET_PROVENANCE", html)
        self.assertNotIn("http://", html)
        self.assertNotIn("https://", html)
        self.assertEqual(html.count("<fieldset>"), 3)

    def test_dry_run_votes_and_notes_without_a_token(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            asyncio.run(dry_run(root))
            self.assertTrue((root / "sample.html").is_file())
            calibration = (root / "human_calibration.md").read_text()
            self.assertIn("1/1 comparable", calibration)
            self.assertIn("dialogue understated", calibration)
            votes = [json.loads(row) for row in (root / "human_feedback.jsonl").read_text().splitlines()]
            self.assertEqual(votes[0]["preference"], "candidate")
            self.assertEqual(votes[1]["type"], "note")

    def test_wrong_chat_and_mismatched_reply_target_cannot_vote(self):
        with tempfile.TemporaryDirectory() as directory:
            bot = ReviewBot(Path(directory), 91)
            bot.state["pairs"]["pair"] = {"message_id": 17}
            callback = {"message": {"chat": {"id": 92}, "message_id": 17}, "data": "vote:pair:A"}
            self.assertIsNone(bot.ingest({"update_id": 1, "callback_query": callback}))
            callback["message"] = {"chat": {"id": 91}, "message_id": 18}
            self.assertIsNone(bot.ingest({"update_id": 2, "callback_query": callback}))
            self.assertFalse(bot.log_path.exists())
