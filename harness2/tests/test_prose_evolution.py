"""Regression and kernel-isolation checks for the code-evolution protocol."""
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from harness2.benchmarks.novel_prose import workspace

workspace()
from scripts import evolution, run_prose  # noqa: E402
from scripts.candidate_isolation import CodexJudge, _codex_options, execute_candidate, probe_isolation  # noqa: E402
from scripts.evaluate_prose import constraints  # noqa: E402


def make_row(task, key, *, score=.9, gate="passed", ratio=.05):
    match = {"score": 1, "decision": "candidate"}
    judge = {"gate": gate, "composite": score, "comparisons": {"draft": match, "champion": match}}
    return {"task": task, "candidate": key, "result": {"rewritten_text": "altered", "llm_calls": 0,
            "local_cpu_seconds": .01}, "judge": judge, "edit_ratio": ratio}


class CodeEvolutionTests(TestCase):
    def test_mini_dev_noop_short_circuits_all_judging(self):
        adapter = Mock(judge_model="codex_cli/default")
        adapter.scene.return_value = {"ai_draft": "The   ferry left."}
        tasks = [f"dev/scene-{i}" for i in range(6)]
        rewrites = ["The ferry left.\n"] * 4 + ["A ferry sailed into the thick morning fog."] * 2
        results = [{"rewritten_text": text, "llm_calls": 0, "local_cpu_seconds": .01} for text in rewrites]
        with tempfile.TemporaryDirectory() as tmp, patch.object(evolution, "_run_result", side_effect=results) as run:
            with patch.object(evolution, "CodexJudge") as judge, patch.object(evolution, "evaluate") as evaluate:
                rows = evolution.evaluate_tasks(adapter, Path(tmp), "algorithmic-1", Path(tmp), {}, tasks,
                                                {"calibration": ""}, None, gold=False, timeout=10, screen_noop=True)
            self.assertEqual(run.call_count, 6)
            judge.assert_not_called()
            evaluate.assert_not_called()
            self.assertEqual([r["judge"]["gate"] for r in rows], ["skipped"] * 4 + ["constraints"] * 2)
            self.assertTrue(evolution.metrics(rows)["noop"])
            self.assertEqual(len(list(Path(tmp).glob("algorithmic-1/evaluations/dev/*.json"))), 6)

    def test_research_network_is_enabled_only_for_editable_candidates(self):
        for edit in (True, False):
            options = _codex_options("gpt-6.2-sol", edit=edit)
            self.assertEqual(options[options.index("--model") + 1], "gpt-6.2-sol")
            self.assertIn('model_reasoning_effort="medium"', options)
            self.assertIn('web_search="live"' if edit else 'web_search="disabled"', options)
            self.assertIn(f"permissions.evolution.network.enabled={str(edit).lower()}", options)

    def test_each_uncached_codex_vote_has_its_own_empty_workspace(self):
        seen = []

        def isolated(model, prompt, *, candidate, sources, audit, edit, timeout):
            self.assertEqual(list(candidate.iterdir()), [])
            self.assertEqual(sources, {})
            self.assertFalse(edit)
            self.assertNotIn(candidate, audit.parents)
            seen.append(candidate)
            audit.write_text(json.dumps({"returncode": 0, "answer": "blind reply"}))
            return "blind reply"

        with tempfile.TemporaryDirectory() as tmp:
            judge = CodexJudge("codex_cli/default", audit=Path(tmp))
            with patch("scripts.candidate_isolation.codex_isolated", side_effect=isolated) as call:
                self.assertEqual(judge.call("A and B", None, "first").text, "blind reply")
                self.assertEqual(judge.call("B and A", None, "swapped").text, "blind reply")
                self.assertEqual(judge.call("A and B", None, "first").text, "blind reply")
                self.assertEqual(call.call_count, 2)
            self.assertEqual(len(set(seen)), 2)
            self.assertTrue(all(not p.exists() for p in seen))

    def test_relative_length_gate(self):
        scene = {"ai_draft": "word " * 1490}
        result = {"rewritten_text": "word " * 1590, "llm_calls": 1, "local_cpu_seconds": .1}
        self.assertEqual(constraints(scene, result), [])
        self.assertIn("Expected", constraints(scene, {**result, "rewritten_text": "word " * 2000})[0])
        self.assertIn("2500", constraints({"ai_draft": "word " * 2300},
                                        {**result, "rewritten_text": "word " * 2501})[0])

    def test_penalty_and_noop_selection_disqualify_unchanged_candidates(self):
        self.assertEqual(evolution._edit_ratio("a   scene", "a scene"), 0)
        noop = evolution.metrics([make_row("dev/a", "one", ratio=0)] * 11
                                 + [make_row("dev/a", "one")] * 9)
        stronger = evolution.metrics([make_row("dev/a", "two", score=.99)] * 18
                                      + [make_row("dev/a", "two", gate="constraints")] * 2)
        self.assertTrue(noop["noop"])
        self.assertAlmostEqual(stronger["composite"], (.99 * 18 - .25 * 2) / 20)
        trials = [{"metrics": noop, "key": "one"}, {"metrics": stronger, "key": "two"}]
        self.assertEqual(evolution.choose(trials, threshold=.85)["key"], "two")
        self.assertIsNone(evolution.choose(trials, threshold=.95))

    def test_candidate_subprocess_hides_host_files_and_enforces_call_cap(self):
        try:
            probe_isolation()
        except RuntimeError as exc:
            self.skipTest(str(exc))
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            candidate = root / "candidate"
            candidate.mkdir()
            outside = root / "private.txt"
            outside.write_text("synthetic host-only data")
            program = candidate / "pipeline.py"
            program.write_text(
                "from pathlib import Path\n"
                "def rewrite_scene(ai_draft, llm_client=None):\n"
                f"    assert not Path({str(outside)!r}).exists()\n"
                "    assert not Path('/reference_pool').exists()\n"
                "    try:\n"
                "        Path(__file__).write_text('tampered')\n"
                "    except OSError:\n"
                "        pass\n"
                "    else:\n"
                "        raise RuntimeError('candidate unexpectedly writable')\n"
                "    return {'rewritten_text': llm_client.complete(ai_draft)}\n"
            )
            complete = Mock(return_value="rewrite")
            result = execute_candidate(candidate, {"ai_draft": "draft"}, budget=1, complete=complete)
            self.assertEqual(result["rewritten_text"], "rewrite", result)
            complete.assert_called_once_with("draft", "", 1)
            program.write_text(program.read_text().replace(
                "return {'rewritten_text': llm_client.complete(ai_draft)}",
                "llm_client.complete(ai_draft)\n    return {'rewritten_text': llm_client.complete(ai_draft)}",
            ))
            result = execute_candidate(candidate, {"ai_draft": "draft"}, budget=1, complete=complete)
            self.assertTrue(result["budget_exceeded"])
            self.assertEqual(result["llm_calls"], 1)
            self.assertEqual(complete.call_count, 2)

    def test_prompt_budget_and_single_call_efficiency_reward(self):
        from scripts.prose_reward import cohort_reward
        raw = {"hypothesis": "Context", "expected_mechanism": "Local rewrite", "metadata_used": ["context_before"],
               "family": "prompt", "planned_llm_calls": 2}
        self.assertEqual(evolution._proposal_spec(json.dumps(raw), "prompt")["planned_llm_calls"], 2)
        with self.assertRaisesRegex(ValueError, "outside the family budget"):
            evolution._proposal_spec(json.dumps(raw | {"planned_llm_calls": 3}), "prompt")
        def result(calls):
            return {"quality_tier": "poor", "judge": {"gate": "passed", "comparisons": {"draft": {"delta": .6}}},
                    "result": {"llm_calls": calls}}
        self.assertAlmostEqual(cohort_reward([result(1)])["ranking_score"] - cohort_reward([result(2)])["ranking_score"], .15)

    def test_isolated_span_editor_reports_selection_and_refuses_missing_counts(self):
        try:
            probe_isolation()
        except RuntimeError as exc:
            self.skipTest(str(exc))
        draft = "She was aware of rain hitting the roof. He waited outside the door."
        with tempfile.TemporaryDirectory() as td:
            candidate = Path(td)
            (candidate / "edit_policy.py").write_bytes((evolution.SANDBOX / "edit_policy.py").read_bytes())
            program = candidate / "pipeline.py"
            program.write_text(
                "from .edit_policy import select_edits\n"
                "def rewrite_scene(ai_draft, llm_client=None):\n"
                "    end = ai_draft.index('.') + 1\n"
                "    return select_edits(ai_draft, [\n"
                "        dict(start=0, end=end, text='Rain drummed on the roof.', weakness=.8, gain=.6, risk=.1),\n"
                "        dict(start=end+1, end=len(ai_draft), text='He never waited outside the door.',\n"
                "             weakness=.8, gain=.9, risk=.1)], policy='legacy')\n"
            )
            result = execute_candidate(candidate, {"ai_draft": draft}, budget=0, complete=None, require_edits=True)
            self.assertFalse(result["runtime_error"], result)
            self.assertEqual(result["rewritten_text"], "Rain drummed on the roof. He waited outside the door.")
            self.assertEqual(result["llm_calls"], 0)
            self.assertEqual(result["edit_stats"], {"generated": 2, "accepted": 1, "rejected": {"polarity": 1}})
            program.write_text("def rewrite_scene(ai_draft, llm_client=None):\n    return {'rewritten_text': ai_draft}\n")
            result = execute_candidate(candidate, {"ai_draft": draft}, budget=0, complete=None, require_edits=True)
            self.assertIn("edit_stats", result["runtime_error"])

    def test_local_model_pool_is_randomized_and_stable_for_a_scene(self):
        from scripts.local_rewriter import model_names, select_model, check_model, complete
        pool = "ollama/first,ollama/second,ollama/third"
        self.assertEqual(model_names(pool), ["first", "second", "third"])
        selected = [select_model(pool, f"dev/{i}") for i in range(60)]
        self.assertEqual(set(selected), {"ollama/first", "ollama/second", "ollama/third"})
        self.assertEqual(selected, [select_model(pool, f"dev/{i}") for i in range(60)])
        with patch("scripts.local_rewriter._request", return_value={"models": [{"name": n} for n in model_names(pool)]}):
            check_model(pool)
        with tempfile.TemporaryDirectory() as td, patch("scripts.local_rewriter._request", return_value={
                "message": {"content": "Rewritten"}, "done_reason": "stop", "eval_count": 9}) as request:
            audit = Path(td) / "audit.json"
            self.assertEqual(complete(selected[0], "Draft", system="Keep meaning", audit=audit), "Rewritten")
            self.assertEqual(request.call_args.args[0], "/api/chat")
            self.assertEqual(request.call_args.args[1]["model"], selected[0].split("/", 1)[1])
            self.assertEqual(json.loads(audit.read_text())["eval_count"], 9)

    def test_mistral_heretic_uses_explicit_generation_stop_sequences(self):
        from scripts.local_rewriter import complete
        model = "ollama/R4C3R/mistral-7b-instruct-v0.3-heretic:q4_k_m"
        with tempfile.TemporaryDirectory() as td, patch("scripts.local_rewriter._request", return_value={
                "message": {"content": "Rewritten"}, "done_reason": "stop"}) as request:
            self.assertEqual(complete(model, "Rewrite", audit=Path(td) / "audit.json"), "Rewritten")
            self.assertIn("<|im_end|>", request.call_args.args[1]["options"]["stop"])

    def test_rewrite_bridge_uses_only_ollama(self):
        adapter = Mock(executor_model="ollama/test")
        adapter.inputs.return_value = {"ai_draft": "Draft"}
        spec = {"family": "prompt", "planned_llm_calls": 1}
        def run(candidate, scene, *, budget, complete, require_edits=False):
            self.assertEqual(budget, 1)
            return {"rewritten_text": complete("Rewrite", "Preserve story", 1), "llm_calls": 1,
                    "runtime_error": ""}
        with tempfile.TemporaryDirectory() as td, patch.object(evolution, "execute_candidate", side_effect=run), \
                patch.object(evolution, "local_complete", return_value="Revised") as local, \
                patch.object(evolution, "codex_isolated") as cloud:
            root = Path(td)
            result = evolution._run_result(adapter, root, spec, "dev/scene", root / "result.json", 30)
            self.assertEqual(result["rewritten_text"], "Revised")
            local.assert_called_once_with("ollama/test", "Rewrite", system="Preserve story",
                                          audit=root / "call-1.json", timeout=30)
            cloud.assert_not_called()

    def test_offline_families_enforce_zero_hosted_calls_and_real_model_artifacts(self):
        for family in ("algorithmic", "classifier", "local-model"):
            raw = {"hypothesis": "Local edit", "expected_mechanism": "Offline inference",
                   "metadata_used": [], "planned_llm_calls": 0, "family": family}
            self.assertEqual(evolution._proposal_spec(json.dumps(raw), family)["planned_llm_calls"], 0)
            with self.assertRaisesRegex(ValueError, "outside the family budget"):
                evolution._proposal_spec(json.dumps(raw | {"planned_llm_calls": 1}), family)
        with tempfile.TemporaryDirectory() as td:
            candidate = Path(td)
            artifacts = candidate / "artifacts"
            artifacts.mkdir()
            with self.assertRaisesRegex(ValueError, "model_evidence"):
                evolution._model_evidence(candidate, "classifier")
            report = {"architecture": "logistic regression", "training_data": "reference disjoint books",
                      "validation_method": "held-out books", "validation_result": "accuracy 0.8",
                      "weights": ["artifacts/weights.json"]}
            (artifacts / "model_evidence.json").write_text(json.dumps(report))
            (candidate / "train.py").write_text("# training code")
            with self.assertRaisesRegex(ValueError, "weight file"):
                evolution._model_evidence(candidate, "classifier")
            (artifacts / "weights.json").write_text("[0.3, -0.1]")
            self.assertEqual(evolution._model_evidence(candidate, "classifier"), report)
            nested = artifacts / "weights"
            nested.mkdir()
            (nested / "ranker.json").write_text("[0.4]")
            report["weights"] = ["weights.json", "weights/ranker.json"]
            (artifacts / "model_evidence.json").write_text(json.dumps(report))
            self.assertEqual(evolution._model_evidence(candidate, "classifier"), report)
            for invalid in ("../train.py", str(candidate / "train.py"), "model_evidence.json"):
                report["weights"] = [invalid]
                (artifacts / "model_evidence.json").write_text(json.dumps(report))
                with self.assertRaises(ValueError):
                    evolution._model_evidence(candidate, "classifier")

    def test_offline_self_check_rejects_insubstantial_edits_and_five_of_six_advances(self):
        sample = {"draft_excerpt": "The ferry left the empty port.", "genre": "fiction", "era": "modern"}
        with patch.object(evolution, "execute_candidate", return_value={"runtime_error": "", "budget_exceeded": False,
                              "rewritten_text": sample["draft_excerpt"]}):
            with self.assertRaisesRegex(ValueError, "no changes"):
                evolution._offline_self_check(Path("candidate"), [sample])
        with patch.object(evolution, "execute_candidate", return_value={"runtime_error": "", "budget_exceeded": False,
                              "rewritten_text": "The ferry sailed from the deserted port."}) as execute:
            self.assertGreater(evolution._offline_self_check(Path("candidate"), [sample])["mean_edit_ratio"], .04)
            self.assertEqual(execute.call_args.kwargs["budget"], 0)
        rows = [make_row("dev/scene", "classifier-1")] * 5 + [make_row("dev/scene", "classifier-1", gate="fidelity")]
        trial = {"metrics": evolution.metrics(rows)}
        self.assertIs(evolution.choose([trial], threshold=evolution.MINI_RATE, beats_baseline=True), trial)
        self.assertIsNone(evolution.choose([trial], threshold=evolution.PARENT_RATE))

    def test_funnel_and_research_log(self):
        adapter = Mock(proposer_model="codex_cli/default", judge_model="codex_cli/default", executor_model="ollama/test")
        dev = [f"dev/{book}-{i}" for book, count in (("one", 7), ("two", 7), ("three", 6))
               for i in range(count)]
        heldout = [f"test/four-{i}" for i in range(8)]
        adapter.scene.side_effect = lambda task: {
            "ai_draft": 'A sentence. “Dialogue stays punctuated,” she said.',
            "metadata": {"book_id": task.split("/")[1].split("-")[0], "genre": "fiction", "era": "modern"},
        }
        visited = []

        def evaluate_stub(_adapter, root, key, candidate, spec, tasks, snapshot, champion, *, gold, timeout,
                          screen_noop=False):
            self.assertEqual(screen_noop, not gold and key != "checkpoint-baseline")
            visited.append((key, len(tasks), tasks[0].split("/")[0], gold))
            return [make_row(task, key, ratio=0 if key.endswith("02") else .07,
                             score=.92 if key.endswith("05") else .75) for task in tasks]

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            adapter.spec.runs_root = root / "research"
            from scripts import prose_experience
            citation = {"id": "a"*20, "family": "hybrid", "observation": {"gate": "failed"}}
            lesson = prose_experience._lesson("Structured writer requests contain many passages",
                "Validate the 16 unique target-ID limit before dispatch.", [citation["id"]], "hurt",
                component="writer transport")
            other = prose_experience._lesson("A scene needs a different approach",
                "Probe the whole scene.", ["b"*20], "helped", component="craft")
            prose_experience._store_record(adapter.spec.runs_root,
                prose_experience._record(root / "prior-round",
                    [citation, dict(citation, id="b"*20, family="full-scene")], [lesson, other], kind="fixture"))
            live = root / "live"
            live.mkdir()
            (live / "RESEARCH_LOG.md").write_text("# Research\n")
            (live / "pipeline.py").write_text("# prior\n")
            (live / "EXPERIMENTS.tsv").write_text("history\n")
            def proposal(round_root, key, family, seed, *context, **kwargs):
                self.assertIn("Phase 1 source-bound reconstruction", (seed / "pipeline.py").read_text())
                self.assertTrue((seed / "craft.py").is_file())
                self.assertTrue((seed / "mechanics.py").is_file())
                self.assertIn(kwargs["dimension"], ("INV", "DOM"))
                self.assertIn(evolution.FRESH_NARRATIVE_EXPERIMENTS.get(family, evolution.CRAFT_TASKS[family]), context[-1])
                self.assertIn("16 unique", json.dumps(context[1]))
                self.assertNotIn("source", context[1][0])
                self.assertNotIn("CONTROL_SENTINEL", json.dumps(context[1]))
                self.assertNotIn("test/secret", json.dumps(context[1]))
                snapshot = json.loads((round_root / "snapshot.json").read_text())
                self.assertEqual(context[1], snapshot["experience_by_family"][family])
                if family in ("hybrid", "full-scene"):
                    self.assertEqual(context[1][0]["cue"], (lesson if family == "hybrid" else other)["cue"])
                location = round_root / key / "sandbox_candidate"
                location.mkdir(parents=True)
                (location / "pipeline.py").write_text(f"# candidate: {family}\n")
                (location.parent / "pipeline.diff").write_text("--- parent\n+++ candidate\n-old\n+new\n")
                return location, {"hypothesis": "Use a specific strategy", "family": family,
                                  "planned_llm_calls": int(family == "prompt"),
                                  "metadata_used": [], "expected_mechanism": "Improved prose"}
            args = SimpleNamespace(k=1, seed=None, workers=1, proposer_timeout=45, mini_dev_only=False)
            log, queue = Mock(), Mock()
            with (
                patch.object(evolution, "SANDBOX", live),
                patch.object(evolution, "reference_material", return_value=({}, [])),
                patch.object(evolution, "propose", side_effect=proposal),
                patch.object(evolution, "evaluate_tasks", side_effect=evaluate_stub),
                patch("scripts.prose_calibration.promotion_allowed", return_value=True),
                patch("scripts.prose_experience.prepare_reflection", return_value={"id":"test-reflection","status":"complete"}),
                patch.object(evolution, "compose_once", return_value=None) as compose,
            ):
                state = evolution.run_round(adapter, args, dev, heldout, root / "round",
                                            {"feedback":[{"development_example":{"after":"CONTROL_SENTINEL"},
                                                          "diagnostics":[{"scene":"test/secret"}]}]}, "parallel",
                                            log_rows=log, queue_review=queue)
            keys = [f"cycle-0001-proposal-{i:02d}" for i in range(1,6)]
            compose.assert_called_once()
            self.assertEqual(visited, [("checkpoint-baseline", 6, "dev", False)] + [(key, 6, "dev", False) for key in keys] +
                [(keys[4], 20, "dev", True), (keys[0], 20, "dev", True), (keys[4], 8, "test", True)])
            self.assertEqual(state["champion"]["spec"]["family"], "full-scene")
            self.assertEqual((live / "pipeline.py").read_text(), "# candidate: full-scene\n")
            self.assertEqual((live / "EXPERIMENTS.tsv").read_text(), "history\n")
            notes = (live / "RESEARCH_LOG.md").read_text()
            self.assertIn("Use a specific strategy", notes)
            self.assertIn('"added": 1', notes)
            self.assertIn('"held_out"', notes)
            self.assertIn("**decision** \"noop\"", notes)
            self.assertTrue(queue.call_args.kwargs["include_gold"])

    def test_registered_runner_checkpoints_and_refuses_changed_frozen_scene(self):
        adapter = Mock(executor_model="ollama/test", proposer_model="codex_cli/default", judge_model="codex_cli/default")
        adapter.substrate.name = "cx"
        adapter.tasks.return_value = ["test/held"]
        adapter.scene.return_value = {"ai_draft": "original"}
        args = SimpleNamespace(split="dev", rounds=1, interval_seconds=0, k=1, seed=0, workers=1,
                               continuous=False, mini_dev_only=False)
        with tempfile.TemporaryDirectory() as td:
            adapter.spec.runs_root = Path(td)
            with (
                patch.object(run_prose, "probe_isolation"),
                patch("scripts.prose_calibration.prepare_verification"),
                patch("scripts.prose_calibration.refresh_verification", return_value={"passed":False}),
                patch.object(evolution, "run_round", side_effect=lambda *p, **kw: p[5]) as run,
            ):
                for _ in range(2):
                    run_prose.run_research(adapter, args, ["parallel", "sequential"], ["dev/one"])
                adapter.scene.return_value = {"ai_draft": "altered"}
                with self.assertRaisesRegex(ValueError, "Frozen scenes or task selection changed"):
                    run_prose.run_research(adapter, args, ["parallel", "sequential"], ["dev/one"])
            self.assertEqual([call.args[6] for call in run.call_args_list], ["parallel", "sequential"])


class WriterReliabilityTests(TestCase):
    def test_structured_limit_and_diagnostic(self):
        from scripts.local_rewriter import validate_request
        prompt = " ".join(f"[P{i}]text[/P{i}]" for i in range(1, 17))
        self.assertEqual(len(validate_request(prompt, response_format="structured")[2]), 16)
        with self.assertRaisesRegex(ValueError, "maximum 16"):
            validate_request(prompt + " [P17]text[/P17]", response_format="structured")
        rows = [{"task": "dev/example", "judge": {"gate": "constraints", "errors": ["Expected 5 words"]},
                 "result": {"runtime_error": "Local Ollama HTTP 503"}}]
        self.assertEqual(evolution.failures(rows)[0]["detail"], "Local Ollama HTTP 503")

    def test_http_status_and_timeout_are_preserved_without_response_body(self):
        from urllib.error import HTTPError, URLError
        from scripts.local_rewriter import _request, WriterRequestError
        for error, expected in [(HTTPError("http://localhost", 503, "private body", {}, None), "http_error"),
                                (URLError(TimeoutError()), "timeout"),
                                (URLError(ConnectionRefusedError(111, "private text")), "connection_error")]:
            with patch("scripts.local_rewriter.build_opener") as opener:
                opener.return_value.open.side_effect = error
                with self.assertRaises(WriterRequestError) as caught:
                    _request("/api/chat", {}, timeout=1)
                self.assertEqual(caught.exception.kind, expected)
                self.assertNotIn("private", str(caught.exception))
