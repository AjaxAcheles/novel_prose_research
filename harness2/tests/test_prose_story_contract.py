"""Offline story-v5 gate. Judge responses are fixtures, not model accuracy evidence."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch, Mock

from harness2.benchmarks.novel_prose import workspace
workspace()
from sandbox.edit_policy import select_edits, source_id
from scripts import (evolution, evaluate_prose as ev, prose_reward as reward, story_contract as story,
                     revision_runner as runner, phase3_gate as gate, research_schedule as schedule,
                     writer_providers as providers, prose_checkpoint, candidate_isolation as iso)
from scripts.prose_common import write_json
from scripts.provisional_seed import revision

DRAFT = "Eleanor crossed the river carrying her brother’s letter in her left hand."
BODY = "Eleanor turned back, her brother’s folded letter pressing into her palm."
INPUTS = dict(ai_draft=DRAFT, context_before="Eleanor had never crossed the river.",
              outline=["Eleanor turns back."])


def assessment(inputs, text, changes):
    results = []
    for axis, kind, source in changes:
        fact = inputs[source]
        entry = dict(axis=axis, kind=kind, source=source, source_quote=fact if isinstance(fact, str) else fact[0],
                     draft_quote=inputs["ai_draft"], revision_quote=text, effect="Explicit fixture contrast.")
        if kind == "input_conflict":
            entry["outline_quote"] = inputs["outline"][0]
        results.append(entry)
    return dict(checked=list(story.AXES), draft_quote=inputs["ai_draft"], revision_quote=text, findings=results)


class Judge:
    model = story.JUDGE

    def __init__(self, changes=()):
        self.changes = changes
        self.prompts = []

    def call(self, prompt, _, label):
        self.prompts.append(prompt)
        data = json.loads(prompt.split("\n\n")[-1])
        if "passage" in data:
            text = data["passage"]
            result = dict(evidence=text, dimension="voice", effect="Grounded.",
                          scores=dict.fromkeys(reward.DIMENSIONS, 4 if text == DRAFT else 5))
        else:
            result = assessment(data, data["revision"], self.changes)
        return SimpleNamespace(text=json.dumps(result))


def grade(data, text, judge, **opts):
    return ev.evaluate(data, dict(rewritten_text=text, llm_calls=1, local_cpu_seconds=.2),
                       None, judge, story=True, label="fixture", seed=1, **opts)


class StoryTests(TestCase):
    def test_letter_repair_and_elaboration(self):
        judge = Judge([("action", "repair", "outline"), ("possession", "elaboration", "ai_draft")])
        out = grade(dict(INPUTS, human_gold="HIDDEN", context_after="FUTURE", metadata="SECRET"), BODY, judge)
        self.assertEqual(out["story_audit"]["resolved"], 1)
        self.assertEqual(out["quality_delta"], 1)
        self.assertTrue(out["comparisons"]["draft"]["material_win"])
        self.assertEqual(len(judge.prompts), 5)
        for forbidden in ("HIDDEN", "FUTURE", "SECRET"):
            self.assertNotIn(forbidden, str(judge.prompts))
        self.assertTrue(all("turns back" not in p for p in judge.prompts[1:]))
        self.assertEqual(grade(INPUTS, DRAFT, Judge([("action", "unresolved", "outline")]))["gate"], "fidelity")
        first = {k: INPUTS[k] for k in ("ai_draft", "context_before")}
        self.assertEqual(grade(first, DRAFT, Judge())["gate"], "passed")
        diagnostic = grade(INPUTS, BODY, judge, repair_only=True)
        self.assertEqual((diagnostic["gate"], diagnostic["quality_delta"]), ("repair_only", None))

    def test_harm_is_not_credited(self):
        for axis, original, changed in (
            ("actor", "Mira thanked Leon.", "Leon thanked Mira."),
            ("quantity", "He owed ten crowns.", "He owed six crowns."),
            ("negation", "She did not go.", "She went after all."),
            ("tense", "I had finished eating.", "I am still eating."),
            ("intent", "He planned to leave.", "He left that evening."),
            ("uncertainty", "She suspected a theft.", "She knew of theft."),
            ("possession", "She kept the letter.", "She surrendered the letter."),
            ("relationships", "She recalled her brother.", "She recalled his betrayal."),
            ("chronology", "He ate before leaving.", "He left before eating."),
            ("knowledge", "He wondered who knocked.", "He knew who knocked.")):
            with self.subTest(axis=axis):
                judge = Judge([(axis, "introduced", "ai_draft")])
                out = grade({"ai_draft": original}, changed, judge)
                self.assertEqual((out["gate"], out["quality_delta"], len(judge.prompts)), ("fidelity", None, 1))
        for kind, expected in (("input_conflict", "input_conflict"), ("ambiguous", "fidelity_uncertain")):
            out = grade(dict(INPUTS, context_before="Eleanor had already reached the other shore."), BODY,
                        Judge([("chronology", kind, "context_before")]))
            self.assertEqual((out["gate"], out["comparisons"]), (expected, {}))

    def test_unavailable_sources_and_ungrounded_quotes(self):
        result = assessment(INPUTS, BODY, [("action", "repair", "outline")])
        for patch_data in (dict(checked=[]), dict(draft_quote="not a real quote")):
            with self.assertRaises(ValueError):
                story.validate(result | patch_data, INPUTS, BODY)
        with self.assertRaises(ValueError):
            story.validate(result, {"ai_draft": DRAFT}, BODY)
        with self.assertRaises(ValueError):
            grade(INPUTS, BODY, SimpleNamespace(model="external"))

    def test_version_and_cache(self):
        with TemporaryDirectory() as tmp:
            judge = ev.bind_ratings(Judge(), tmp, story.evaluation_id("frozen"))
            ev.independent(INPUTS, BODY, DRAFT, judge, "v4")
            out = grade(INPUTS, BODY, judge)
            self.assertEqual(len(judge.prompts), 9)
            grade(INPUTS, BODY, judge)
            self.assertEqual(len(judge.prompts), 10)
            ev.bind_ratings(judge, tmp, story.evaluation_id("changed"))
            grade(INPUTS, BODY, judge)
            self.assertEqual(len(judge.prompts), 15)
            self.assertEqual(out["rubric"], reward.STORY_RUBRIC)
            row = dict(judge=out, quality_tier="poor", result={})
            self.assertEqual(reward.cohort_reward([row])["quality"], 1)
            with self.assertRaises(ValueError):
                reward.cohort_reward([row, dict(row, rubric=reward.RUBRIC_VERSION)])
        axes = dict.fromkeys(reward.DIMENSIONS, 0)
        for sign in (1, -1):
            self.assertEqual(reward.independent_result(dict(axes, immersion=sign, rhythm=sign), axes)["decision"], "Tie")

    def test_copy_protocol_and_binding(self):
        draft = "She waited. He arrived. The rain stopped."
        for text, expected in (("She waited.", "exact_echo"), ("She waited!", "formatting"),
                               ("She waited. He arrived.", "cross_span_copy")):
            self.assertEqual(runner.revision_copy(draft, 0, 11, text), expected)
        for reply, expected in (("[P1] Unfinished", "truncation"), ("[P2] Wrong.", "ambiguity"),
                                ("Hello.", "formatting")):
            self.assertEqual(revision.parse(reply, [(0, 11)])[0], expected)
        edit = dict(start=0, end=11, text="She stayed.")
        with self.assertRaises(ValueError):
            select_edits(draft, [edit], policy="revision")
        edit.update(source_id=source_id(draft, 0, 11))
        for suffix in (" Changed.", " He arrived. The rain stopped. Extra words."):
            with self.assertRaises(ValueError):
                iso._verify_splices(draft, dict(text=edit["text"]+suffix, applied=[edit]), 1, edit_policy="revision")
        long = dict(edit, text="She stayed and waited and waited until the evening ended.")
        with self.assertRaises(ValueError):
            iso._verify_splices(draft, dict(text=long["text"]+draft[11:], applied=[long]), 1, edit_policy="revision")

    def test_schedule(self):
        before = dict(schedule.INITIAL)
        plan = schedule.revision_schedule(slots=20, writer_cap=0)
        self.assertEqual(schedule.INITIAL, before)
        self.assertNotIn("narrative-plan", str(plan))
        self.assertEqual(plan["writer_cap"], 0)


class RouteTests(TestCase):
    def test_nested_charges(self):
        for value in (.01, "bad", -1, False, "NaN", None):
            with self.assertRaises(providers.ChargeReported):
                providers.check_cost({"choices": [{"billing": {"amount_billed": value}}]})
        self.assertTrue(providers.check_cost({"usage": {"billing": [{"charge": "0.00"}]}}))
        self.assertFalse(providers.check_cost({"usage": {}}))

    def test_verify_each_call_and_nonstream(self):
        import os
        model = gate.MODEL.split("/", 1)[1]
        route = dict(model_id=model, key_env="NVIDIA_API_KEY", terms=providers.FREE_PAGE,
                     upstream="nvidia", pricing_page_sha256="proof", endpoint="https://example.invalid")
        with patch.dict(os.environ, NVIDIA_API_KEY="fixture"), patch.object(providers,"route_for",return_value=route), \
             patch.object(providers, "verify_lightning", return_value="proof") as verify, \
             patch.object(providers, "build_opener") as opener, TemporaryDirectory() as tmp:
            audit = Path(tmp)/"receipt.json"
            response = opener.return_value.open.return_value.__enter__.return_value
            response.headers = {}
            def complete():
                return providers.external_complete(gate.MODEL, revision.VERSION+"\npassage", purpose="rewrite-dev",
                                                   target_words=12, temperature=.9, audit=audit)
            reply = dict(model=model, choices=[dict(finish_reason="stop", message={"content":"Prose."})])
            response.read.return_value = json.dumps(reply).encode()
            self.assertEqual(complete(), "Prose.")
            self.assertEqual(json.loads(audit.read_text())["cost_status"], "unknown")
            response.read.return_value = json.dumps(dict(reply, usage={"items":[{"charge": ".01"}]})).encode()
            with self.assertRaises(providers.ChargeReported):
                complete()
            verify.return_value = "changed"
            with self.assertRaises(providers.RouteBlocked):
                complete()
            self.assertEqual(verify.call_count, 3)

    def test_unknown_provider(self):
        with self.assertRaises(providers.RouteBlocked):
            providers.route_for("unknown/model", "rewrite-dev", "x")


class RevisionPipeline(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "round-000001"
        self.root.mkdir()
        self.draft = "She realizes she left the book on the counter when she opened the window."
        self.rewrite = "Opening the window, she realizes that the book stayed behind on the counter."
        self.tasks = ["dev/weak", "dev/control", "dev/abstain"]
        scenes = {t: dict(ai_draft=self.draft if i < 2 else "He ran.", control=i != 0, unavailable=i != 0,
                          book="private", body="GOLD", context_before="Past.", metadata="PRIVATE",
                          context_after="FUTURE", tier="strong" if i else "poor") for i, t in enumerate(self.tasks)}
        self.a = SimpleNamespace(rewrite_research=True, _scenes=scenes, exploration={"dev/weak"},
            catalog=lambda: dict.fromkeys(self.tasks, "frozen"), input_options={}, memory_digest="frozen",
            judge_model=story.JUDGE, story_judge=Judge())
        self.spec = dict(family="prompt", planned_llm_calls=1)
        self.snapshot = dict(evaluation_identity=story.evaluation_id(self.a.catalog()), calibration="")
        self.seed = Path(prose_checkpoint.ensure_checkpoint({}, self.root, evolution.tree_files,
                         evolution.specialists._fingerprint, reward.RUBRIC_VERSION)["candidate"])

    def setup_gate(self):
        requests = gate.approved_requests(self.a, self.tasks, revision=True)
        self.assertEqual(set(requests), {"dev/weak"})
        self.a.phase3_gate = gate.Gate(requests, self.tasks, revision=True, allowance=1)

    def test_projection_combinations_and_selection(self):
        prompts = set()
        for context in (True, False):
            for outline in ("Keep the book.", None):
                self.a.input_options["dev/weak"] = dict(context=context, supplied_outline=outline)
                self.setup_gate()
                inputs = runner.inputs_for(self.a, self.tasks[0])
                self.assertEqual(story.projection(inputs), inputs)
                proposal = runner.proposal(self.a, self.tasks, [])
                prompt = next(iter(self.a.phase3_gate.requests["dev/weak"].values()))[0]
                prompts.add(prompt)
                for text in (proposal, prompt):
                    self.assertEqual("Past." in text, context)
                    self.assertEqual("Keep the book." in text, bool(outline))
                    for marker in ("FUTURE", "PRIVATE", "GOLD", "dev/"):
                        self.assertNotIn(marker, text)
        self.assertEqual(len(prompts), 4)
        draft = self.draft + " He ran."*130
        self.assertFalse(revision.request(draft)[0])
        self.assertTrue(revision.request(draft, selection="low-coverage")[0])
        with self.assertRaises(ValueError):
            self.a.phase3_gate.complete("dev/weak", prompt+"!", "", {}, None, 1)

    def test_worker_bridge_and_controls(self):
        try:
            iso.probe_isolation()
        except RuntimeError:
            self.skipTest("Requires host Bubblewrap")
        self.a.input_options["dev/weak"] = dict(context=True, supplied_outline=["Keep the book."])
        self.setup_gate()
        def run():
            return evolution.evaluate_tasks(self.a, self.root, "trial", self.seed, self.spec, self.tasks,
                        self.snapshot, None, gold=False, timeout=20)
        with patch.object(providers, "external_complete", return_value="[P1] "+self.rewrite) as writer, \
                patch("scripts.wqrm_shadow.SHADOW.score", return_value={"status":"unavailable"}):
            weak, blocked, abstain = run()
            self.assertEqual(weak["result"]["rewritten_text"], self.rewrite, weak["result"].get("runtime_error"))
            self.assertEqual(weak["result"]["outcome"], "rewrite")
            self.assertEqual(weak["judge"]["gate"], "passed")
            self.assertEqual(blocked["judge"]["gate"], "control_unavailable")
            self.assertEqual(abstain["result"]["outcome"], "local_abstention")
            self.assertEqual(weak["wqrm_shadow"]["status"], "unavailable")
            self.assertIn("Keep the book.", writer.call_args.args[1])
            run()
            self.assertEqual(writer.call_count, 1)
            self.a.memory_digest = "changed"
            with self.assertRaisesRegex(ValueError, "Changed revision trial"):
                run()

    def test_per_scene_screen_and_paired_support(self):
        self.setup_gate()
        tiny = self.draft.replace("book", "books")
        def result(text):
            return dict(rewritten_text=text, outcome="rewrite", trial_id="test", llm_calls=1,
                        local_cpu_seconds=0, retained_edit=evolution._edit_ratio(self.draft, text))
        self.a._scenes["dev/b"] = dict(self.a._scenes["dev/weak"])
        self.a.exploration.add("dev/b")
        def grade(spec, tasks, outputs, key):
            with patch.object(evolution,"_run_result",side_effect=outputs), patch("scripts.wqrm_shadow.observe"):
                return evolution.evaluate_tasks(self.a, self.root, key, self.seed, spec, tasks, self.snapshot,
                                                None, gold=False, timeout=20)
        weak, other = grade(self.spec, ["dev/weak","dev/b"], [result(tiny),result(self.rewrite)], "edit")
        self.assertEqual((weak["judge"]["gate"], other["judge"]["gate"]), ("skipped", "passed"))
        paired, = grade(dict(self.spec,support_role="fidelity-checker"), ["dev/weak"],
                        [result(tiny),result(self.rewrite)], "checker")
        self.assertEqual(paired["support_comparison"]["paired_delta"], 0)
