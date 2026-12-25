from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from types import SimpleNamespace

from harness2.benchmarks.novel_prose import workspace
workspace()
from scripts import evolution, research_schedule as schedule
from scripts.prose_reward import RUBRIC_VERSION
from scripts import reconstruction_pilot as pilot


class TestSchedule(TestCase):
    def test_opening_round_explores_each_original_branch(self):
        self.assertEqual([slot['family'] for slot in schedule.reserve({}, 5)],
                         ['local-model', 'hybrid', 'hybrid', 'hybrid', 'full-scene'])

    def test_initial_schedule_and_resume(self):
        state = {}
        all_slots = []
        for count in (5, 1, 5, 1, 5, 5):
            slots = schedule.reserve(state, count)
            self.assertEqual(slots, schedule.reserve(state, count))
            all_slots.extend(slots)
            trials = [{"stage": "proposal-rejected", "metrics": {}} for _ in slots]
            schedule.record(state, slots, trials, verified=False)
        self.assertEqual(len(all_slots), 20)
        self.assertEqual(Counter(r["approach"] for r in all_slots), schedule.INITIAL)
        self.assertEqual(len({r["id"] for r in all_slots}), 20)
        self.assertEqual(state["research_schedule"]["cycle"], 1)
        self.assertEqual(state["research_schedule"]["counts"], schedule.INITIAL)

    def produced(self, family, delta, *, budget=1, skipped=False, role=None):
        tasks = ["dev/a__01", "dev/b__01", "dev/c__01"]
        draft = "One two three four five six seven eight nine ten."
        adapter = SimpleNamespace(
            judge_model="codex_cli/fixture",
            scene=lambda task: dict(ai_draft=draft, quality_tier="strong" if task == tasks[-1] else "poor"),
            inputs=lambda task: {"ai_draft": draft}, executor_model="ollama/fixture")
        spec = dict(family=family, planned_llm_calls=budget, support_role=role)
        def execute(*args, **kwargs):
            return dict(llm_calls=1, rewritten_text=draft.replace("One", "First"),
                        local_cpu_seconds=0, attribution={"calls": [{"source_span": [0, 15]}]})
        def evaluate(scene, *args, **kwargs):
            value = 0 if scene["quality_tier"] == "strong" else delta
            return dict(gate="passed", rubric=RUBRIC_VERSION, quality_delta=value,
                        comparisons={"draft": {"material_win": bool(value)}})
        with TemporaryDirectory() as temp, patch.object(evolution, "execute_candidate", execute), \
                patch.object(evolution, "audit_corpus", return_value={"passed": True}), \
                patch.object(evolution, "evaluate", evaluate), patch("scripts.wqrm_shadow.observe"), \
                patch.object(evolution, "tree_files", return_value={}):
            root = Path(temp)
            candidate = root / "candidate"
            candidate.mkdir()
            (candidate / "pipeline.py").write_text("")
            snapshot = dict(writers=dict.fromkeys(tasks, "ollama/fixture"),
                            calibration="", evaluation_identity="fixture")
            rows = evolution.evaluate_tasks(adapter, root, family, candidate, spec, tasks, snapshot,
                                            None, gold=False, timeout=10)
        if skipped:
            rows[-1]["judge"].update(gate="skipped", quality_delta=None)
        return {"stage": "mini-dev", "rows": rows, "metrics": {"diversity_passed": True}}

    def test_real_row_keys(self):
        def score(trial):
            state = {}
            schedule.record(state, [dict(id="x", approach="routing")], [trial], verified=False)
            return state["research_schedule"]["completed"][0]
        a = score(self.produced("hybrid", .5))
        b = score(self.produced("full-scene", 0))
        self.assertTrue(a["safe"] and b["safe"])
        original = a["scores"][0]
        key = schedule.match_key(original)
        self.assertIsNotNone(key)
        self.assertEqual(key, schedule.match_key(b["scores"][0]))
        self.assertEqual(original["scope"], "passage")
        for field in ("scope", "writer", "sampling", "judge", "rubric", "allowed_inputs",
                      "task_kind", "input_digest", "budget", "method_family", "role"):
            self.assertIsNone(schedule.match_key(dict(original, **{field: None})))
        for changes in (dict(budget=2), dict(task_kind="generation"), dict(scope="scene"),
                        dict(allowed_inputs=["ai_draft", "outline"]),
                        dict(sampling=dict(original["sampling"], temperature=[.9]))):
            self.assertNotEqual(key, schedule.match_key(dict(original, **changes)))
        warm = dict(original, sampling=dict(original["sampling"], temperature=[.9]))
        self.assertEqual(schedule.match_key(original, varying="temperature"),
                         schedule.match_key(warm, varying="temperature"))
        self.assertNotEqual(schedule.match_key(original, varying="temperature"),
                            schedule.match_key(dict(warm, method_family="prompt"), varying="temperature"))
        with self.assertRaises(ValueError):
            schedule.record({}, [], [], verified=True, varying="temperature")
        self.assertFalse(score(self.produced("hybrid", .5, skipped=True))["safe"])
        for role in schedule.SUPPORT:
            supported = score(self.produced("hybrid", .5, role=role))["scores"][0]
            self.assertEqual(supported["paired_delta"], 0)
            self.assertNotEqual(key, schedule.match_key(supported))

    def test_staged_failure_skips_control_in_producer(self):
        adapter = SimpleNamespace(judge_model="codex_cli/fixture",
            scene=lambda task: dict(ai_draft="One two three four five.", quality_tier=(
                "strong" if task == "dev/control" else "poor")))
        tasks = [f"dev/weak{i}" for i in range(5)] + ["dev/control"]
        results = [dict(rewritten_text="A two three four five." if i == 0 else "One two three four five.",
                        llm_calls=0, local_cpu_seconds=0, call_budget=0, allowed_inputs=["ai_draft"],
                        input_digest="fixture") for i in range(6)]
        with TemporaryDirectory() as temp, patch.object(evolution, "_run_result", side_effect=results), \
                patch.object(evolution, "audit_corpus", return_value={"passed": True}), \
                patch.object(evolution, "evaluate", return_value=dict(gate="passed", rubric=RUBRIC_VERSION,
                             quality_delta=-.3, comparisons={})) as judge, patch("scripts.wqrm_shadow.observe"):
            rows = evolution.evaluate_tasks(adapter, Path(temp), "trial", Path(temp),
                     dict(family="algorithmic", planned_llm_calls=0), tasks,
                     dict(calibration="", evaluation_identity="fixture"), None,
                     gold=False, timeout=10, screen_noop=True)
        self.assertEqual(judge.call_count, 1)
        state = {}
        schedule.record(state, schedule.reserve(state, 1), [dict(stage="mini-dev", rows=rows,
                        metrics={"diversity_passed": True})], verified=True)
        result, = schedule.allocation(state)["completed"]
        self.assertFalse(result["safe"])
        self.assertEqual(len(result["scores"]), 1)
        self.assertTrue(all(o["status"] == "skipped" and o["quality_delta"] is None
                            for o in result["outcomes"][1:]))

    def test_repeated_verified_wins_move_at_most_two(self):
        for mode in ("verified", "unverified", "missing", "unequal", "skipped", "research"):
            state = {}
            slots = schedule.reserve(state, 20)
            trials = []
            for slot in slots:
                winning = slot["approach"] == "routing"
                if slot["approach"] not in ("routing", "full-scene"):
                    trials.append(dict(stage="proposal-rejected", metrics={}))
                    continue
                trial = self.produced(slot["family"], .5 if winning else 0,
                                      skipped=mode == "skipped" and winning)
                for row in trial["rows"]:
                    if mode == "missing":
                        row.pop("budget")
                    if mode == "unequal" and winning:
                        row["budget"] = 2
                trials.append(trial)
            schedule.record(state, slots, trials, verified=mode != "unverified",
                            research_only=mode == "research")
            counts = schedule.allocation(state)["counts"]
            self.assertEqual(sum(counts.values()), 20)
            self.assertGreaterEqual(min(counts.values()), 1)
            self.assertEqual(counts["routing"], 5 if mode == "verified" else 3, mode)

    def test_pilot_is_private_and_all_arms_compile(self):
        with TemporaryDirectory() as folder:
            private = pilot.private_directory(Path(folder))
            for arm in pilot.ARMS:
                source = (pilot.candidate_for(private / arm, arm) / "pipeline.py").read_text()
                compile(source, "<pilot>", "exec")
