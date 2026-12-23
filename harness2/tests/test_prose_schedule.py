from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from harness2.benchmarks.novel_prose import workspace
workspace()
from scripts import research_schedule as schedule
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

    def test_repeated_verified_wins_move_at_most_two(self):
        for verified in (False, True):
            state = {}
            slots = schedule.reserve(state, 20)
            trials = []
            for slot in slots:
                delta = .5 if slot["approach"] == "routing" else 0
                rows = [{"task": f"dev/{book}__01", "judge": {"gate": "passed", "quality_delta": delta,
                         "comparisons": {"draft": {"material_win": bool(delta)}}},
                         "result":{"llm_calls": 0}} for book in ("a","b")]
                rows.append({"task": "dev/control__01", "quality_tier": "strong", "judge": {"gate": "passed", "quality_delta": 0}, "result": {"llm_calls": 0}})
                trials.append({"stage": "mini-dev", "rows":rows,"metrics":{"diversity_passed":True}})
            schedule.record(state, slots, trials, verified=verified)
            counts=state["research_schedule"]["counts"]
            self.assertEqual(sum(counts.values()),20)
            self.assertGreaterEqual(min(counts.values()),1)
            self.assertEqual(counts["routing"],5 if verified else 3)

    def test_pilot_is_private_and_all_arms_compile(self):
        with TemporaryDirectory() as folder:
            private = pilot.private_directory(Path(folder))
            for arm in pilot.ARMS:
                source = (pilot.candidate_for(private / arm, arm) / "pipeline.py").read_text()
                compile(source, "<pilot>", "exec")
