"""Regression cases for the supervised local research path. No inference clients."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from scripts import research_branches as branches
from scripts import research_editor as ed
from scripts import research_evidence as evidence
from scripts import research_systems as sysed


def stub(gate, stats=None):
    return dict(
        judge=dict(gate=gate, comparisons={}, reason="minimum_edit"),
        result=dict(
            llm_calls=1, outcome="unchanged", diagnostics=stats or {}, raw_edit=0.0, accepted=0
        ),
        edit_ratio=0.0,
    )


class Telemetry(unittest.TestCase):
    def test_detector(self):
        self.assertTrue(sysed.degeneration("rain " * 12))
        self.assertTrue(sysed.degeneration("turning round and round " * 8))
        self.assertFalse(
            sysed.degeneration("She waited. She waited. She waited. And then she left.")
        )
        self.assertFalse(sysed.degeneration("He went on, on and on, into the hills."))

    def test_normal_stop_repetition_is_not_abstention(self):
        text = "one two three four five six seven eight nine ten eleven twelve " * 5
        bus = SimpleNamespace(write=lambda *args: text)
        recipe = sysed.switch(ed.BASE | sysed.SUPPLEMENT, "paradigm", "two_pass")
        result = sysed.execute(bus, "dev/example", {"ai_draft": "She went."}, recipe)
        self.assertEqual((result["llm_calls"], result["outcome"]), (1, "degeneration"))
        self.assertEqual(result["attempts"][0]["attempted_chars"], len(text))
        self.assertEqual(result["diagnostics"]["attempted_words"], 60)
        self.assertEqual(result["raw_edit"], 0.0)

    def test_all_failures_same_target(self):
        source = "Mara might never visit Paris again."
        bus = SimpleNamespace(
            config={},
            write=lambda *x: "[P1] They went to the valley beyond the hill with a horse and cart.",
        )
        with patch.object(ed, "choose", side_effect=lambda _, items, *a: list(range(len(items)))):
            r = ed.execute_slots(
                bus,
                "dev/x",
                dict(ai_draft=source),
                ed.BASE | dict(recovery="anchors"),
                ranked=[(0, len(source))],
            )
        d = r["diagnostics"]
        self.assertEqual(
            set(d["target_vetoes"][0]["reasons"]), {"length", "anchors", "protected_sequence"}
        )
        self.assertEqual(d["rejected_targets"], 1)
        self.assertEqual(sum(d["validator_vetoes"].values()), 3)
        self.assertEqual(r["rewritten_text"], source)

    def test_hybrid_attribution(self):
        stats = dict(cpu_preclean_applied=1, writer_accepted_targets=0)
        row = stub("skipped", stats)
        row["result"]["accepted"] = 1
        d = evidence.diagnostics({"a": row})
        self.assertEqual((d["cpu_preclean_applied"], d["writer_accepted_targets"]), (1, 0))

    def test_untested_is_retryable_but_harm_blocked(self):
        state = branches.initial(ed.LIGHTNING)
        base = state["active"]["editor"]
        for gate, label in [("skipped", "retired_untested"), ("fidelity", "retired_harm")]:
            hist = [dict(round=1, arm="challenger")]
            result = branches.advance(
                state,
                dict(base=base, challenger=base | dict(temperature=0.6)),
                dict(base={"x": stub("skipped")}, challenger={"x": stub(gate)}),
                {},
                hist,
            )
            new = result[0]
            self.assertEqual(len(new[label]), 1)
            self.assertEqual(bool(new["retired"]), gate == "fidelity")
            self.assertEqual(new["history"][0]["retirement"], label)


class FactLocks(unittest.TestCase):
    def test_sheet(self):
        from scripts import research_fact as f

        result = f.sheet(
            dict(
                ai_draft="Noah might not know.",
                context_before="Mara visited her mother every evening.",
                outline=["A year ago, he suddenly lost 37 keys."],
            )
        )
        self.assertEqual(result["context_before"]["names"], ["Mara"])
        self.assertIn("mother", result["context_before"]["role"])
        self.assertEqual(result["outline"]["quantity"], ["37"])
        self.assertEqual(result["outline"]["time"], ["year", "ago", "suddenly"])
        self.assertIn("might", result["ai_draft"]["certainty"])
        self.assertEqual(result["ai_draft"]["polarity"], ["not"])

    def test_partial_revert(self):
        from scripts import research_fact as f

        x = "Mara might see him every evening; the old wooden door was open."
        y = "Mara saw him twice; the old wooden door stood open."
        z, reasons = f.recover(x, y)
        self.assertEqual(z, "Mara might see him every evening; the old wooden door stood open.")
        self.assertTrue({"quantity", "time", "certainty"} <= set(reasons))
        for bad in (
            "Mara spoke.",
            x.replace("Mara", "Jane"),
            x.replace("every", "one"),
            x.replace("open", "open " * 24),
            x.replace("might", "will"),
        ):
            self.assertEqual(f.recover(x, bad)[0], x)

    def test_locked_recovery_and_scope(self):
        import json

        from scripts import research_fact as f

        text = "Mara noticed the old wooden door was open. The bell might ring twice."
        a = text.index(". ") + 1
        outputs = [
            {"S1": "Mara noticed the old wooden door stood open.", "S2": "The bell rang."},
            {"S1": "Jane kicked down the door.", "S2": "The bell might ring twice."},
        ]
        with patch.object(f, "targets", return_value={"S1": (0, a), "S2": (a + 1, len(text))}):
            result = f.execute(
                SimpleNamespace(write=lambda *a: json.dumps(outputs[a[-1]])),
                "demo",
                {"ai_draft": text},
                {"calls": 2},
            )
        self.assertIn("stood open", result["rewritten_text"])
        self.assertIn("might ring twice", result["rewritten_text"])
        self.assertEqual(result["llm_calls"], 2)
        self.assertEqual(f.decode('{"S1":"x","S1":"y"}', {"S1": None}), {})
        self.assertEqual(f.targets("He set the cup on the table."), {})

    def test_session_fails_closed(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from scripts.research_transport import Pause

        from scripts import research_rd3 as r

        with TemporaryDirectory() as folder, patch.object(r, "LIMITS", {"writer": 1, "codex": 2}):
            d = Path(folder)
            r.reserve(d, "one", "a", "writer")
            r.reserve(d, "two", "b", "judge")
            r.reserve(d, "two", "c", "research")
            for res in ("writer", "judge", "research"):
                with self.assertRaisesRegex(Pause, "budget"):
                    r.reserve(d, "three", "d", res)
            with self.assertRaisesRegex(Pause, "delivery"):
                r.reserve(d, "one", "a", "writer")

    def test_submission_never_changes_frozen_arms(self):
        from scripts import research_rd3 as r

        arms = r.screen(
            branches.initial("ollama/qwen3.5:9b")["active"]["editor"],
            dict(writers=["ollama/qwen3.5:9b"]),
        )
        self.assertEqual(len(sysed.BUDGETS), 6)
        self.assertEqual(arms["base"]["temperature"], 0.9)
        self.assertEqual(sum(a["calls"] for a in arms.values()), 5)
        self.assertEqual([arms[k]["calls"] for k in ("challenger", "repair")], [1, 2])

    def test_study_uses_fixed_design_with_existing_propose(self):
        cfg = dict(study="rd-v3", design="sentence", cycle=1, writers=["ollama/qwen3.5:9b"])
        bus = SimpleNamespace(config=cfg, round=1)
        arms, plan = branches.propose(bus, None, branches.initial(cfg["writers"][0]), [])
        self.assertEqual(len(arms), 5)
        self.assertIn("fact sheet", plan["hypothesis"])


class Frames(unittest.TestCase):
    def test_safe_boundaries(self):
        from scripts import research_frames as fr

        a = "When Ana reaches the kitchen, the old clock chimes."
        self.assertEqual(fr.candidates(a), ["The old clock chimes when Ana reaches the kitchen."])
        self.assertEqual(fr.candidates("If she arrived, nobody would know."), [])
        self.assertEqual(
            fr.candidates("She waited patiently, her fingers trembling in the cold."), []
        )
        self.assertEqual(
            fr.candidates("She waits patiently, her fingers trembling in the cold."),
            ["She waits patiently. Her fingers tremble in the cold."],
        )

    def test_decoder_boundary(self):
        from scripts.research_fact import decode

        obj = '{"ai_draft":{"S1":"v1"}}'
        self.assertFalse(decode(obj, {"S1": 1}))
        self.assertEqual(decode(obj, {"S1": 1}, allow_wrapper=True), {"S1": "v1"})
        self.assertFalse(decode(obj, {"S1": 1, "S2": 1}, allow_wrapper=True))
        self.assertFalse(decode('{"ai_draft":{"S1":"v1"},"bad":1}', {"S1": 1}, allow_wrapper=True))

    def test_no_free_text_or_role_swap(self):
        from scripts import research_fact as f

        txt = "When Ana reaches the kitchen, the old clock chimes."
        bus = SimpleNamespace(
            config=dict(design="frames"), write=lambda *a: '{"S1":"Ben took the watch."}'
        )
        with patch.object(f, "targets", return_value={"S1": (0, len(txt))}):
            result = f.execute(bus, "x", {"ai_draft": txt}, {"calls": 1})
            self.assertEqual(result["rewritten_text"], txt)
            self.assertEqual(result["diagnostics"]["validator_vetoes"], {"invalid_choice": 1})

    def test_constraints_separate(self):
        h = branches.summarize(1, "arm", {"x": stub("constraints")})
        self.assertEqual((h["errors"], h["constraints"]), (0, 1))


class Pilot(unittest.TestCase):
    def test_no_gate_or_tampering(self):
        from scripts import research_pilot_local as p
        from pathlib import Path
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as td:
            with self.assertRaises(FileNotFoundError):
                p.check_gate(Path(td))
            (Path(td) / "GATE.json").write_text("{}")
            with self.assertRaises(ValueError):
                p.check_gate(Path(td))

    def test_real_gate_and_disjointness(self):
        from scripts import research_pilot_local as p, research_rd3 as r, research_data as data

        if not (r.ROOT / "GATE.json").exists():
            self.skipTest("Requires reviewed study")
        p.check_gate(r.ROOT)
        scenes, keys, _ = data.panel("lamp", explore_only=True)
        exploration = r.panel(scenes, keys)
        ordered = p.ordered(exploration, scenes)
        self.assertEqual(len(ordered), len(set(ordered)))
        self.assertTrue(set(ordered).isdisjoint(exploration[:2]))

    def test_pilot_safety(self):
        from scripts import research_pilot_local as p
        from scripts.research_transport import Pause

        bus = SimpleNamespace(dispatch_counts=lambda: dict(delivery_pending=1))
        with patch.object(p, "headroom", return_value=5), self.assertRaisesRegex(Pause, "memory"):
            p.check(bus)
        with patch.object(p, "headroom", return_value=8), self.assertRaisesRegex(Pause, "delivery"):
            p.check(bus)

    def test_stop_after_two_empty(self):
        from scripts import research_pilot_local as p
        from scripts.prose_common import write_json
        from scripts.research_transport import Pause
        from scripts.research_cases import digest
        from pathlib import Path
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as td:
            folder = Path(td)
            state = dict(history=[dict(literary=0, echo_targets=0, writer_accepted_targets=0)])
            for n in [1, 2]:
                write_json(
                    folder / f"round-{n:06d}" / "report.json", state | dict(receipt=digest(state))
                )
            p.boundary(folder, 1)
            with self.assertRaisesRegex(Pause, "zero_faithful_yield"):
                p.boundary(folder, 2)
            self.assertTrue((folder / "STOP").exists())

    def test_proposer_cites_retrieved_evidence(self):
        from scripts import research_pilot_local as p
        import json

        def select(stage, prompt):
            return json.dumps(
                dict(choice="scope", lesson=0, hypothesis="Compare coverage on a wider span panel.")
            )

        bus = SimpleNamespace(config=dict(writers=["ollama/qwen3.5:9b"]), research=select)
        state = p.initial(bus.config["writers"][0])
        arms, plan = p.propose(bus, SimpleNamespace(check=lambda x: x), state, [dict(hash="key")])
        self.assertEqual(plan["cited"], "key")
        self.assertEqual(arms["challenger"]["selection"], "broad")
        self.assertEqual(arms["base"]["selection"], "baseline")


class PlanningBoundary(unittest.TestCase):
    def test_retry_scope_when_budget_cannot_be_used(self):
        from scripts import research_pilot_local as pilot
        from scripts.research_transport import Pause
        import json

        observed = []

        def choose(stage, prompt):
            view = json.loads(prompt.splitlines()[-1])
            observed.append(view)
            return json.dumps(dict(choice="scope", lesson=0, hypothesis="Only broad has targets."))

        state = pilot.initial("ollama/qwen3.5:9b")
        state["history"] = [dict(arm="challenger", proposed_change="scope")]
        args = (
            SimpleNamespace(config={"writers": ["ollama/qwen3.5:9b"]}, research=choose),
            SimpleNamespace(check=lambda x: x),
            state,
            [dict(hash="x")],
        )
        with self.assertRaisesRegex(Pause, "no_target"):
            pilot.propose(*args, opportunity=dict(baseline=0, broad=0))
        self.assertFalse(observed)
        arms, _ = pilot.propose(*args, opportunity=dict(baseline=0, broad=2))
        self.assertEqual(set(observed[0]["choices"]), {"scope"})
        self.assertEqual(arms["challenger"]["selection"], "broad")

    def test_source_only_counts(self):
        from scripts import research_pilot_local as pilot

        inputs = {
            "a": dict(
                ai_draft="When the north wind blows, the old clock strikes the hour. "
                + "Unspoken. " * 8
            ),
            "b": dict(ai_draft="The young man walked home."),
        }
        self.assertEqual(pilot.opportunities(inputs, list(inputs)), dict(baseline=0, broad=1))
