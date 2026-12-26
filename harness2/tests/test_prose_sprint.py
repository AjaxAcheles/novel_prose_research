"""Offline tests, no inference. Both proposed sprint models belong to the same family."""

import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from scripts.prose_common import read_json, write_json
from scripts.research_cases import project_inputs
from scripts.research_transport import Pause

from scripts import evaluate_prose as evaluator
from scripts import research_bounded as bounded
from scripts import research_contracts as contracts
from scripts import research_editor as editor
from scripts import research_fact as fact
from scripts import research_roles as roles
from scripts import research_sprint as sp
from scripts import research_systems as systems
from scripts import research_watch as watch
from scripts import research_watch_review as review
from scripts import research_watch_transport as transport
from scripts import story_contract as story


class Boundaries(TestCase):
    def test_only_exact_opt_in(self):
        with self.assertRaises(ValueError):
            roles.spec("judge", "fidelity-" + "1" * 64, sprint="future")
        with self.assertRaises(ValueError):
            roles.spec("writer", "prose-" + "0" * 64)
        with self.assertRaises(ValueError):
            roles.spec("writer", "propose", sprint=sp.NAME)
        for res, stage in [
            ("writer", "prose-" + "a" * 64),
            ("judge", "rating-" + "b" * 64),
            ("judge", "fidelity-" + "c" * 64),
            *(("research", k) for k in roles.RESEARCH),
        ]:
            pair = roles.spec(res, stage, sprint=sp.NAME)
            self.assertEqual(
                pair,
                ("codex_cli/gpt-6.1-terra", "medium")
                if res == "writer"
                else ("codex_cli/gpt-6.3-astra", "high"),
            )
            args = roles.options(stage, resource=res, sprint=sp.NAME)
            self.assertIn(pair[0].split("/")[1], args)
            self.assertIn(f'model_reasoning_effort="{pair[1]}"', args)
            with self.assertRaises(ValueError):
                roles.validate_args(res, stage, args + ["--model", "other"], sprint=sp.NAME)
        self.assertEqual(roles.spec("research", "reflect"), (roles.ASTRA, "medium"))
        self.assertEqual(roles.spec("judge", "rating-" + "4" * 64), (story.JUDGE, "medium"))

    def test_no_private_fields(self):
        data = dict(
            ai_draft="She saw a light.", outline=["Keep the lamp."], context_before="She waited."
        )
        scene = data | dict(
            control=False,
            unavailable=False,
            human_gold="HIDDEN",
            context_after="FUTURE",
            judge_notes="PRIVATE",
        )
        projected = project_inputs(scene, supplied_outline=scene["outline"])
        prompts = [
            editor.request(projected, [(0, 16)], "recast")[0],
            fact.request(projected, {"S1": (0, 16)})[0],
            bounded.request(projected, {"S1": (4, 15, "action")}, "predicate")[0],
            systems.connected(projected, "recast")[0],
        ]
        for prompt in prompts:
            rendered = sp.writer_prompt(prompt)
            for key in ("HIDDEN", "FUTURE", "PRIVATE", "ai_draft", "human_gold", "judge_notes"):
                self.assertNotIn(key, rendered)
            for text in ("She saw a light.", "She waited.", "Keep the lamp."):
                self.assertIn(text, rendered)
        for key in ("proposal", "hidden", "control", "judge_notes", "human_gold"):
            with self.assertRaises(ValueError):
                sp.writer_prompt(sp.VERSION + "\nRewrite\n\n" + json.dumps(data | {key: "private"}))

    def test_frozen_v5_prompts_and_craft_equivalent(self):
        from test_prose_story_contract import BODY, INPUTS, Judge

        result = dict(rewritten_text=BODY, llm_calls=1, local_cpu_seconds=0.1)
        for changes in (
            [],
            [("action", "introduced", "ai_draft")],
            [("action", "ambiguous", "ai_draft")],
        ):
            old, new = Judge(changes), Judge(changes)
            new.config = dict(sprint=sp.NAME)
            new.model = roles.ASTRA
            args = dict(label="test", seed=0, story=True, include_gold=False, calibration="")
            a = evaluator.evaluate(INPUTS, result, None, old, **args)
            b = sp.evaluate(INPUTS, result, None, new, **args)
            self.assertEqual(a, b)
            self.assertEqual(old.prompts, new.prompts)
            self.assertEqual(len(new.prompts), 1 if changes else 5)
            with self.assertRaises(ValueError):
                story.check(INPUTS, BODY, new, "ordinary")

    def test_no_shortlist_on_tie_or_veto(self):
        row = dict(
            eligible=True, gate="passed", markers=dict(count=-1, density=-2), retained=0.1, veto=[]
        )
        self.assertEqual(sp.qualify([row]), [row])
        for missing in (
            dict(eligible=False),
            dict(gate="skipped"),
            dict(veto=["new_cliche"]),
            dict(retained=0.01),
            dict(markers=dict(count=0, density=-1)),
        ):
            self.assertFalse(sp.qualify([row | missing]))

    def test_catalog_rejects_missing_level(self):
        with patch.object(
            sp,
            "read",
            return_value=dict(
                models=[dict(slug="gpt-6.1-terra", supported_reasoning_levels=[dict(effort="medium")])]
            ),
        ):
            with self.assertRaisesRegex(Pause, "catalog"):
                sp.catalog()


class Contracts(TestCase):
    def test_exact_attribution(self):
        for expected, d in [
            ("explicit_keep", dict(explicit_keep=2, echo_targets=0)),
            ("exact_echo", dict(echo_targets=2)),
            ("validator_veto", dict(validator_vetoes={"anchors": 1})),
        ]:
            result = dict(diagnostics=d, outcome="veto", llm_calls=1)
            self.assertEqual(contracts.attribute(result)["outcome"], expected)
        for label, kind in [("terminal_length", "terminal_length"), ("constraints", "constraint_fail")]:
            r = contracts.attribute(dict(outcome=label, llm_calls=1))
            obs = contracts.attribution({"id": dict(result=r, judge={"gate": "constraints"})})
            self.assertEqual(obs[kind], 1)
            self.assertEqual(obs["constraint_fail"] + obs["terminal_length"], 1)

    def test_wrapper_repetition_not_generation_loop(self):
        text = "Her eyes darted from side to side. "
        reply = json.dumps({"ai_draft": text * 20, "edit": {"S1": text}})
        bus = SimpleNamespace(config={"sprint": sp.NAME}, write=Mock(return_value=reply))
        with patch.object(fact, "targets", return_value={"S1": (0, len(text) - 1)}):
            r = fact.execute(bus, "demo", dict(ai_draft=text), dict(calls=2))
        self.assertEqual(bus.write.call_count, 1)
        self.assertEqual(contracts.attribute(r)["outcome"], "malformed_envelope")
        self.assertEqual(r["diagnostics"]["degeneration"], 0)
        bus.write.reset_mock()
        bus.write.return_value = json.dumps({"S1": "she " * 24})
        with patch.object(fact, "targets", return_value={"S1": (0, len(text) - 1)}):
            r = fact.execute(bus, "demo", dict(ai_draft=text), dict(calls=2))
        self.assertEqual(r["outcome"], "degeneration")
        self.assertEqual(contracts.attribute(r)["diagnostics"]["malformed_envelope"], 0)

    def test_unusable_first_pass(self):
        original = "All the leaves had turned a brittle brown before the rain began."
        for first in (original, "Too short.", '{"body":"' + original + '"}', "echo " * 20 + "."):
            bus = SimpleNamespace(config={"sprint": sp.NAME}, write=Mock(return_value=first))
            recipe = systems.switch(
                sp.branches.initial(roles.TERRA)["active"]["editor"], "paradigm", "two_pass"
            )
            systems.execute(bus, "task", {"ai_draft": original}, recipe)
            self.assertEqual(bus.write.call_count, 1)

    def test_multi_target_keep(self):
        text = "She ran. He stopped."
        for reply, outcome in (
            ("[P1] KEEP\n[P2] KEEP", "explicit_keep"),
            ("[P1] She ran.\n[P2] He stopped.", "exact_echo"),
        ):
            bus = SimpleNamespace(config={"sprint": sp.NAME}, write=Mock(return_value=reply))
            with (
                patch.object(editor.revision, "request", return_value=([(0, 8), (9, 20)], "", 0)),
                patch.object(
                    editor, "choose", side_effect=lambda src, items, *_: list(range(len(items)))
                ),
            ):
                r = editor.execute_slots(bus, "task", {"ai_draft": text}, editor.BASE | dict(calls=2))
            self.assertEqual(bus.write.call_count, 1)
            self.assertEqual(contracts.attribute(r)["outcome"], outcome)

    def test_opportunities_use_live_targets(self):
        scenes, ex, _ = sp.data.panel("lamp", explore_only=True)
        tasks = watch.rd3.panel(scenes, ex)
        for scope in ("baseline", "broad"):
            expected = sum(
                bool(fact.targets(scenes[t]["ai_draft"], broad=scope == "broad")) for t in tasks
            )
            self.assertEqual(
                contracts.opportunity(scenes, tasks, selection=scope)["fact_locked"], expected
            )

    def test_postprocessor_can_check_source_without_gold(self):
        scene = dict(ai_draft="They stayed.", context_before="She stayed.", human_gold="HIDDEN")
        with (
            patch.object(systems.cpu, "run", return_value="They waited.") as run,
            patch.object(systems.cpu, "clean_output", side_effect=lambda a, b: b),
        ):
            systems.program(
                dict(program="x", paradigm="whole_passage"), scene, "rewrite", text="They waited."
            )
        view = run.call_args.args[1]
        self.assertEqual(view["original_draft"], "They stayed.")
        self.assertEqual(view["draft"], "They waited.")
        self.assertNotIn("HIDDEN", str(view))

    def test_program_no_op_rejected(self):
        t = "dev/edit-a"
        scenes = {t: dict(ai_draft="The street was still.", control=False, unavailable=False)}
        recipe = dict(program="x", paradigm="algorithmic")
        bus = SimpleNamespace(samples=(scenes, [t]), previews={})
        with (
            TemporaryDirectory() as d,
            patch.object(systems, "program", return_value=scenes[t]["ai_draft"]) as fake,
        ):
            bus.root = Path(d)
            self.assertFalse(contracts.check_program(bus, recipe))
            self.assertFalse(contracts.check_program(bus, recipe))
            fake.assert_called_once()
            fake.return_value = "The street fell quiet."
            self.assertTrue(contracts.check_program(bus, recipe | {"program": "y"}))

    def test_calibration_notes(self):
        from scripts.research_markers import compare

        # A known diagnostic blind spot. The synonymous, more ornate
        # metaphor did not earn a veto. Do not silently revise this scale.
        a = compare("A sea of grief.", "A tumultuous ocean of sorrow.")
        self.assertFalse(a["veto"])
        path = watch.RUNS / "watch-000038/round-000001/base/evaluations/dev"
        if path.exists():
            (file,) = path.glob("edit-a5f67*.json")
            m = read_json(file)["markers"]
            self.assertLess(m["changes"]["corrected"]["count"], 0)
            self.assertIn("new_cliche", m["veto"])


class LiveBoundaryFixtures(TestCase):
    def fixture(self, root):
        cfg = dict(
            sprint=sp.NAME,
            watch={"tasks": ["dev/edit-a"]},
            campaign="sprint-fake",
            offline=False,
            caps=dict(writer=10, judge=60, research=5),
            writers=[roles.TERRA],
            judge=roles.ASTRA,
        )
        bus = transport.WatchTransport(root / "campaigns/sprint-fake", cfg, time.time() + 900)
        bus.round = 1
        return cfg, bus

    def test_role_receipts_and_cache(self):
        def fake(resource, stage, prompt, audit, timeout, *, sprint):
            name, effort = roles.spec(resource, stage, sprint=sprint)
            self.assertEqual(sprint, sp.NAME)
            if resource == "writer":
                self.assertIn("The barn was red.", prompt)
                self.assertNotIn("ai_draft", prompt)
                self.assertNotIn("JUDGE NOTES", prompt)
            reply = "The barn was red." if resource == "writer" else "{}"
            write_json(
                audit,
                dict(
                    campaign=sprint,
                    model=name.split("/", 1)[1],
                    channel="codex_cli",
                    reasoning_effort=effort,
                    answer=reply,
                    returncode=0,
                ),
            )
            return reply

        with (
            TemporaryDirectory() as tmp,
            patch.object(roles, "codex_isolated", side_effect=fake) as f,
            patch.object(transport, "headroom", return_value=10),
        ):
            root = Path(tmp) / sp.NAME
            cfg, bus = self.fixture(root)
            recipe = sp.branches.initial(bus.writer)["active"]["editor"]
            source = systems.connected(
                dict(ai_draft="The barn was red.", judge_notes="JUDGE NOTES"), "recast"
            )[0]
            for _ in range(2):
                bus.write("dev/edit-a", recipe, source, 5, 0)
                bus.call("check", None, "a-story-json-1")
                bus.call("rate", None, "independent-case-json-1")
                for k in roles.RESEARCH:
                    bus.research(k, "prompt")
            self.assertEqual(f.call_count, 8)
            self.assertEqual(bus.model, roles.ASTRA)
            self.assertEqual(bus.usage(), dict(writer=1, judge=2, research=5))
            items = transport.journal(root)
            self.assertEqual(review.reconcile(bus.root, cfg, items), bus.usage())
            self.assertTrue(
                all(
                    i["model"] == (roles.TERRA if i["resource"] == "writer" else roles.ASTRA)
                    for i in items.values()
                )
            )
            self.assertFalse((root / "_daily_local").exists())
            with self.assertRaises(ValueError):
                transport.WatchTransport(
                    Path(tmp) / "other/campaigns/sprint-fake", cfg, time.time() + 900
                )

    def test_quota_warning_stops_after_receipt(self):
        def warn(resource, stage, prompt, audit, timeout, *, sprint):
            write_json(
                audit,
                dict(
                    campaign=sprint,
                    model="gpt-6.3-astra",
                    channel="codex_cli",
                    reasoning_effort="high",
                    answer="[]",
                    returncode=0,
                    quota_warning=True,
                ),
            )
            return "[]"

        with (
            TemporaryDirectory() as tmp,
            patch.object(roles, "codex_isolated", side_effect=warn) as f,
            patch.object(transport, "headroom", return_value=10),
        ):
            root = Path(tmp) / sp.NAME
            cfg, bus = self.fixture(root)
            with self.assertRaisesRegex(Pause, "quota"):
                bus.research("reflect", "prompt")
            self.assertEqual(f.call_count, 1)
            self.assertEqual(review.reconcile(bus.root, cfg, transport.journal(root)), {"research": 1})

    def test_sprint_does_not_import_sol_history(self):
        from scripts import wqrm_shadow

        def fake(resource, stage, prompt, audit, timeout, *, sprint):
            self.assertEqual(stage, "reflect")
            write_json(
                audit,
                dict(
                    campaign=sprint,
                    model="gpt-6.3-astra",
                    channel="codex_cli",
                    reasoning_effort="high",
                    answer="[]",
                    returncode=0,
                ),
            )
            return "[]"

        def abstain(bus, task, inputs, recipe):
            return dict(
                rewritten_text=inputs["ai_draft"],
                llm_calls=0,
                attempts=[],
                selected=0,
                accepted=0,
                coverage=0,
                diagnostics={},
                raw_edit=0.0,
                retained_edit=0.0,
                outcome="no_target",
                local_cpu_seconds=0.0,
            )

        with (
            TemporaryDirectory() as tmp,
            patch.object(roles, "codex_isolated", side_effect=fake),
            patch.object(transport, "headroom", return_value=10),
            patch.object(sp.loop, "probe_isolation"),
            patch.object(sp, "catalog"),
            patch.object(sp.signal, "signal"),
            patch.object(editor, "execute", side_effect=abstain),
            patch.object(wqrm_shadow, "observe"),
        ):
            root = Path(tmp) / sp.NAME
            root.mkdir()
            (root / "OBSERVED_ISSUES.md").touch()
            with patch.object(sp, "ROOT", root):
                self.assertEqual(sp.run(), 0)
                state = sp.next_state()
                self.assertEqual(state["deadline"] - state["started"], 19800)
                self.assertEqual(state["usage"], dict(research=1))
                data = transport.checked(read_json(root / "reviews/000001.json"))
                self.assertEqual(data["retrieved"], [])
                self.assertEqual(len(data["rows"]), 12)
                self.assertFalse(read_json(root / "SHORTLIST.json")["candidates"])
                updated, _ = sp.contract(state)
                self.assertEqual(updated["watch"]["phase"], "adaptive")
                self.assertEqual(updated["identity"], state["identity"])


class EmptyPreflight(TestCase):
    def test_unmatched_trial_has_no_snapshot_or_candidate(self):
        with TemporaryDirectory() as tmp, patch.object(sp, "ROOT", Path(tmp)):
            write_json(Path(tmp)/"reviews/000015.json", transport.seal(dict(phase="adaptive", rows=[], name="empty")))
            self.assertEqual(sp.update_shortlist(), 0)
            self.assertFalse(read_json(Path(tmp)/"SHORTLIST.json")["candidates"])
