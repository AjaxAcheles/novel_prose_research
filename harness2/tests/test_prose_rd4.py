"""Offline regressions for the local-only, bounded exploration contract."""

import copy
import json
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.prose_common import read_json, write_json
from scripts.research_cases import digest
from scripts.research_transport import Pause

from scripts import research_bounded as edit
from scripts import research_markers as markers
from scripts import research_rd4 as study
from scripts import research_signals as legacy
from scripts import research_transport


class MarkerTests(unittest.TestCase):
    def test_inflections_and_historical_score(self):
        pair = markers.compare("Her eyes darting", "Her eyes dart")
        self.assertEqual(pair["before"]["corrected"], pair["after"]["corrected"])
        self.assertGreater(pair["before"]["corrected"]["count"], 0)
        self.assertLess(pair["changes"]["historical"]["density"], 0)
        self.assertFalse(pair["veto"])
        for word, lemma in [
            ("faded", "fade"),
            ("darted", "dart"),
            ("darting", "dart"),
            ("eyes", "eye"),
            ("trembling", "tremble"),
            ("glanced", "glance"),
        ]:
            self.assertEqual(markers.lemma(word), lemma)
        progressive = markers.compare("Her eyes were darting.", "Her eyes dart.")
        self.assertFalse(progressive["veto"])
        self.assertEqual(progressive["changes"]["corrected"]["count"], 0)

    def test_names_and_locations(self):
        for text in (
            "Lila",
            "living room",
            "Lila entered the living room.",
            "In the alleyway Amelia met Lila.",
            "living rooms",
        ):
            self.assertEqual(markers.measure(text)["corrected"]["count"], 0, text)
        self.assertGreater(markers.measure("Lila")["historical"]["count"], 0)
        self.assertGreater(markers.measure("living room")["historical"]["count"], 0)

    def test_new_cliche_even_if_total_improves(self):
        draft = "His gaze lingered, eyes darting. An unspoken dread."
        pair = markers.compare(draft, "His silence spoke volumes.")
        self.assertLess(pair["changes"]["corrected"]["count"], 0)
        self.assertIn("new_cliche", pair["veto"])
        self.assertIn("marker_count", markers.compare("He waited.", "His gaze lingered.")["veto"])

    def test_removal_and_shortening(self):
        good = markers.compare("Her eyes darted to the door.", "She looked at the door.")
        self.assertLess(good["changes"]["corrected"]["count"], 0)
        self.assertFalse(good["veto"])
        shorter = markers.compare(
            "Her eyes darted to the door for a brief moment.",
            "Her eyes darted to the door for a moment.",
        )
        self.assertTrue(shorter["shorter_review"])
        self.assertFalse(shorter["veto"])
        self.assertEqual(shorter["changes"]["corrected"]["count"], 0)
        self.assertGreater(shorter["changes"]["corrected"]["density"], 0)

    def test_archived_mitch(self):
        scenes, ex, _ = study.data.panel("lamp", explore_only=True)
        (task,) = [t for t in ex if t.startswith("dev/edit-418d857a623c")]
        row = read_json(
            study.rd3.ROOT
            / "campaigns/rd3-cycle-02/round-000001/whole_passage/evaluations"
            / (task + ".json")
        )
        self.assertEqual(row.pop("receipt"), digest(row))
        src, out = scenes[task]["ai_draft"], row["result"]["rewritten_text"]
        result = markers.compare(src, out)
        self.assertEqual(round(row["wqrm_shadow"]["delta"], 4), 2.3024)
        self.assertAlmostEqual(result["changes"]["historical"]["density"], 6.3257, 4)
        self.assertIn("marker_count", result["veto"])
        self.assertIn("new_cliche", result["veto"])
        for phrase in ("speak volumes", "crack in armor"):
            self.assertIn(phrase, result["changes"]["corrected"]["added"])
        for k, v in (("before", src), ("after", out)):
            self.assertEqual(result[k]["historical"]["density"], legacy.features(v)["slop"])


class PhraseTests(unittest.TestCase):
    def test_fixed_objects_time_and_uncertainty(self):
        for a, b in (
            ("walked to the door", "walked to the gate"),
            ("walked over to the woman", "walked over to the tall woman"),
            ("walked to the door", "walks to the door"),
            ("walked to the door", "ran to the door"),
            ("walked to the door", "walked through the door"),
            ("might return after dusk", "returned after dusk"),
            ("did not return", "did return"),
            ("waited every night", "waited at night"),
            ("tried to stay", "tried stay"),
            ("walked to the door", "walked to the door and kicked it"),
            ("picked up the pen", "picked up a knife"),
            ("stood by the gate", "stood by the old gate"),
            ("carried the box", "carried box"),
            ("raised the cup", "raised the cup suddenly"),
        ):
            self.assertTrue(edit.failures(a, b, "action", "predicate"), (a, b))

    def test_sibling_retained(self):
        draft = "She walked to the door and he trudged across the yard."
        x = draft.index("walked")
        y = draft.index("trudged")
        units = {"S1": (x, draft.index(" and"), "action"), "S2": (y, len(draft) - 1, "action")}
        out, raw, h = edit.apply(
            draft, units, {"S1": "walked to the shed", "S2": "plodded across the yard"}, "predicate"
        )
        self.assertIn("shed", raw)
        self.assertEqual(out, "She walked to the door and he plodded across the yard.", h)
        self.assertFalse(h[0]["retained"])
        self.assertTrue(h[1]["retained"])

    def test_abstention_and_quotes(self):
        for draft in ("I sat on the bench.", "“Her eyes darted past the window,” he said."):
            for method in edit.METHODS:
                result = edit.execute(
                    None, "demo", {"ai_draft": draft}, {"paradigm": method, "calls": 1}
                )
                self.assertEqual((result["llm_calls"], result["outcome"]), (0, "no_target"))

    def test_output_schema_and_reversion(self):
        text = "The man trudged across the yard and his gaze lingered on the house."
        inp = {"ai_draft": text, "context_before": "She lives in town.", "outline": ["He will visit."]}
        units = {"S1": (text.index("trudged"), text.index(" and"), "action")}

        def send(task, recipe, prompt, n, index):
            self.assertIn(inp["context_before"], prompt)
            self.assertIn(inp["outline"][0], prompt)
            schema = edit.fact.schema(prompt)
            self.assertEqual(schema["required"], ["S1"])
            self.assertLess(index, 2)
            if index == 1:
                self.assertEqual(schema["properties"]["S1"]["enum"], ["keep", "v1"])
                return '{"S1":"keep"}'
            return '{"S1":"plodded across the yard"}'

        with patch.object(edit, "options", return_value=units):
            result = edit.execute(
                SimpleNamespace(write=send), "demo", inp, {"paradigm": "proof", "calls": 2}
            )
        self.assertEqual(result["llm_calls"], 2)
        self.assertEqual(result["retained_edit"], 0)
        self.assertGreater(result["raw_edit"], 0)

    def test_all_twenty_one_and_pins(self):
        scenes, ex, _ = study.data.panel("lamp", explore_only=True)
        panel = study.inventory(scenes, ex)
        self.assertEqual(len(panel["rows"]), 21)
        self.assertEqual(len(set(panel["tasks"])), 8)
        self.assertLessEqual(set(panel["tasks"]), set(ex))
        for row in panel["rows"]:
            self.assertEqual(row["role"], "explore")
            self.assertGreaterEqual(row["markers"]["historical"]["density"], 20)
            self.assertEqual(
                row["markers"]["historical"]["density"],
                legacy.features(scenes[row["task"]]["ai_draft"])["slop"],
            )
            if row["task"] in panel["tasks"]:
                self.assertTrue(all(row["available"].values()))
        with tempfile.TemporaryDirectory() as tmp, patch.object(study, "ROOT", Path(tmp)):
            lock = study.manifest(panel, int(time.time()))
            path = Path(tmp) / "experiment.json"
            write_json(path, lock)
            write_json(Path(tmp) / "panel.json", panel)
            self.assertEqual(study.verify(digest(lock), scenes, ex)[0], panel["tasks"])
            for key in ("promotion", "comparator", "permissions", "weights", "ratings", "selection"):
                write_json(path, lock | {key: "changed"})
                with self.assertRaises(ValueError):
                    study.verify(digest(lock), scenes, ex)
            write_json(path, lock)
            write_json(Path(tmp) / "panel.json", panel | dict(tasks=panel["tasks"] * 2))
            with self.assertRaises(ValueError):
                study.verify(digest(lock), scenes, ex)


def example(text, *, win=False, gate="passed", veto=False):
    craft = dict(
        material_win=win,
        decision="candidate" if win else "Tie",
        protected_regression=False,
        delta=0.8 if win else 0.0,
    )
    return dict(
        edit_ratio=0.05,
        judge=dict(gate=gate, comparisons={"draft": craft} if gate == "passed" else {}),
        quality=dict(win=win, eligible=True),
        result=dict(rewritten_text=text, llm_calls=1),
        markers=dict(veto=["new_cliche"] if veto else []),
    )


class Decisions(unittest.TestCase):
    def advance(self, state, method, trial=None, base=None):
        control = state["active"]["editor"]
        arms = dict(base=control, challenger=study.trial(control, method))
        rows = dict(
            base=base or dict(a=example("old a"), b=example("old b")),
            challenger=trial or dict(a=example("new a"), b=example("new b")),
        )
        h = [dict(round=len(state["history"]) + 1, arm="challenger", proposed_change=method)]
        return study.advance(state, arms, rows, dict(choice=method), h)[0]

    def test_shortlist_and_veto(self):
        state = study.initial(study.WRITER)
        wins = dict(a=example("a", win=True), b=example("b", win=True))
        good = self.advance(state, "predicate", wins)
        self.assertEqual(len(good["shortlist"]), 1)
        self.assertEqual(good["active"], state["active"])
        self.assertFalse(
            self.advance(
                state, "predicate", wins, dict(a=example("old a", win=True), b=example("old b"))
            )["shortlist"]
        )
        for row in (
            example("b", win=True),
            example("a", win=True, veto=True),
            example("a", win=True, gate="fidelity"),
            example("a", win=True) | {"edit_ratio": 0.01},
            example("a", win=True) | {"quality": {"win": False, "eligible": True}},
            example("a"),
        ):
            self.assertFalse(self.advance(state, "predicate", wins | dict(a=row))["shortlist"])

    def test_plateau_and_untested(self):
        state = study.initial(study.WRITER)
        for method in ("predicate", "predicate", "image"):
            state = self.advance(state, method)
        state = self.advance(
            state, "compress", dict(a=example("a", gate="skipped"), b=example("b", gate="skipped"))
        )
        self.assertEqual(state["plateau"], ["predicate", "image"])
        state = self.advance(state, "proof", dict(a=example("a", gate="fidelity"), b=example("b")))
        with tempfile.TemporaryDirectory() as tmp, patch.object(study.pilot, "boundary"):
            with self.assertRaisesRegex(Pause, "plateau"):
                study.boundary(Path(tmp), 4, state)
            self.assertTrue((Path(tmp) / "STOP").exists())

    def test_mixed_skip_is_not_story_harm(self):
        state = study.initial(study.WRITER)
        arms = dict(
            base=state["active"]["editor"], challenger=study.trial(state["active"]["editor"], "image")
        )
        rows = dict(
            base=dict(a=example("a"), b=example("b")),
            challenger=dict(a=example("a", gate="skipped"), b=example("b")),
        )
        outcome = study.advance(
            state, arms, rows, dict(choice="image"), [dict(round=1, arm="challenger")]
        )[3]["challenger"]
        self.assertFalse(outcome["harm"])

    def test_aggregate_across_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for resource in ("judge", "research", "writer"):
                study.rd3.reserve(
                    folder, study.NAME, resource, resource, limits={"writer": 1, "codex": 2}
                )
            for resource in ("judge", "writer", "research"):
                with self.assertRaisesRegex(Pause, "budget"):
                    study.rd3.reserve(
                        folder, study.NAME, "next", resource, limits={"writer": 1, "codex": 2}
                    )
            with self.assertRaisesRegex(Pause, "delivery"):
                study.rd3.reserve(folder, study.NAME, "judge", "judge", limits={"writer": 1, "codex": 2})
        study.check_budget(dict(writer=26, judge=54, research=8))
        for usage in [dict(writer=27), dict(judge=55, research=8)]:
            with self.assertRaisesRegex(Pause, "budget"):
                study.check_budget(usage)

    def test_no_target_or_unavailable_comparator(self):
        state = study.initial(study.WRITER)
        counts = dict.fromkeys(edit.METHODS, 0) | {"fact_locked": 2}
        for c in (counts, counts | {"fact_locked": 1, "image": 2}):
            with self.assertRaisesRegex(Pause, "no_target"):
                study.propose(None, None, state, [], c)

    def test_only_local_and_frozen(self):
        from scripts.research_v3 import authority

        from scripts import research_editor

        cfg = dict(study=study.STUDY, writers=[study.WRITER])
        self.assertEqual(authority(Path("other"), cfg), study.ROOT)
        state = study.initial(study.WRITER)
        base = state["active"]["editor"]
        with self.assertRaises(ValueError):
            research_editor.execute(SimpleNamespace(config=cfg), "x", {}, study.trial(base, "image"))
        with self.assertRaises(ValueError):
            study.manifest({}, int(time.time()) - 7200)


class RoundTrip(unittest.TestCase):
    def test_offline_checkpoint_and_safety_pause(self):
        """Real loop and ledgers, fake replies. No model or subprocess access."""
        from scripts.sealed_exclusion import Exclusion

        from scripts import research_loop as loop
        from scripts import wqrm_shadow

        def fake_cli(model, prompt, *, audit, **kwargs):
            self.assertEqual(model, study.story.JUDGE)
            self.assertFalse(kwargs["retry_quota"])
            payload = json.loads(prompt.splitlines()[-1])
            if isinstance(payload, list):
                answer = json.dumps(
                    [
                        dict(
                            component="editing",
                            cue="No change",
                            lesson="Track retention separately.",
                            confidence="high",
                            verdict="no observed effect",
                            citations=[payload[0]["id"]],
                        )
                    ]
                )
            else:
                answer = json.dumps(
                    dict(
                        choice=next(iter(payload["choices"])), lesson=0, hypothesis="Try another frame."
                    )
                )
            write_json(
                audit, dict(returncode=0, answer=answer, channel="codex_cli", model="gpt-6.2-sol")
            )
            return answer

        def fake_writer(route, model, prompt, settings, mark, audit, timeout):
            mark()
            write_json(audit, {"simulated": True})
            spans = json.loads(prompt.split("\n\n", 1)[1])["edit"]
            return json.dumps({k: v.get("phrase", "keep") for k, v in spans.items()})

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(study, "ROOT", Path(tmp)),
            patch.object(study.pilot, "headroom", return_value=12),
            patch.object(study.ollama, "complete", side_effect=fake_writer),
            patch.object(study.ollama, "valid", return_value=True),
            patch.object(research_transport.candidate_isolation, "codex_isolated", side_effect=fake_cli),
            patch.object(wqrm_shadow, "observe", return_value=None),
        ):
            scenes, eligible, _ = study.data.panel("lamp", explore_only=True)
            tasks = study.inventory(scenes, eligible)["tasks"]
            cfg = dict(
                study=study.STUDY,
                version="sealed-loop-v3",
                caps=study.CAPS,
                pilot=True,
                ollama={"tag": study.MODEL},
                design="frames",
                interval=0,
                campaign=study.NAME,
                writers=[study.WRITER],
                size=2,
                rounds=4,
                offline=False,
                identity="stub",
                quality=legacy.VERSION,
            )
            root = study.ROOT / "campaigns" / study.NAME
            root.mkdir(parents=True)
            start = time.time()
            for n, expected in [(1, 0), (2, 2)]:
                bus = research_transport.Transport(root, cfg, start + 7200)
                self.assertEqual(bus.daily_folder, Path(tmp) / "_daily_local")
                self.assertEqual(loop.run(bus, Exclusion(), scenes, tasks, [], start), expected)
                status = read_json(root / loop.PUBLIC)
                self.assertEqual(status["usage"], dict(writer=4 * n, research=2 * n))
                self.assertEqual(status["round"], n)
                self.assertFalse(status["pending"])
                self.assertEqual(status["mode"], "exploration_mode")
                self.assertEqual(status["plateau"], [])
                self.assertEqual(status["dispatch"]["verified_dispatches"], 6 * n)
                folder = root / f"round-{n:06}"
                self.assertEqual(
                    read_json(folder / "panel.json")["content"]["tasks"], tasks[2 * n - 2 : 2 * n]
                )
                self.assertFalse(read_json(folder / "report.json")["next"]["shortlist"])
                if n == 1:
                    self.assertEqual(status["checkpoint"], 1)
                    session = bus.daily_folder / "session.json"
                    saved = read_json(session)
                    broken = copy.deepcopy(saved)
                    broken["attempts"].pop(next(iter(broken["attempts"])))
                    write_json(session, broken)
                    with self.assertRaisesRegex(Pause, "delivery"):
                        study.preflight(bus, 2)
                    write_json(session, saved)
            self.assertTrue((root / "STOP").exists())
            self.assertIn(status["reason"], ("zero_faithful_yield", "repeated_echo"))
            with self.assertRaisesRegex(Pause, "operator"):
                bus.check()
