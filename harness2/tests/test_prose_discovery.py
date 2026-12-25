"""New sealed research loop acceptance tests, no network dispatch."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from scripts import research_branches as b, research_editor as ed, research_evidence as ev
from scripts import research_split as split
from scripts.prose_common import read_json, write_json
from scripts.research_transport import Transport


def row(gate, rich=None, ratio=0, **extra):
    comp = dict(decision="Tie", delta=0, material_win=False, protected_regression=False)
    comparisons = {"draft": comp} if gate == "passed" else {}
    return dict(
        judge=dict(gate=gate, comparisons=comparisons, reason="minimum_edit"),
        result=dict(
            llm_calls=1, outcome="rewrite", diagnostics=rich or {}, raw_edit=ratio, accepted=1, selected=2
        ),
        edit_ratio=ratio,
        **extra,
    )


class Split(TestCase):
    def test_transitive(self):
        sep = split.Separation()
        a = "The old man went to the other house."
        sep.add(0, [a])
        sep.add(1, [a], group="paper")
        sep.add(2, ["unique"], group="paper")
        sep.exclude("audit", a + " And that was that.")
        self.assertIn("audit", sep.banned[sep.root(2)])
        text, n = split.mask_passages(a, set(split.keys(split.norm(a).split())))
        self.assertEqual(n, 8)
        self.assertNotIn("house", text)


class Learning(TestCase):
    def test_matched(self):
        a = {0: row("skipped"), 1: row("passed"), 2: row("fidelity"), 3: row("skipped")}
        z = {0: row("fidelity"), 1: row("fidelity"), 2: row("skipped"), 3: row("skipped")}
        r = b.compare(a, z)
        self.assertEqual((r["new_failure"], r["matched_regression"], r["unpaired_skip"]), (1, 1, 2))
        self.assertTrue(r["harm"])
        self.assertFalse(r["research"])
        for gate in ("fidelity", "fidelity_uncertain"):
            self.assertTrue(b.compare({0: row("skipped")}, {0: row(gate)})["new_failure"])

    def test_reversible(self):
        st = b.initial(ed.LIGHTNING)
        a = {i: row("skipped") for i in range(2)}
        c = {i: row("skipped", dict(complete_replies=1)) for i in range(2)}
        arms = dict(base=ed.BASE, challenger=ed.BASE | dict(temperature=0.4))
        after, act, _, _ = b.advance(st, arms, dict(base=a, challenger=c), dict(branch=st["active"]), [])
        self.assertEqual(act, "explore")
        self.assertEqual(after["previous"], st["active"])
        self.assertIsNone(after["pending"])
        z = {0: row("fidelity"), 1: c[1]}
        undo, act, _, _ = b.advance(
            after,
            dict(arms, monitor=ed.BASE),
            dict(monitor=a, base=z, challenger=a),
            dict(branch=after["active"]),
            [],
        )
        self.assertEqual(act, "rollback")
        self.assertEqual(undo["active"], st["active"])
        self.assertFalse(b.compare(a, {**c, 0: row("passed", control_regression=True)})["research"])

    def test_diagnostic_privacy(self):
        r = row("fidelity", dict(complete_replies=1, cross_span_copy=1, validator_vetoes=dict(length=2)))
        r["judge"]["story_audit"] = dict(
            findings=dict(
                introduced=[dict(axis="intent", effect="SECRET")], unresolved=[dict(axis="quantity")]
            )
        )
        s = b.summarize(1, "base", {0: r, 1: row("fidelity_uncertain"), 2: row("skipped")})
        self.assertNotIn("SECRET", str(s))
        self.assertEqual(s["validator_vetoes"], {"length": 2})
        self.assertEqual(s["fidelity_failures"]["introduced"], {"intent": 1})
        self.assertEqual(s["fidelity_failures"]["inherited"], {"quantity": 1})
        self.assertEqual(s["fidelity_uncertain"], 1)
        self.assertEqual(s["skipped_reasons"], {"minimum_edit": 1})

    def test_real_copy_accounting(self):
        bus = SimpleNamespace(config={"writers": [ed.LIGHTNING]}, write=lambda *a: "[P1] The bell rang.")
        with (
            patch.object(ed.revision, "request", return_value=([(0, 14)], "", 0)),
            patch.object(ed, "choose", side_effect=lambda _, items, *args: list(range(len(items)))),
        ):
            result = ed.execute(bus, "dev/fixture", dict(ai_draft="The bell rang."), ed.BASE)
            self.assertEqual(result["diagnostics"]["echo_targets"], 1)
            self.assertEqual(result["diagnostics"]["validator_vetoes"], {})
            bus.write = lambda *a: "[P1] unfinished"
            result = ed.execute(bus, "dev/fixture", dict(ai_draft="The bell rang."), ed.BASE)
            self.assertEqual(result["diagnostics"]["malformed_or_truncated_replies"], 1)

    def test_no_credit_for_turning_a_cpu_abstention_into_writer_echo(self):
        a = {i: row("skipped") for i in (1, 2)}
        for r in a.values():
            r["result"]["llm_calls"] = 0
        c = {i: row("skipped", dict(complete_replies=1, echo_targets=1)) for i in a}
        self.assertFalse(b.compare(a, c)["research"])

    def test_program_and_method_must_compose(self):
        from scripts import research_systems as methods

        st = b.initial(ed.LIGHTNING)
        base = st["active"]["editor"]
        bus = SimpleNamespace(
            config={"writers": [ed.LIGHTNING]}, research=lambda *_: '{"merge":["probe","challenger"]}'
        )
        index = SimpleNamespace(check=lambda x: x)
        cpu = methods.switch(base, "paradigm", "classifier")
        arms = dict(base=base, probe=base | dict(selection="long"), challenger=cpu)
        self.assertIsNone(b.compose(bus, index, arms, []))
        arms["probe"] = base | dict(program="def transform(view): return default(view)")
        self.assertEqual(b.compose(bus, index, arms, []), cpu | dict(program=arms["probe"]["program"]))

    def test_new_families(self):
        for method in ("slots", "whole_passage", "two_pass"):
            refs = [dict(id="a" * 20, family=method), dict(id="b" * 20, family="hybrid")]
            items = [ev.memory._lesson(str(i), "test lesson", [c["id"]], "hurt") for i, c in enumerate(refs)]
            records = [dict(id=str(i), citations=[refs[i]], lessons=[item]) for i, item in enumerate(items)]
            self.assertEqual(ev.memory.retrieve(None, method, 1, records=records)[0]["cue"], "0")

    def test_dispatch(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            attempts = {
                i: dict(status=k) for i, k in enumerate(["pending", "preflight", "refused", "verified"])
            }
            write_json(root / "reservations.json", dict(attempts=attempts))
            stats = Transport.dispatch_counts(SimpleNamespace(ledger=SimpleNamespace(root=root)))
            self.assertEqual(stats["in_flight_reservations"], 2)
            self.assertEqual(stats["completed_dispatches"], 2)
            self.assertEqual(stats["refused_dispatches"], 1)

    def test_procedure_replay(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            index = SimpleNamespace(check=lambda v: v)
            data = dict(
                source="verified",
                citations=[dict(id="a" * 20, family="hybrid")],
                lessons=[ev.memory._lesson("echo", "Measure echoes", ["a" * 20], "hurt")],
            )
            ev.publish(root, index, data)
            ev.publish(root, index, data)
            self.assertEqual(len(ev.retrieve(root, index)), 1)
            f = root / "verified.json"
            corrupt = read_json(f)
            corrupt["entries"][0]["payload"]["lessons"][0]["cue"] = "tampered"
            write_json(f, corrupt)
            with self.assertRaises(ValueError):
                ev.retrieve(root, index)


class Authority(TestCase):
    def score(self, w=0.3, c=0.5, s=0.4, h=0.2, passed=True, ratio=1):
        from scripts.research_signals import combine

        return combine(
            dict(length_ratio=ratio, antislop_delta=s, style_continuity_delta=h), w, c, faithful=passed
        )

    def test_multisignal(self):
        self.assertTrue(self.score(c=0)["win"])
        self.assertFalse(self.score(w=1, c=0, h=0, s=0)["win"])
        self.assertFalse(self.score(w=1, c=0.5, h=-0.5)["eligible"])
        self.assertFalse(self.score(w=None)["eligible"])
        self.assertFalse(self.score(passed=False)["eligible"])
        self.assertIsNone(self.score(passed=False)["quality_gain"])
        self.assertLess(self.score(ratio=0.8)["quality_gain"], self.score()["quality_gain"])

    def test_provisional_only_on_confirmation(self):
        state = b.initial(ed.LIGHTNING)
        arms = dict(
            base=state["active"]["editor"], challenger=state["active"]["editor"] | dict(temperature=0.4)
        )

        def panel(start, quality):
            before = {i: row("skipped") for i in (start, start + 1)}
            after = {i: row("passed", ratio=0.12, quality=quality) for i in before}
            for r in after.values():
                r["judge"]["comparisons"]["draft"].update(decision="candidate", material_win=True, delta=0.5)
            return dict(base=before, challenger=after)

        plan = dict(branch=state["active"])
        st, act, _, _ = b.advance(state, arms, panel(1, self.score()), plan, [])
        self.assertIsNotNone(st["pending"])
        self.assertEqual(st["active"], state["active"])
        proposed, act, _, _ = b.advance(
            st, arms, panel(3, self.score()), dict(branch=st["pending"]), [], True
        )
        self.assertEqual(act, "provisional")
        self.assertEqual(proposed["previous"], state["active"])
        for quality in (self.score(w=-1), self.score(h=-1), self.score(s=-1)):
            rejected, _, _, _ = b.advance(st, arms, panel(3, quality), plan, [], True)
            self.assertEqual(rejected["active"], state["active"])

    def test_budgets_and_prompt_scope(self):
        from scripts.research_systems import switch, connected, SUPPLEMENT

        base = ed.BASE | SUPPLEMENT
        for method, n in dict(algorithmic=0, classifier=0, hybrid=1, whole_passage=1, two_pass=2).items():
            e = switch(base, "paradigm", method)
            self.assertEqual(ed.check_recipe(e, [ed.LIGHTNING])["calls"], n)
            with self.assertRaises(ValueError):
                ed.check_recipe(e | dict(calls=3), [ed.LIGHTNING])
        prompt, _ = connected(
            dict(ai_draft="Rain.", context_before="Fog.", human_gold="SECRET", outline=["Rain falls."]),
            "recast",
        )
        self.assertNotIn("SECRET", prompt)
        self.assertIn("Fog.", prompt)
        self.assertIn("Rain falls.", prompt)

    def test_two_pass_scope(self):
        from scripts.research_systems import SUPPLEMENT, switch

        prompts = []

        def write(task, recipe, prompt, words, n):
            prompts.append(prompt)
            return [
                "Our little boat drifted away from the dock.",
                "Our little blue boat drifted away from the dock.",
            ][n]

        bus = SimpleNamespace(config={"writers": [ed.LIGHTNING]}, write=write)
        recipe = switch(ed.BASE | SUPPLEMENT, "paradigm", "two_pass")
        r = ed.execute(
            bus,
            "dev/fake",
            dict(ai_draft="Our blue boat drifted away from the dock.", context_before="Day broke."),
            recipe,
        )
        self.assertEqual(r["llm_calls"], 2)
        self.assertIn("blue", r["rewritten_text"])
        self.assertIn("prior_prose", prompts[1])
        self.assertIn("Day broke.", prompts[1])

    def test_versioned_fidelity_controls(self):
        from scripts.research_pilot import controls

        c = list(controls())
        self.assertEqual(len(c), 9)
        self.assertEqual(sum(x["expected"] == "fidelity" for x in c), 6)
        self.assertTrue(all(900 <= len(x["scene"]["context_before"].split()) <= 1100 for x in c))


class Host(TestCase):
    def setUp(self):
        import os

        if not os.environ.get("HARNESS_VERIFY_PORTFOLIO"):
            self.skipTest("Requires host Bubblewrap and locked local portfolio")

    def test_infinitive_survives_condensation(self):
        from scripts.research_cpu import run
        draft = "She made an attempt to stay still in order to hear the sound."
        result = run("", dict(action="rewrite", method="algorithmic", draft=draft))
        self.assertEqual(result, "She tried to stay still to hear the sound.")

    def test_worker_mounts(self):
        from scripts.research_cpu import run

        source = """def transform(view):
    import socket,os,regex,numpy
    from pathlib import Path
    assert not Path('/home/imarg').exists() and not Path('/confirm.json').exists()
    assert not Path('/eval').exists() and not Path('/explore.json').exists()
    assert not Path('/benchmark_data').exists() and not Path('/auth').exists()
    assert not any('KEY' in k for k in os.environ)
    for path in (Path('/fit.json'), next(Path('/reference_pool').glob('*.txt')),Path('/profiles.json')):
        try:
            path.open('r+')
        except OSError:
            continue
        raise ValueError('Writable mount')
    try:
        socket.socket()
    except OSError:
        return [len(list(Path('/reference_pool').glob('*.txt'))),float(numpy.random.random())]
    raise ValueError('Network allowed')"""
        result = run(source, {})
        self.assertEqual(result[0], 26)
        self.assertEqual(run(source, {}), result)

    def test_track_a_and_archive_links(self):
        from scripts.research_data import panel, verify_release
        from scripts.sealed_exclusion import Exclusion

        verify_release()
        for source in ("lamp", "iterater-doc", "iterater-sent", "helpsteer3"):
            scenes, a, b = panel(source)
            self.assertGreaterEqual(len(b), 2)
            self.assertFalse(set(a) & set(b))
            self.assertFalse({scenes[t]["book"] for t in a} & {scenes[t]["book"] for t in b})
            self.assertTrue(all("after" not in r and "human_gold" not in r for r in scenes.values()))
            self.assertTrue(all(t == "dev/edit-" + scenes[t]["book"] for t in a + b))
        with TemporaryDirectory() as d:
            index = Exclusion()
            ev.seed(Path(d), index)
            self.assertEqual(len(ev.retrieve(Path(d), index)), 3)
