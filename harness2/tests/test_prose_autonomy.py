"""Synthetic and temporary state only. No provider, release, book, or real response."""

import json
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from scripts import research_autonomy as policy
from scripts import research_branches as branches
from scripts import research_decision, research_policy
from scripts import research_editor as editor
from scripts import research_loop as loop
from scripts.prose_common import read_json, write_json
from scripts.research_cases import digest
from scripts.research_ledger import Ledger, Pending
from scripts.research_transport import Pause, Transport


class Reservations(TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        caps = dict(writer=4, judge=4, research=4, repair=0)
        self.book = Ledger(self.root, "fixture", caps, caps)
        self.send = Mock(return_value="done")

    def request(self, name, **kwargs):
        return self.book.call(
            "base",
            name,
            "design",
            "fake",
            {},
            "fixture",
            0,
            "research",
            self.send,
            kwargs.get("validator", bool),
        )

    def test_ambiguous_blocks_other_slots(self):
        self.send.side_effect = [TimeoutError(), "must not run"]
        with self.assertRaises(TimeoutError):
            self.request("original")
        with self.assertRaises(Pending):
            self.request("different")
        self.assertEqual(self.send.call_count, 1)

    def test_partial_ledger_does_not_resend_or_replenish(self):
        self.request("original")
        file = self.root / "reservations.json"
        doc = read_json(file)
        doc["attempts"].clear()
        write_json(file, doc)
        for name in ("original", "different"):
            with self.assertRaises(Pending):
                self.request(name)
            self.assertEqual(self.send.call_count, 1)
        file.unlink()
        with self.assertRaises(Pending):
            self.request("different")
        self.assertEqual(self.send.call_count, 1)

    def test_saved_delivery_can_be_reconciled_before_next(self):
        with self.assertRaises(InterruptedError):
            self.request("one", validator=Mock(side_effect=InterruptedError))
        with self.assertRaises(Pending):
            self.request("two")
        self.assertEqual(self.request("one"), "done")
        self.assertEqual(self.request("two"), "done")
        self.assertEqual(self.send.call_count, 2)


def status(kind):
    h = dict(
        arm="challenger",
        assigned=2,
        fidelity=0,
        uncertain=0,
        skips=0,
        errors=0,
        wins=0,
        losses=0,
        quality_wins=2,
        literary=2,
        retained=0.2,
        applied_edits=2,
        echo_targets=0,
        malformed_or_truncated_replies=0,
    )
    match = dict(gain=0, harm=False, failed=False, research=False)
    if kind == "lead":
        h.update(wins=1)
        match.update(gain=1)
    if kind == "engineering":
        match.update(research=True)
    if kind == "lost":
        h.update(losses=1)
    if kind == "missing":
        h.update(literary=0, errors=2)
        match.update(failed=True)
    if kind == "harm":
        h.update(wins=1, fidelity=1)
        match.update(gain=1, harm=True)
    if kind == "skip":
        h.update(literary=0, no_target=2, skips=2)
        match.update(failed=True)
    if kind == "malformed":
        h.update(literary=0, malformed_or_truncated_replies=2, applied_edits=0, skips=2)
        match.update(failed=True)
    return dict(
        history=[h | dict(arm=x, wins=2) for x in ("base", "incumbent", "monitor")] + [h],
        comparison={"challenger": match},
        next={"pending": None},
    )


class ResearchEvidence(TestCase):
    def test_control_and_proxy_do_not_buy_rounds(self):
        seq = [status("tie"), status("engineering")] * 3
        self.assertIsNone(policy.boundary(seq[:5], available=50, size=2)[0])
        reason, c = policy.boundary(seq, available=50, size=2)
        self.assertEqual(reason, "indistinguishable")
        self.assertEqual((c["procedural"], c["wins"], c["quality_wins"]), (3, 0, 12))
        self.assertEqual(policy.boundary([status("lost")] * 6, available=40, size=2)[0], "plateau")

    def test_ambiguity_or_no_targets_not_a_loss(self):
        for kind, expected in [
            ("missing", "measurement"),
            ("skip", "no_opportunity"),
            ("malformed", "no_review"),
        ]:
            reason, c = policy.boundary([status(kind)] * 6, available=20, size=2)
            self.assertEqual((reason, c["losses"]), (expected, 0))
        self.assertEqual(policy.boundary([status("tie")], available=3, size=2)[0], "panel_exhausted")

    def test_lead_at_last_opportunity_and_harm(self):
        seq = [status("tie")] * 5
        self.assertEqual(policy.boundary(seq + [status("lead")], available=12, size=2)[0], "challenge")
        self.assertNotEqual(
            policy.boundary(seq + [status("harm")], available=12, size=2)[0], "challenge"
        )
        bad = status("lead")
        bad["history"][-1]["qualified"] = 0
        self.assertFalse(policy.evidence(bad)["leads"])
        bad["next"]["pending"] = {"branch": "incumbent"}
        self.assertEqual(policy.boundary([bad], available=12, size=2)[0], "confirmation_unavailable")

    def test_selection_precondition(self):
        h = status("tie")["history"][-1]
        roles = [h, h | dict(arm="probe")]
        self.assertTrue(policy.useful_pair(roles, ["probe"], ["challenger"]))
        self.assertFalse(
            policy.useful_pair([r | dict(fidelity=1) for r in roles], ["probe"], ["challenger"])
        )
        self.assertFalse(
            policy.useful_pair([roles[0], roles[1] | dict(literary=0)], ["probe"], ["challenger"])
        )

    def test_cosmetic_relabelling_does_not_change_mechanism(self):
        base = branches.initial("fixture")["active"]["editor"]
        a = base | dict(selector="def decide(view):\n return [0]")
        b = base | dict(selector="def decide(view):\n    return [ 0 ] # rename")
        self.assertNotEqual(digest(a), digest(b))
        self.assertEqual(policy.mechanism(a), policy.mechanism(b))
        proposal = json.dumps(
            dict(
                hypothesis="Entirely new name",
                proposals=dict(selector=b["selector"], instruction="voice"),
            )
        )
        accepted, removed = policy.filter_options(proposal, base, {policy.mechanism(a)})
        self.assertEqual(json.loads(accepted)["proposals"], {"instruction": "voice"})
        self.assertEqual(removed, [policy.mechanism(a)])
        self.assertEqual(policy.filter_options(proposal, base, set()), (proposal, []))
        self.assertNotEqual(
            policy.mechanism(a), policy.mechanism(a | dict(selector=a["selector"] + " + [1]"))
        )
        self.assertNotEqual(policy.mechanism(a), policy.mechanism(a | dict(temperature=0.65)))


class Driver(TestCase):
    """Real call ledger, decisions, policies, reflection store, sealed reports and replay.

    Replace only the provider, corpus seed, sandbox selector and prose scoring with deterministic fixtures.
    """

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "fixture"
        self.start = time.time()
        self.index = SimpleNamespace(check=lambda v: v)
        self.explore = [f"dev/fixture-{i}" for i in range(16)]
        self.scenes = {
            k: dict(
                ai_draft="At dawn the bell rang. " + str(i),
                book=str(i),
                revision=digest(i),
                tier="poor",
                control=False,
                unavailable=False,
            )
            for i, k in enumerate(self.explore)
        }
        self.scenes["control"] = dict(ai_draft="The house stood still.", control=True, unavailable=True)
        self.cfg = dict(
            offline=True,
            version=loop.VERSION,
            writers=["fixture"],
            judge=Transport.model,
            quality="fixture",
            caps=dict(research=50, writer=80, judge=80),
            identity="fixture",
            rounds=8,
            first="auto",
            daily=80,
            wall=120,
            interval=0,
            heldout="unavailable",
            promotion=False,
            autonomy=policy.VERSION,
            reserve=digest([]),
            explore=digest(self.explore),
            campaign="fixture",
            size=2,
        )
        self.cfg["enrollment"] = policy.enrollment(self.scenes, self.explore)
        self.requests = []
        self.options = lambda n: dict(
            temperature=round(0.2 + 0.05 * n, 2), selection="long" if n == 1 else "broad"
        )
        self.pattern = "alternating"
        self.lessons = []
        self.gain = None

    def fake(self, stage, prompt, settings):
        self.requests.append([self.bus.round, self.bus.arm, stage])
        if stage.startswith("propose"):
            self.lessons.append(len(json.loads(prompt.splitlines()[-1])["lessons"]))
            return json.dumps(
                dict(
                    hypothesis="test",
                    proposals=self.options(self.bus.round),
                    decision=research_decision.DECISION_SOURCE,
                    policy=research_policy.POLICY_SOURCE,
                )
            )
        if stage == "compose":
            return '{"merge":[]}'
        if stage == "reflect":
            return "[]"
        if stage.startswith(("prose-", "fidelity-")):
            return "synthetic placeholder"
        raise AssertionError(stage)

    def simulated(self, bus, folder, arm, recipe, scenes, panel, identity, progress):
        bus.arm = arm
        out = {}
        for i, t in enumerate(panel):
            bus.check()
            bus.write(t, recipe, "fixture", 13, 0)
            changed = bus.round % 2 == 0 or self.pattern == "tie"
            gain = arm == "challenger" and bus.round == self.gain and not i
            passed = gain or changed
            if passed:
                bus.call("fixture", None, "fiction-" + str(i) + "-json-1")
            c = dict(
                delta=1.0 if gain else 0.0,
                material_win=gain,
                decision="candidate" if gain else "Tie",
                protected_regression=False,
            )
            row = dict(
                task=t,
                judge=dict(
                    gate="passed" if passed else "skipped",
                    reason="echo",
                    comparisons={"draft": c} if passed else {},
                ),
                quality=dict(eligible=True, win=True, quality_gain=0.82),
                edit_ratio=0.12 if passed else 0.0,
                result=dict(
                    outcome="rewrite" if passed else "unchanged",
                    llm_calls=1,
                    accepted=int(passed),
                    selected=1,
                    raw_edit=0.16,
                    diagnostics=dict(echo_targets=int(not passed), complete_replies=1),
                ),
            )
            progress(row)
            out[t] = row
        return out

    def make(self, cls=policy.GuardedTransport):
        self.bus = cls(self.root, self.cfg, self.start + self.cfg["wall"], self.fake)
        return self.bus

    def exercise(self, guarded=True):
        if not (self.root / "loop.json").exists():
            write_json(self.root / "loop.json", dict(started=self.start, contract=self.cfg))
        self.make(policy.GuardedTransport if guarded else Transport)
        with (
            patch.object(loop.evidence, "seed"),
            patch.object(editor, "evaluate_arm", self.simulated),
            patch.object(
                research_policy,
                "loop_select",
                side_effect=lambda a, b, d: next(
                    k for k in ("temperature", "instruction", "selection", "selector") if k in d
                ),
            ),
        ):
            if guarded:
                return self.bus.run(self.index, self.scenes, self.explore, self.start)
            return loop.run(self.bus, self.index, self.scenes, self.explore, [], self.start)

    def test_six_screen_rule_in_core_loop(self):
        result = self.exercise()
        self.assertEqual((result["reason"], result["rounds"]), ("indistinguishable", 6))
        self.assertEqual(max(i for i, _, _ in self.requests), 6)
        self.assertTrue(self.lessons[1])
        self.assertTrue((self.root / "STOP").exists())
        self.assertTrue((self.root / "round-000001/admission.json").exists())
        self.assertNotIn([1, "design", "compose"], self.requests)
        self.assertIn([2, "design", "compose"], self.requests)
        self.assertEqual(read_json(self.root / "autonomy.json")["receipt"], digest(result))
        with self.assertRaises(Pause):
            self.make()
        (self.root / "STOP").unlink()
        with self.assertRaises(Pause):
            self.make()

    def test_comparison_path_runs_until_round_cap_without_policy(self):
        del self.cfg["autonomy"]
        self.assertEqual(self.exercise(False), 0)
        self.assertEqual(max(i for i, _, _ in self.requests), 8)
        self.assertIn([1, "design", "compose"], self.requests)

    def test_distinct_experiment_after_repetition(self):
        self.options = lambda n: (
            dict(temperature=0.4, instruction="voice") if n == 3 else dict(temperature=0.4)
        )
        self.cfg["rounds"] = 3
        self.pattern = "tie"
        out = self.exercise()
        self.assertEqual(out["tried"], ["temperature", "temperature", "instruction"])
        self.assertEqual(
            len(read_json(self.root / "round-000003/admission.json")["propose"]["removed"]), 1
        )

    def test_no_cycling_exposed_material(self):
        self.explore = self.explore[:4]
        self.cfg["explore"] = digest(self.explore)
        self.cfg["enrollment"] = policy.enrollment(self.scenes, self.explore)
        r = self.exercise()
        self.assertEqual((r["reason"], r["rounds"]), ("panel_exhausted", 2))

    def test_late_result_retained_for_challenge(self):
        self.gain = 6
        r = self.exercise()
        self.assertEqual((r["reason"], r["rounds"]), ("challenge", 6))
        self.assertEqual(len(r["leads"]), 1)
        self.assertFalse(r["promotion"])

    def test_budget_and_clock(self):
        self.cfg["caps"]["research"] = 2
        r = self.exercise()
        self.assertEqual(r["reason"], "budget")
        self.assertEqual(r["spent"]["research"], 2)
        with self.assertRaises(Pause):
            self.make()

    def test_no_accepting_any_unbound_config(self):
        del self.cfg["autonomy"]
        with self.assertRaises(ValueError):
            self.make()

    def test_controlled_inputs_bound_before_calls(self):
        self.cfg["enrollment"] = policy.enrollment(self.scenes, self.explore)
        self.scenes[self.explore[2]]["context_before"] = "Changed after binding"
        with self.assertRaises(ValueError):
            self.exercise()
        self.assertEqual(self.requests, [])

    def test_lost_accounting_blocks_new_campaign_in_place(self):
        write_json(self.root / loop.PUBLIC, {"usage": {"writer": 1}})
        with self.assertRaises(Pause):
            self.exercise()
        self.assertEqual(self.requests, [])

    def test_operator_interrupt_replay(self):
        original = self.fake

        def signal_stop(stage, prompt, settings):
            if stage == "propose":
                self.bus.stopping = True
            return original(stage, prompt, settings)

        self.fake = signal_stop
        r = self.exercise()
        self.assertEqual(r["reason"], "operator")
        self.assertEqual(r["spent"], {"research": 1})
        with self.assertRaises(Pause):
            self.exercise()

    def test_safety_stop_from_ancestor(self):
        (self.root.parent / "STOP").touch()
        with self.assertRaises(Pause):
            self.exercise()
        self.assertEqual(self.requests, [])

    def test_reject_all_repeats_before_echoing_correction_budget(self):
        self.options = lambda n: dict(temperature=0.45)
        self.pattern = "tie"
        result = self.exercise()
        self.assertEqual(result["reason"], "repeat")
        self.assertEqual(result["rounds"], 2)
        self.assertEqual(len([r for r in self.requests if r[0] == 3]), 2)
        self.assertTrue((self.root / "STOP").exists())

    def test_wall_bound_does_not_move_on_restart(self):
        self.start -= 200
        self.assertEqual(self.exercise()["reason"], "wall")
        self.start = time.time()
        with self.assertRaises(Pause):
            self.exercise()
        self.assertEqual(self.requests, [])

    def test_unsettled_session_is_closed_instead_of_replayed(self):
        write_json(self.root / "loop.json", dict(started=self.start, contract=self.cfg))
        bus = self.make()
        with self.assertRaises(TimeoutError):
            bus.ledger.call(
                "base",
                "example",
                "propose",
                "fixture",
                {},
                "original",
                0,
                "research",
                Mock(side_effect=TimeoutError),
                bool,
            )
        r = self.exercise()
        self.assertEqual((r["reason"], r["spent"]), ("delivery", {"research": 1}))
        self.assertEqual(self.requests, [])

    def test_fixed_ledger_and_no_repeat_after_bad_answer(self):
        self.fake = Mock(side_effect=RuntimeError("broken synthetic worker"))
        with self.assertRaises(RuntimeError):
            self.exercise()
        with self.assertRaises(Pause):
            self.exercise()
        self.assertEqual(self.fake.call_count, 1)
        self.assertEqual(read_json(self.root / "autonomy.json")["content"]["reason"], "delivery")

    def test_interruption_between_pause_and_terminal_record(self):
        write_json(self.root / loop.PUBLIC, dict(action="pause", reason="operator", usage={}))
        result = self.exercise()
        self.assertEqual(result["reason"], "operator")
        self.assertFalse(self.requests)

    def test_restart_replays_committed_round_without_redispatch(self):
        self.cfg["rounds"] = 3
        with patch.object(policy.GuardedTransport, "_close", side_effect=SystemExit(1)):
            with self.assertRaises(SystemExit):
                self.exercise()
        before = list(self.requests)
        self.assertEqual(self.exercise()["rounds"], 3)
        self.assertEqual(self.requests, before)

    def test_frozen_grant_cannot_be_extended(self):
        write_json(self.root / "loop.json", dict(started=self.start, contract=self.cfg))
        self.cfg["caps"]["research"] += 1
        with self.assertRaises(ValueError):
            self.make()
        self.assertFalse(self.requests)


class Opportunities(TestCase):
    def test_only_pilot_can_expand_pool_and_cap_output(self):
        body = " ".join(
            f"Along the platform at gate {i} a boy in a wool coat carried a green box."
            for i in range(19)
        )
        recipe = branches.initial("fixture")["active"]["editor"]

        def run(profile, select):
            sent = []

            def writer(task, r, prompt, words, n):
                spans = json.loads(prompt.split("\n\n")[-1])["targets"]
                sent.extend(spans.values())
                return "\n".join(f"[{k}] {v}" for k, v in spans.items())

            def options(code, items, calls=0):
                return select(items) if items and not calls else list(range(len(items)))

            bus = SimpleNamespace(config=profile, write=writer)
            with patch.object(editor, "choose", side_effect=options):
                result = editor.execute_slots(bus, "dev/fixture", dict(ai_draft=body), recipe)
            return result, sent

        def all_items(items):
            return list(range(len(items)))

        ordinary, empty = run({}, all_items)
        self.assertEqual((ordinary["outcome"], empty), ("no_target", []))
        self.assertEqual(run({"autonomy": policy.VERSION}, all_items)[1], empty)
        cfg = {"autonomy": policy.VERSION, "slot_profile": "ranked-three-v1"}
        trial, spans = run(cfg, all_items)
        self.assertEqual((trial["selected"], trial["diagnostics"]["pool_size"]), (3, 16))
        self.assertEqual(len(spans), 3)
        _, later = run(cfg, lambda items: [8, 12, 14, 15])
        self.assertIn("gate 8 ", later[0])
        self.assertIn("gate 14 ", later[-1])
        self.assertEqual(run(cfg, lambda items: [])[1], [])

    def test_profile_preserves_real_choice_but_blocks_hidden_costs(self):
        base = branches.initial("fixture")["active"]["editor"]
        safe = {"instruction": "voice", "selector": "def decide(view): return [3]"}
        proposed = {"program": "anything", "calls": 2, "paradigm": ["algorithmic", "two_pass"], **safe}
        original = json.dumps({"proposals": proposed})
        cleaned, removed = policy.filter_options(original, base, {}, slots=True)
        self.assertEqual(json.loads(cleaned)["proposals"], safe)
        self.assertTrue(removed)
        self.assertEqual(policy.filter_options(original, base, {}), (original, []))

    def test_late_refrain_is_reachable_and_splice_order_is_preserved(self):
        start = "\n\n".join(
            f"Over on platform {i} the clerk brought one more box down from the shelf."
            for i in range(22)
        )
        refrain = "You hold the bill there until she turns. You hold the bill there while she walks around the end of the table."
        draft = start + "\n\n" + refrain
        self.assertTrue(
            all(x < len(start) for x, y in editor.revision.request(draft, selection="broad")[0])
        )
        picked = policy.slot_pool(draft)
        self.assertEqual(len(picked), 16)
        self.assertGreater(picked[0][0], len(start))
        actual = []

        def respond(task, recipe, prompt, words, n):
            spans = json.loads(prompt.split("\n\n")[-1])["targets"]
            actual.extend(spans.values())
            return "\n".join(f"[{k}] {v}" for k, v in spans.items())

        bus = SimpleNamespace(
            config={"autonomy": policy.VERSION, "slot_profile": policy.SLOTS}, write=respond
        )
        with patch.object(
            editor, "choose", side_effect=lambda code, items, calls=0: list(range(len(items)))
        ):
            out = editor.execute_slots(
                bus, "dev/fixture", dict(ai_draft=draft), branches.initial("fixture")["active"]["editor"]
            )
        self.assertEqual(actual, [draft[x:y] for x, y in sorted(picked[:3])])
        self.assertEqual(out["rewritten_text"], draft)

    def test_same_effective_sites_make_a_selector_redundant_only_on_this_panel(self):
        data = ["First fixture.", "Second fixture."]
        calls = {("baseline", t): [0, 1, 2, 3] for t in data}
        calls.update({("different code", t): [0, 1, 2] for t in data})

        def fake(code, items):
            return calls[(code, items[0])]

        with (
            patch.object(editor, "choose", side_effect=fake),
            patch.object(policy, "slot_pool", return_value=[(0, 40)] * 4),
        ):
            self.assertTrue(policy.same_sites(data, "baseline", "different code"))
            calls["different code", data[1]] = [0, 1, 3]
            self.assertFalse(policy.same_sites(data, "baseline", "different code"))

    def test_protected_spans_cannot_become_writer_sites_or_be_duplicated(self):
        t = "The brown mare pulled across the road and stood still at the bottom of the hill."
        d = t + "\n\n" + "I saw the other gate swing shut behind us as the wind got up."
        lock = "brown mare"
        spans = {digest(d): [[d.index(lock), d.index(lock) + len(lock)]]}
        self.assertEqual(len(policy.slot_pool(d)), 2)
        allowed = policy.slot_pool(d, spans)
        self.assertEqual(len(allowed), 1)
        self.assertGreater(allowed[0][0], len(t))
        self.assertTrue(policy.locks_intact(d, d, spans))
        self.assertFalse(policy.locks_intact(d, d + " " + lock, spans))
        self.assertFalse(policy.locks_intact(d, d.replace(lock, "horse"), spans))
        with self.assertRaises(ValueError):
            policy.slot_pool(d, {"alien": []})

    def test_bad_selector_does_not_displace_a_live_alternative(self):
        base = branches.initial("fixture")["active"]["editor"]
        raw = json.dumps(
            {"proposals": {"instruction": "voice", "selector": "def decide(view): return [999]"}}
        )
        with patch.object(policy, "same_sites", side_effect=editor.EditorError(0)):
            masked, removed = policy.filter_options(raw, base, set(), slots=True, drafts=["Synthetic."])
        self.assertEqual(json.loads(masked)["proposals"], {"instruction": "voice"})
        self.assertEqual(len(removed), 1)
