"""No model, manuscripts, benchmark, credentials or real ledger. Inert replies only."""

import json
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from scripts import research_a1 as a1
from scripts import research_a1_review as review
from scripts import research_autonomy as guard
from scripts import research_branches as branches
from scripts import research_editor as editor
from scripts import research_loop as loop
from scripts import research_policy as policy
from scripts import research_transport as transport
from scripts import story_contract as story
from scripts import wqrm_shadow
from scripts.prose_common import read_json, write_json
from scripts.research_cases import digest
from scripts.research_transport import Pause, Transport


def ballot(pair, choice="equal", a="", b=""):
    return dict(
        ticket=pair["ticket"],
        choice=choice,
        confidence="medium",
        extent="line",
        offset="none",
        evidence=[dict(a=a, b=b, effect="A fixture change.")] if a else [],
    )


class Attribution(TestCase):
    def compare(self, x, y, excerpts, *, both_a=False, modify=None):
        packets = []

        def call(prompt, context, label):
            p = json.loads(prompt.splitlines()[-1])
            self.assertEqual(set(p), {"A", "B", "preceding", "ticket"})
            self.assertIsNone(context)
            left, right = excerpts[len(packets)]
            packets.append(p)
            if p["A"] != x:
                left, right = right, left
            vote = ballot(p, "A" if both_a or p["A"] == x else "B", left, right)
            if modify:
                vote.update(modify)
            return SimpleNamespace(text=json.dumps(vote))

        result = review.pair(SimpleNamespace(call=call), "Prior.", x, y, "binding")
        self.assertEqual(packets[0]["A"], packets[1]["B"])
        self.assertNotEqual(packets[0]["ticket"], packets[1]["ticket"])
        return result

    def test_cut_and_paragraph_break_can_be_attributed(self):
        for x, y in (
            ("He nodded.", "He nodded, in agreement."),
            ("It rang.\n\nWe waited.", "It rang. We waited."),
        ):
            with self.subTest(x=x):
                self.assertTrue(self.compare(x, y, [(x, y)] * 2)["material_win"])

    def test_no_credit_for_shared_text_different_edits_or_orientation(self):
        x, y = "Morning. I ran. Then I whispered.", "Morning. I walked. Then I yelled."
        pair = ("I ran", "I walked")
        cases = [
            ([("Morning.", "Morning.")] * 2, {}),
            ([pair, ("I whispered", "I yelled")], {}),
            ([pair] * 2, {"both_a": True}),
            ([pair] * 2, {"modify": {"confidence": "low"}}),
            ([pair] * 2, {"modify": {"offset": "cost"}}),
            ([pair] * 2, {"modify": {"ticket": "stale"}}),
            ([("ran", "missing")] * 2, {}),
        ]
        for quotes, opts in cases:
            with self.subTest(quotes=quotes, opts=opts):
                self.assertEqual(self.compare(x, y, quotes, **opts)["decision"], "unknown")
        self.assertEqual(self.compare(x, y, [pair] * 2)["decision"], "candidate")

    def test_identity_costs_zero(self):
        self.assertEqual(review.pair(None, "", "identical", "identical", "")["decision"], "identical")

    def test_move_witnesses_agree_only_for_one_unambiguous_word_in_one_sentence(self):
        x, y = "A long blade of green grass", "A blade of long green grass"
        quotes = [("A long blade", "A blade"), ("of green", "of long green")]
        vote = self.compare(x + ".", y + ".", quotes)
        self.assertEqual([v["sites"] for v in vote["votes"]], [[0], [1]])
        self.assertEqual(vote["moved_pairs"], [[0, 1]])
        self.assertTrue(vote["material_win"])
        duplicate = " beside a long nail."
        self.assertEqual(self.compare(x + duplicate, y + duplicate, quotes)["decision"], "unknown")
        cross = self.compare(
            "He quickly walked. She ran.",
            "He walked. She quickly ran.",
            [("He quickly walked", "He walked"), ("She ran", "She quickly ran")],
        )
        self.assertEqual(cross["decision"], "unknown")

    def test_thin_evidence_flags_a_letter_change_without_vetoing_a_cut(self):
        x = "She left the two blue chairs by the front door for her uncle to collect that night."
        y = x.replace("night", "light")
        vote = self.compare(x, y, [(x, y)] * 2)
        self.assertTrue(vote["review_quote"])
        self.assertAlmostEqual(vote["quote_changed_ratio"], 1 / len(x))
        cut = x.replace("two ", "")
        vote = self.compare(cut, x, [(cut, x)] * 2)
        self.assertTrue(vote["review_quote"])
        self.assertTrue(vote["material_win"])
        self.assertFalse(self.compare(cut, x, [("the blue", "the two blue")] * 2)["review_quote"])


def scene(n):
    text = (
        f"A key, marked {n}.\n\n"
        "He pressed his thumb against the window and traced the crooked line across it.\n\n"
        "The dog had dragged the wool blanket past the gate into the yard.\n\n"
        "Someone outside the flat had taken the loose bricks from the broken wall."
    )
    return dict(
        ai_draft=text,
        context_before="It was wet.",
        outline=["Preserve the key."],
        tier="poor",
        revision=digest(text),
        book=str(n),
        control=False,
        unavailable=False,
    )


def fake_plan(*, source_reviews=None):
    scenes = {f"dev/c{n}": scene(n) for n in range(6)}
    locks = {t: [[0, 5]] for t in scenes}
    panels = [list(scenes)[n : n + 2] for n in (0, 2, 4)]
    scenes["control"] = dict(control=True, unavailable=True, ai_draft="A light came on.")
    return dict(
        panels=panels,
        suitability=a1.inputs.panel(
            scenes,
            locks,
            {
                digest(a1.project_inputs(s, supplied_outline=s["outline"])): [
                    dict(mode="preserve", state="covered", witness="A key,")
                ]
                for s in scenes.values()
                if not s["control"]
            }
            if source_reviews is None
            else source_reviews,
        ),
        locks=locks,
        code="fixture",
        caps=a1.CAPS,
        wall_seconds=dict(discovery=2400, challenge=1200, total=3600),
    ), scenes


def isolated(source, view):
    # Do not execute any submitted Python in the unit-test process.
    if "items" in view:
        return list(range(len(view["items"])))
    return view["choices"][0] if "priority" in view else "quality"


class Slots(TestCase):
    def run_slots(self, action, attributed=True):
        data = dict(ai_draft=scene(0)["ai_draft"])
        cfg = dict(
            slot_profile=guard.SLOTS,
            autonomy=guard.VERSION,
            slot_locks={digest(data["ai_draft"]): [[0, 5]]},
        )

        def reply(task, recipe, prompt, count, index):
            self.assertEqual("or the bare word KEEP" in prompt, attributed)
            self.assertEqual("Do not return it unchanged" in prompt, not attributed)
            return action(json.loads(prompt.split("\n\n", 1)[1])["targets"])

        bus = SimpleNamespace(config=cfg, attributed=attributed, write=reply)
        with patch.object(policy, "isolated", isolated):
            return editor.execute_slots(
                bus, "dev/x", data, branches.initial(story.JUDGE)["active"]["editor"]
            )

    def test_keep_echo_veto_and_legacy_are_distinct(self):
        def keep(t):
            return "\n".join(f"[{k}] KEEP" for k in t)

        result = self.run_slots(keep)
        self.assertEqual(result["outcome"], "keep")
        self.assertEqual(result["diagnostics"]["explicit_keep"], 3)
        for k in ("rejected_targets", "echo_targets", "malformed_or_truncated_replies"):
            self.assertEqual(result["diagnostics"][k], 0)
        self.assertEqual(self.run_slots(keep, attributed=False)["outcome"], "invalid")
        echo = self.run_slots(lambda t: "\n".join(f"[{k}] {v}" for k, v in t.items()))
        self.assertEqual(echo["outcome"], "veto")
        self.assertEqual(echo["diagnostics"]["echo_targets"], 3)
        bad = self.run_slots(lambda _: "[P1] KEEP\n[P1] KEEP\n[P3] KEEP")
        self.assertEqual(bad["outcome"], "invalid")
        self.assertEqual(bad["diagnostics"]["explicit_keep"], 0)

    def test_mixed_valid_and_kept_lines(self):
        result = self.run_slots(
            lambda t: "[P1] " + t["P1"].replace("pressed", "put") + "\n[P2] KEEP\n[P3] " + t["P3"]
        )
        self.assertEqual(result["diagnostics"]["kept_targets"], [2])
        self.assertEqual(result["diagnostics"]["echo_targets"], 1)
        self.assertEqual(result["accepted"], 1)
        self.assertLess(result["retained_edit"], story.MIN_EDIT)
        self.assertEqual(result["raw_edit"], result["retained_edit"])

    def test_metadata_is_aligned_and_only_used_when_enabled(self):
        draft = scene(0)["ai_draft"]
        seen = []

        def choose(source, view):
            seen.append(view)
            for item, meta in zip(view["items"], view["meta"], strict=True):
                self.assertEqual(item, draft[meta["start"] : meta["end"]])
                self.assertEqual(meta["words"], len(item.split()))
                self.assertEqual(set(meta), {"paragraph", "start", "end", "words"})
            return [0] if source == "base" else [1]

        with patch.object(policy, "isolated", choose):
            self.assertFalse(guard.same_sites([draft], "base", "other", structural=True))
        self.assertEqual(seen[0], seen[1])


class Comparison(TestCase):
    @staticmethod
    def row(text, vote, *, prior=None, score=10):
        comparisons = {"draft": {"decision": vote, "material_win": vote == "candidate"}}
        if prior:
            comparisons["base"] = {"decision": prior}
        return dict(
            result=dict(rewritten_text=text, outcome="rewrite"),
            judge=dict(gate="passed", comparisons=comparisons),
            wqrm_shadow=dict(status="ok", delta=score),
            quality=dict(win=score > 0, eligible=score > 0),
        )

    def test_both_edges_on_the_same_scene_are_required_even_with_a_proxy_win(self):
        base = {"one": self.row("baseline", "tie")}
        for draft, prior, expected in (
            ("candidate", "tie", "no_gain"),
            ("tie", "candidate", "no_gain"),
            ("candidate", None, "unmeasured"),
            ("candidate", "other", "loss"),
            ("candidate", "candidate", "gain"),
        ):
            with self.subTest(draft=draft, prior=prior):
                row = self.row("candidate", draft, prior=prior, score=-10 if expected == "gain" else 10)
                m = review.compare(base, {"one": row})
                self.assertEqual(m["outcomes"]["one"], expected)
                self.assertEqual(m["failed"], expected == "unmeasured")
                self.assertEqual(m["gain"], int(expected == "gain"))

    def test_only_the_exact_unchanged_obligation_is_shared(self):
        source = {"ai_draft": "A spare seat.\n\nShe offers the bowl.", "outline": ["He must taste it."]}
        finding = dict(
            axis="action",
            source="outline",
            source_quote="must taste",
            draft_quote="She offers the bowl.",
            revision_quote="She offers the bowl.",
        )

        def failed(text, *, item=finding, extra=None):
            row = self.row(text, "tie")
            issues = {k: [] for k in story.KINDS}
            issues["unresolved"] = [item]
            if extra:
                issues[extra] = [finding]
            audit = dict(findings=issues)
            row["judge"] = dict(
                gate="fidelity",
                story_audit=audit,
                comparisons={},
                unchanged_obligations=review._unchanged_obligations(source, text, audit),
            )
            return row

        base = {"x": failed("An empty seat.\n\nShe offers the bowl.")}
        other = "An unoccupied chair.\n\nShe offers the bowl."
        result = review.compare(
            base, {"x": failed(other, item=dict(finding, effect="Another wording."))}
        )
        self.assertEqual(result["outcomes"]["x"], "inherited")
        self.assertTrue(result["blocked"])
        self.assertFalse(result["new_failure"] or result["harm"])
        for row in (
            failed(other + " He refuses."),
            failed(other + " She offers the bowl."),
            failed(other, item=dict(finding, axis="causality")),
            failed(other, item=dict(finding, source_quote="taste it")),
            failed(other, extra="ambiguous"),
        ):
            uncertain = review.compare(base, {"x": row})
            self.assertTrue(uncertain["failed"])
            self.assertFalse(uncertain["harm"] or uncertain["gain"])
        self.assertEqual(
            review.compare(base, {"x": failed(other, extra="introduced")})["new_failure"], 1
        )

    def test_valid_reverse_split_is_distinct_from_missing_or_malformed_evidence(self):
        base = {"x": self.row("first", "tie")}
        challenger = self.row("other", "candidate")
        votes = [
            dict(order=0, vote="equal", sites=[], ticket="a", response="r1"),
            dict(order=1, vote="candidate", sites=[0], ticket="b", response="r2"),
        ]
        edge = dict(decision="unknown", votes=votes)
        challenger["judge"]["comparisons"]["base"] = edge
        result = review.compare(base, {"x": challenger})
        self.assertEqual(result["outcomes"]["x"], "inconclusive")
        self.assertTrue(result["blocked"])
        self.assertFalse(result["failed"] or result["harm"] or result["gain"])
        for alt in (
            dict(order=0),
            dict(vote="unable"),
            dict(sites=[]),
            dict(ticket="a"),
            dict(response=None),
        ):
            edge["votes"] = [votes[0], votes[1] | alt]
            self.assertTrue(review.compare(base, {"x": challenger})["failed"])

    def test_missing_evidence_or_accidental_restraint_never_transfer(self):
        for response in ("keep", "no_target", "invalid", "veto", "filter_keep"):
            negative = dict(judge=dict(gate="skipped"), result=dict(outcome=response))
            matched = dict(outcomes={"positive": "gain"}, failed=False, harm=False)
            self.assertEqual(
                review.transfer(matched, ["positive", "negative"], {"negative": negative})["transfer"],
                response in ("keep", "filter_keep"),
            )
            self.assertFalse(
                review.transfer(
                    matched | dict(failed=True), ["positive", "negative"], {"negative": negative}
                )["transfer"]
            )


class Preflight(TestCase):
    def setUp(self):
        self.data = a1.project_inputs(scene(0), supplied_outline=scene(0)["outline"])
        self.locks = [[0, 5]]
        self.record = dict(mode="preserve", state="covered", witness="A key,")

    def check(self, **changes):
        return a1.inputs.assess(self.data, self.locks, {digest(self.data): [self.record | changes]})

    def test_review_binds_to_source_and_excludes_host_locks(self):
        self.assertTrue(self.check()["ready"])
        records = {digest(self.data): [self.record]}
        for field in ("context_before", "outline", "ai_draft"):
            changed = self.data | {field: "Changed."}
            self.assertFalse(a1.inputs.assess(changed, self.locks, records)["ready"])
        no_outline = dict(ai_draft=self.data["ai_draft"])
        self.assertTrue(a1.inputs.assess(no_outline, [])["ready"])
        directive = 'Preserve these exact words in their original order: ["A key"]'
        self.assertTrue(a1.inputs.assess(dict(no_outline, outline=[directive]), self.locks)["ready"])
        self.assertFalse(a1.inputs.assess(dict(no_outline, outline=[directive]), [])["ready"])

    def test_outside_slots_ambiguous_and_locked_requirements_block(self):
        self.assertIn("locked_witness", self.check(state="repair")["reasons"])
        self.assertIn("outside_pool", self.check(state="missing", witness="marked 0.")["reasons"])
        self.assertFalse(self.check(mode="unclear")["ready"])
        self.assertFalse(self.check(witness="the")["ready"])
        self.assertFalse(self.check(state="conflict", witness="pressed his thumb")["ready"])
        self.data["ai_draft"] += "\n\nHer brother ran down the landing and out to the sea with a spoon."
        pool = guard.slot_pool(self.data["ai_draft"], {digest(self.data["ai_draft"]): self.locks})
        witness = self.data["ai_draft"][slice(*pool[3])]
        self.assertIn("outside_baseline", self.check(state="repair", witness=witness)["reasons"])

    def test_a_changed_selector_cannot_omit_required_repair(self):
        check = self.check(state="repair", witness="pressed his thumb")
        self.assertTrue(check["ready"])
        cfg = dict(
            autonomy=guard.VERSION,
            slot_profile=guard.SLOTS,
            required_sites={"dev/x": check["required_sites"]},
            slot_locks={digest(self.data["ai_draft"]): self.locks},
        )
        bus = SimpleNamespace(config=cfg, attributed=True, write=Mock())
        with patch.object(policy, "isolated", return_value=[]):
            result = editor.execute_slots(
                bus, "dev/x", self.data, branches.initial(story.JUDGE)["active"]["editor"]
            )
            self.assertEqual(result["outcome"], "selector_miss")
            self.assertEqual(result["rewritten_text"], self.data["ai_draft"])
            self.assertEqual((result["accepted"], result["llm_calls"]), (0, 0))
            cfg["required_sites"]["dev/x"] = [[0, 5]]
            with self.assertRaisesRegex(Pause, "unsuitable_input"):
                editor.execute_slots(
                    bus, "dev/x", self.data, branches.initial(story.JUDGE)["active"]["editor"]
                )
        bus.write.assert_not_called()


class Script:
    """Give the second intervention artificial support. These are routing tests."""

    def __init__(self, *, immediate=False, repair=False, keep=False, change_control=False):
        self.immediate, self.repair = immediate, repair
        self.keep, self.change_control = keep, change_control
        self.lessons, self.calls = [], []
        self.control = scene(5)["ai_draft"]

    def __call__(self, stage, prompt, settings):
        self.calls.append(stage)
        data = json.loads(prompt.splitlines()[-1])
        if stage.startswith("propose"):
            if self.repair and stage == "propose":
                return "malformed fixture"
            self.lessons.append(len(data["lessons"]))
            instruction = "concrete" if self.immediate or data["lessons"] else "voice"
            assert set(data["active"]) == {"editor"}
            return json.dumps(
                dict(hypothesis="Inert synthetic contrast.", proposals={"instruction": instruction})
            )
        if stage == "reflect":
            return json.dumps(
                [
                    dict(
                        cue="Fixture",
                        component="instruction",
                        lesson="Try a different editorial instruction on the next panel.",
                        confidence="medium",
                        citations=[data[1]["id"]],
                        verdict="no observed effect",
                    )
                ]
            )
        if stage.startswith("prose-"):
            assert set(settings) == {"words", "recipe", "reasoning_effort"}
            assert settings["reasoning_effort"] == "medium"
            assert set(data) == {"ai_draft", "outline", "context_before", "targets"}
            lines = []
            for k, line in data["targets"].items():
                output = "KEEP"
                if (
                    k == "P1"
                    and not self.keep
                    and (data["ai_draft"] != self.control or self.change_control)
                ):
                    token = (
                        "stiffly"
                        if "Use concrete verbs" in prompt
                        else "dimly"
                        if "Bring the narration" in prompt
                        else "obliquely"
                    )
                    head, tail = line.rsplit(" ", 1)
                    output = f"{head} {token} {tail}"
                lines.append(f"[{k}] {output}")
            return "\n".join(lines)
        if stage.startswith("fidelity-"):
            assert data["ai_draft"] != self.control
            return json.dumps(
                dict(
                    checked=story.AXES,
                    draft_quote=data["ai_draft"][:18],
                    revision_quote=data["revision"][:18],
                    findings=[],
                )
            )
        if stage.startswith("rating-"):
            assert set(data) == {"preceding", "ticket", "A", "B"}
            if "stiffly" not in data["A"] + data["B"]:
                return json.dumps(ballot(data))
            side = "A" if "stiffly" in data["A"] else "B"
            i = data[side].index("stiffly")
            quotes = [data[k][max(0, i - 32) : i + 34] for k in ("A", "B")]
            return json.dumps(ballot(data, side, *quotes))
        raise AssertionError(stage)


class Pilot(TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "trial"
        self.reviewed = []
        index = Mock()
        index.check.side_effect = lambda v: v
        self.enterContext(patch.object(a1, "Exclusion", return_value=index))
        self.enterContext(patch.object(a1, "proposal", side_effect=fake_plan))
        self.enterContext(patch.object(policy, "isolated", isolated))
        for module, key in (
            (loop.evidence, "seed"),
            (loop.evidence, "remember"),
            (loop.evidence, "retrieve"),
            (loop.quality, "evaluate"),
            (wqrm_shadow, "observe"),
        ):
            self.enterContext(patch.object(module, key, side_effect=AssertionError(key)))

    def exercise(self, script, accept=True):
        def checkpoint(name, receipt):
            self.assertEqual(len(receipt), 64)
            self.reviewed.append(name)
            return accept

        result = a1.conduct(self.root, simulator=script, checkpoint=checkpoint)
        self.assertEqual(sum(result["spent"].values()), len(script.calls))
        self.assertTrue((self.root / "STOP").is_file())
        self.assertFalse(result["promotion"])
        self.assertTrue(result["offline"])
        self.assertEqual(read_json(self.root / "closeout.json")["receipt"], digest(result))
        return result

    def test_two_rounds_full_budget_memory_and_frozen_challenge(self):
        script = Script(repair=True)
        run = self.exercise(script)
        self.assertEqual(run["spent"], dict(writer=12, judge=40, research=6))
        self.assertEqual(script.lessons, [0, 1])
        self.assertEqual(self.reviewed, ["second_screen", "challenge"])
        trial, final = run["results"]["discovery"], run["results"]["challenge"]
        self.assertEqual((trial["reason"], final["reason"]), ("challenge", "transfer"))
        self.assertEqual(trial["observed"]["reviewed_below_floor"], 4)
        self.assertEqual(final["observed"]["deliberate_keeps"], 1)
        self.assertEqual(final["leads"], [])
        original = read_json(self.root / "discovery/round-000002/snapshot.json")
        frozen = read_json(self.root / "challenge/round-000001/snapshot.json")
        self.assertEqual(original["content"]["arms"], frozen["content"]["arms"])
        self.assertFalse((self.root / "_offline_procedures").exists())
        with self.assertRaises(FileExistsError):
            a1.conduct(self.root, checkpoint=lambda *_: True, simulator=script)
        self.assertEqual(len(script.calls), 58)

    def test_immediate_lead_short_circuits_and_control_change_fails(self):
        run = self.exercise(Script(immediate=True, change_control=True))
        self.assertEqual(self.reviewed, ["challenge"])
        self.assertEqual(run["results"]["challenge"]["reason"], "no_transfer")
        self.assertEqual(run["spent"], dict(writer=8, judge=24, research=2))

    def test_all_keep_allows_a_different_screen_then_closes_at_bound(self):
        run = self.exercise(Script(keep=True))
        trial = run["results"]["discovery"]
        self.assertEqual(trial["reason"], "no_review")
        self.assertEqual(trial["observed"]["explicit_keep"], 12)
        self.assertEqual(run["spent"], dict(writer=8, judge=0, research=4))
        self.assertEqual(self.reviewed, ["second_screen"])
        self.assertFalse(trial["leads"])
        self.assertTrue(trial["recommendation"])

    def test_two_invalid_measurements_halt_before_further_calls(self):
        class Broken(Script):
            def __call__(self, stage, prompt, settings):
                raw = super().__call__(stage, prompt, settings)
                return "broken" if stage.startswith("fidelity-") else raw

        result = self.exercise(Broken())
        self.assertEqual(result["results"]["discovery"]["reason"], "judge_failure")
        self.assertEqual(result["spent"], dict(writer=2, judge=2, research=1))
        self.assertEqual(self.reviewed, [])

    def test_two_degenerate_writer_replies_halt_without_judgment(self):
        class Looped(Script):
            def __call__(self, stage, prompt, settings):
                raw = super().__call__(stage, prompt, settings)
                return "again " * 40 if stage.startswith("prose-") else raw

        result = self.exercise(Looped())
        self.assertEqual(result["results"]["discovery"]["reason"], "degeneration")
        self.assertEqual(result["spent"], dict(writer=2, judge=0, research=1))
        self.assertEqual(self.reviewed, [])

    def test_supervisor_declines_challenge(self):
        run = self.exercise(Script(immediate=True), accept=False)
        self.assertEqual(self.reviewed, ["challenge"])
        self.assertNotIn("challenge", run["results"])
        self.assertEqual(run["spent"], dict(writer=4, judge=16, research=2))

    def test_weak_quotes_require_explicit_review_before_any_challenge_spend(self):
        class Wide(Script):
            def __call__(self, stage, prompt, settings):
                reply = super().__call__(stage, prompt, settings)
                if stage.startswith("rating-"):
                    pair, vote = json.loads(prompt.splitlines()[-1]), json.loads(reply)
                    if vote["evidence"]:
                        return json.dumps(
                            ballot(pair, vote["choice"], pair["A"][:175], pair["B"][:175])
                        )
                return reply

        result = self.exercise(Wide(immediate=True), accept=False)
        self.assertEqual(self.reviewed, ["challenge_quote_review"])
        self.assertEqual(result["spent"]["writer"], 4)
        self.assertNotIn("challenge", result["results"])
        self.assertEqual(result["results"]["discovery"]["observed"]["quote_review_cases"], 2)
        report = read_json(self.root / "discovery/round-000001/report.json")
        self.assertLess(
            report["comparison"]["challenger"]["quote_reviews"]["dev/c0"]["draft"], review.QUOTE_ALERT
        )

    def test_recoverable_failures_reach_round_two_but_cannot_become_clean_leads(self):
        class Recovery(Script):
            def __call__(self, stage, prompt, settings):
                reply = super().__call__(stage, prompt, settings)
                p = json.loads(prompt.splitlines()[-1])
                if stage.startswith("prose-") and "Bring the narration" in prompt:
                    if "marked 1" in p["ai_draft"]:
                        return reply.replace("dimly", "stiffly")  # other scene wins
                    if self.mode == "avoid":
                        return "\n".join(f"[{k}] KEEP" for k in p["targets"])
                    if self.mode == "veto":
                        return "\n".join(f"[{k}] {v}" for k, v in p["targets"].items())
                    if self.mode == "invalid":
                        return "broken"
                    return reply.replace("dimly", "obliquely")  # shared baseline delivery
                if (
                    stage.startswith("fidelity-")
                    and "marked 0" in p["ai_draft"]
                    and self.mode in ("unsafe", "avoid")
                ):
                    data = json.loads(reply)
                    data["findings"].append(
                        dict(
                            kind="introduced",
                            axis="action",
                            source="ai_draft",
                            source_quote=data["draft_quote"],
                            draft_quote=data["draft_quote"],
                            revision_quote=data["revision_quote"],
                            effect="Fixture error.",
                        )
                    )
                    return json.dumps(data)
                if stage.startswith("rating-") and self.mode == "unresolved" and "marked 0" in p["A"]:
                    return json.dumps(ballot(p, "unable"))
                return reply

        for mode, outcome in (
            ("unsafe", "identical"),
            ("unresolved", "identical"),
            ("avoid", "avoided_unsafe"),
            ("veto", "rejected_edit"),
            ("invalid", "rejected_edit"),
        ):
            with self.subTest(mode=mode):
                self.root = self.root.parent / mode
                self.reviewed.clear()
                script = Recovery()
                script.mode = mode
                self.exercise(script)
                self.assertEqual(self.reviewed, ["second_screen", "challenge"])
                first = read_json(self.root / "discovery/round-000001/report.json")
                match = first["comparison"]["challenger"]
                self.assertEqual(match["outcomes"], {"dev/c0": outcome, "dev/c1": "gain"})
                self.assertTrue(match["blocked"])
                self.assertEqual(bool(match["shared_failures"]), mode in ("unsafe", "unresolved"))
                self.assertFalse(match["failed"] or match["harm"] or match["new_failure"])
                self.assertNotEqual(first["history"][-1].get("retirement"), "retired_harm")
                self.assertFalse(guard.evidence(first)["leads"])

    def test_supervisor_declines_round_two_once(self):
        run = self.exercise(Script(), accept=False)
        self.assertEqual(self.reviewed, ["second_screen"])
        self.assertEqual(run["results"]["discovery"]["reason"], "operator")
        self.assertEqual(run["spent"], dict(writer=4, judge=16, research=2))
        self.assertFalse(run["checkpoints"]["second_screen"]["proceed"])

    def test_missing_or_unsafe_other_scene_blocks_a_win(self):
        class Failure(Script):
            def __call__(self, stage, prompt, settings):
                response = super().__call__(stage, prompt, settings)
                if stage.startswith("prose-") and "Bring the narration" in prompt:
                    return response.replace("dimly", "stiffly")
                if stage.startswith("fidelity-"):
                    p = json.loads(prompt.splitlines()[-1])
                    if "marked 1" in p["revision"] and "stiffly" in p["revision"]:
                        if not self.unsafe:
                            return "broken"
                        data = json.loads(response)
                        data["findings"].append(
                            dict(
                                kind="introduced",
                                axis="action",
                                source="ai_draft",
                                source_quote=data["draft_quote"],
                                draft_quote=data["draft_quote"],
                                revision_quote=data["revision_quote"],
                                effect="Fixture error.",
                            )
                        )
                        return json.dumps(data)
                return response

        for unsafe, reason in ((False, "unmeasured"), (True, "unsafe")):
            with self.subTest(reason=reason):
                self.root = self.root.parent / reason
                self.reviewed.clear()
                script = Failure()
                script.unsafe = unsafe
                result = self.exercise(script)
                first = read_json(self.root / "discovery/round-000001/report.json")
                match = first["comparison"]["challenger"]
                self.assertEqual(match["outcomes"], {"dev/c0": "gain", "dev/c1": reason})
                self.assertEqual(match["new_failure"], int(unsafe))
                self.assertFalse(guard.evidence(first)["leads"])
                self.assertEqual(first["next"]["retired"], [])
                self.assertEqual(first["usage"]["judge"], 12)
                self.assertEqual(first["action"], "keep")
                self.assertEqual(self.reviewed, ["second_screen", "challenge"])
                self.assertEqual(result["results"]["discovery"]["leads"][0]["round"], 2)

    def test_ambiguous_send_stops_before_another_dispatch(self):
        class Interrupted(Script):
            def __call__(self, stage, prompt, settings):
                reply = super().__call__(stage, prompt, settings)
                if stage.startswith("prose-"):
                    raise Pause("delivery")
                return reply

        run = self.exercise(Interrupted())
        self.assertEqual(run["spent"], dict(research=1, writer=1, judge=0))
        self.assertEqual(run["results"]["discovery"]["reason"], "delivery")
        ledger = read_json(self.root / "discovery/attempts/reservations.json")
        self.assertEqual([a["status"] for a in ledger["attempts"].values()].count("pending"), 1)

    def test_identical_revisions_reuse_the_first_verdict(self):
        class Identical(Script):
            def __call__(self, stage, prompt, settings):
                if stage.startswith("prose-"):
                    prompt = prompt.splitlines()[-1]
                return super().__call__(stage, prompt, settings)

        result = self.exercise(Identical())
        self.assertEqual(result["spent"], dict(writer=8, research=4, judge=12))
        self.assertEqual(result["results"]["discovery"]["leads"], [])
        self.assertEqual(self.reviewed, ["second_screen"])

    def test_no_live_grant_or_ordinary_route(self):
        with self.assertRaises(ValueError):
            a1.conduct(self.root, checkpoint=Mock())
        with self.assertRaises(ValueError):
            a1.conduct(self.root, simulator=Script(), checkpoint=Mock(), approved_plan="x")
        with self.assertRaises(ValueError):
            Transport(self.root, dict(review_profile=review.VERSION), 1, Mock())
        self.assertFalse(self.root.exists())

    def test_unreviewed_source_holds_before_any_work(self):
        script = Script()
        with self.assertRaisesRegex(Pause, "unsuitable_input"):
            a1.conduct(self.root, simulator=script, checkpoint=Mock(), source_reviews={})
        self.assertEqual(script.calls, [])
        self.assertFalse(self.root.exists())

    def test_split_can_get_a_fresh_screen_without_winning_or_retiring(self):
        class Split(Script):
            def __call__(self, stage, prompt, settings):
                raw = super().__call__(stage, prompt, settings)
                if stage.startswith("prose-") and "Bring the narration" in prompt:
                    return raw.replace("dimly", "stiffly")
                if stage.startswith("rating-"):
                    p = json.loads(prompt.splitlines()[-1])
                    if "marked 0" in p["A"] and "stiffly" in p["B"]:
                        return json.dumps(ballot(p))
                return raw

        self.exercise(Split())
        first = read_json(self.root / "discovery/round-000001/report.json")
        self.assertEqual(self.reviewed, ["second_screen", "challenge"])
        self.assertEqual(first["comparison"]["challenger"]["outcomes"]["dev/c0"], "inconclusive")
        self.assertEqual(first["history"][-1]["split_pairs"], 1)
        self.assertEqual(first["history"][-1]["errors"], 0)
        self.assertNotIn("retirement", first["history"][-1])
        self.assertFalse(guard.evidence(first)["leads"])
        self.assertEqual(a1.screen_stop(first, "panel_exhausted"), "inconclusive")

    def test_repeating_the_inconclusive_mechanism_never_reaches_second_writer(self):
        class Repeat(Script):
            def __call__(self, stage, prompt, settings):
                raw = super().__call__(stage, prompt, settings)
                if stage.startswith("rating-"):
                    p = json.loads(prompt.splitlines()[-1])
                    if "stiffly" in p["B"]:
                        return json.dumps(ballot(p))
                return raw

        result = self.exercise(Repeat(immediate=True))
        self.assertEqual(result["spent"]["writer"], 4)
        self.assertEqual(result["results"]["discovery"]["reason"], "repeat")
        self.assertEqual(self.reviewed, ["second_screen"])

    def test_wrong_projection_stops_before_first_writer_send(self):
        original = a1._Pilot.write

        def altered(bus, task, recipe, prompt, words, index):
            header, body = prompt.split("\n\n", 1)
            data = json.loads(body)
            data["extra"] = "unbound"
            return original(bus, task, recipe, header + "\n\n" + json.dumps(data), words, index)

        with patch.object(a1._Pilot, "write", altered):
            result = self.exercise(Script())
        self.assertEqual(result["results"]["discovery"]["reason"], "route")
        self.assertEqual(result["spent"], dict(writer=0, judge=0, research=1))

    def test_role_proof_and_writer_ledger_with_stubbed_provider(self):
        class Stub(Transport):
            attributed = True

        plan, scenes = fake_plan()
        cfg, _ = a1._phase(plan, scenes, "discovery", False, None)
        recipe = branches.initial(story.JUDGE)["active"]["editor"]

        def reply(model, prompt, *, candidate, sources, audit, edit, timeout, retry_quota):
            self.assertEqual((model, sources, edit, retry_quota), (story.JUDGE, {}, False, False))
            self.assertEqual(list(candidate.iterdir()), [])
            write_json(
                audit,
                dict(
                    channel="codex_cli",
                    model="gpt-6.2-sol",
                    returncode=0,
                    answer="inert",
                    reasoning_effort=prompt,
                ),
            )
            return "inert"

        with (
            patch.object(
                transport.candidate_isolation, "codex_isolated", side_effect=reply
            ) as isolated_call,
            patch.object(
                transport.provider, "external_complete", side_effect=AssertionError("wrong provider")
            ),
        ):
            bus = Stub(self.root, cfg, time.time() + 120)
            bus.round = 1
            self.assertEqual(bus.write("dev/a", recipe, "medium", 1, 0), "inert")
            with self.assertRaisesRegex(ValueError, "Rejected reply"):
                bus.write("dev/b", recipe, "high", 1, 0)
            self.assertEqual(bus.usage(), {"writer": 2})
            self.assertEqual(isolated_call.call_count, 2)
            self.assertEqual(bus.dispatch_counts()["delivery_pending"], 1)
