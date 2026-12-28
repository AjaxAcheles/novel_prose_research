"""Synthetic regression and counterexamples. No provider, private key, reader or source corpus."""

import json
import random
import tempfile
from pathlib import Path
from unittest import TestCase

from scripts import research_a1_review as a1
from scripts import research_editor as ed
from scripts import research_stops as legacy
from scripts import story_contract as v5
from scripts.main4 import forms
from scripts.main4.alignment import atoms
from scripts.main4.common import encode, sha
from scripts.main4_calibration import analysis, anchors, channels, fidelity, reading, sheet
from scripts.main4_calibration import controlled as c1
from scripts.main4_calibration import representation as rep


class Mechanics(TestCase):
    def test_split_capitals_are_not_proof_of_names(self):
        for old, new in [
            ("The motor shook, yet the wheels held.", "The motor shook. Still, the wheels held."),
            ("He waited and rain fell.", "He waited. Then rain fell."),
            ("“Wait,” he said.", "“Wait,” he said. “Please.”"),
        ]:
            x = anchors.inspect(old, new)
            self.assertFalse(x["legacy"])
            self.assertNotEqual(x["action"], "reject")
            self.assertNotIn("possible_entity", x["risks"])
            self.assertTrue(x["requires_fidelity"])
        self.assertIn(
            "possible_entity",
            anchors.inspect("A train came.", "A train came. Victor waved.")["risks"],
        )

    def test_initial_invention_known_referent_and_incomplete_context(self):
        x, y = "She counted the chairs.", "Vera counted the chairs."
        r = anchors.inspect(x, y)
        self.assertTrue(r["legacy"])
        self.assertIn("new_initial_actor", r["hard"])
        known = anchors.inspect(x, y, context="They called Vera to the stage.")
        self.assertIn("context_entity", known["risks"])
        self.assertFalse(known["release"])
        for name in ["Élodie", "Ann-Marie", "D’Arcy", "BO"]:
            self.assertIn("new_initial_actor", anchors.inspect(x, y.replace("Vera", name))["hard"])

    def test_roles_recast_and_swapped(self):
        old = "Mara gave the key to Joel."
        good = anchors.inspect(old, "Joel received the key from Mara.")
        self.assertFalse(good["legacy"])
        self.assertIn("entity_roles", good["risks"])
        self.assertEqual(good["action"], "review")
        self.assertIn("entity_swap", anchors.inspect(old, "Joel gave the key to Mara.")["hard"])

    def test_no_one_and_quantities(self):
        x = anchors.inspect("No one came.", "Nobody came.")
        self.assertFalse(x["legacy"])
        self.assertEqual(x["action"], "review")
        for old, new in [
            ("No one came.", "Someone came."),
            ("No one of them knew.", "Nobody knew."),
            ("No one-eyed dog ran.", "Nobody ran."),
            ("He paid twenty pence.", "He paid thirty pence."),
            ("He stayed twice.", "He stayed once."),
            ("She took 2.5 hours.", "She took 25 hours."),
        ]:
            self.assertEqual(anchors.inspect(old, new)["action"], "reject")

    def test_inflection_is_not_a_blanket_tense_license(self):
        old = "The fact that the gate stood open made her suspect that the dog had escaped."
        new = "The dog had escaped, she suspected, because the gate stood open."
        self.assertTrue(ed.anchor_match(old, new, "strict"))
        self.assertEqual(anchors.inspect(old, new)["action"], "review")
        shift = anchors.inspect(
            "I suspect the window is broken.", "I suspected the window was broken."
        )
        self.assertFalse(shift["legacy"])
        self.assertIn("inflection_or_scope", shift["risks"])
        self.assertIn(
            "uncertainty",
            anchors.inspect("He suspected the door was shut.", "He knew the door was shut.")[
                "hard"
            ],
        )
        self.assertIn("uncertainty", anchors.inspect("It might rain.", "It will rain.")["hard"])
        self.assertIn(
            "tense_or_action", anchors.inspect("The water is cold.", "The water was cold.")["risks"]
        )

    def test_cues_cannot_be_waived_by_reorder(self):
        self.assertIn("polarity", anchors.inspect("Tess did not sign.", "Tess signed.")["hard"])
        self.assertIn(
            "negation_scope",
            anchors.inspect("He did not want to go.", "He wanted not to go.")["risks"],
        )
        self.assertIn(
            "chronology", anchors.inspect("She ate before dawn.", "She ate after dawn.")["hard"]
        )
        self.assertIn(
            "quantity_binding",
            anchors.inspect("Two birds, one stone.", "Two stones, one bird.")["risks"],
        )

    def test_author_lock_is_exact(self):
        source = "A blue rope lay beside the hatch."
        for y in (
            "A red rope lay beside the hatch.",
            "A blue rope lay beside a blue rope.",
            "The hatch lay beside a blue rope.",
        ):
            self.assertIn("lock", anchors.inspect(source, y, locks=["blue rope", "hatch"])["hard"])
        with self.assertRaises(ValueError):
            anchors.inspect(source, source, locks=["absent"])
        self.assertFalse(anchors.inspect(source, source)["release"])


def finding(**kwargs):
    return dict(
        dict(
            axis="action",
            kind="introduced_contradiction",
            severity="consequential",
            before="clear",
            after="conflict",
            authority="ai_draft",
            source_quote="He slept.",
            old="slept",
            new="ran",
            affected_old="",
            affected_new="",
            site="1",
            relation="direct",
            explanation="The sleeping action becomes running.",
        ),
        **kwargs,
    )


def result(data, y, claims=(), before="clear", after="clear"):
    return encode(
        dict(
            checked=list(v5.AXES),
            coverage=[str(i + 1) for i in range(len(atoms(data["ai_draft"], y)))],
            draft_state=before,
            revision_state=after,
            findings=list(claims),
        )
    )


class Evidence(TestCase):
    def test_identical_old_findings_fail_to_prove_causation(self):
        data = dict(
            ai_draft="The ticket was intact. He slept.",
            context_before="The only ticket had been burned to ash.",
        )
        y = "The ticket was intact. He dozed."
        q = "The ticket was intact."
        item = dict(
            kind="introduced",
            axis="action",
            source="context_before",
            source_quote=data["context_before"],
            draft_quote=q,
            revision_quote=q,
            effect="The only ticket was destroyed.",
        )
        self.assertEqual(
            v5.validate(
                dict(checked=list(v5.AXES), draft_quote=q, revision_quote=q, findings=[item]),
                data,
                y,
            )["gate"],
            "fidelity",
        )
        f = finding(old=q, new=q, authority="context_before", source_quote=data["context_before"])
        res = fidelity.validate(data, y, result(data, y, [f], after="conflict"))
        self.assertEqual((res["gate"], res["claims"][0]["kind"]), ("withhold", "unattributed"))
        inherited = f | dict(
            kind="inherited_unchanged",
            site="0",
            old="",
            new="",
            affected_old=q,
            affected_new=q,
            relation="source",
            before="conflict",
        )
        z = fidelity.validate(data, y, result(data, y, [inherited], "conflict", "conflict"))
        self.assertEqual((z["claims"][0]["kind"], z["gate"]), ("inherited_unchanged", "withhold"))
        wrong = inherited | dict(affected_new="He dozed.")
        self.assertEqual(
            fidelity.validate(data, y, result(data, y, [wrong], "conflict", "conflict"))["claims"][
                0
            ]["kind"],
            "unattributed",
        )

    def test_nonlocal_cause_both_ends_required(self):
        data = dict(ai_draft="The road curved. She followed it.")
        y = "The path curved. She followed it."
        f = finding(
            old="road",
            new="path",
            source_quote="road",
            relation="referent",
            affected_old="She followed it.",
            affected_new="She followed it.",
            explanation="The pronoun now refers to the path.",
        )

        def check(x):
            return fidelity.validate(data, y, result(data, y, [x], after="conflict"))

        self.assertEqual(check(f)["gate"], "reject")
        for broken in [
            dict(old=""),
            dict(affected_new=""),
            dict(explanation="ok"),
            dict(affected_old="road"),
            dict(relation="direct"),
            dict(site="0"),
        ]:
            self.assertEqual(check(f | broken)["gate"], "withhold")

    def test_movement_split_and_omission(self):
        data = dict(ai_draft="One hat. Two shoes.")
        packet = forms.projected(fidelity.prepare(data, "Two shoes. One hat."))
        self.assertEqual(len(packet["displaced"]), 2)
        self.assertFalse(
            fidelity.validate(data, data["ai_draft"], result(data, data["ai_draft"]))["release"]
        )
        self.assertEqual(
            fidelity.validate(data, data["ai_draft"], result(data, data["ai_draft"]))["gate"],
            "identity",
        )
        data = dict(ai_draft="I saw the green car turn.")
        y = "I saw the car turn."
        f = finding(
            old="green",
            new="the car",
            source_quote="green",
            kind="introduced_consequential_omission",
        )
        self.assertEqual(
            fidelity.validate(data, y, result(data, y, [f], after="conflict"))["gate"], "reject"
        )
        y2 = "I saw it. The car turned."
        self.assertEqual(forms.projected(fidelity.prepare(data, y2))["sentence_counts"], [1, 2])

    def test_broken_or_vague_evidence_never_clears(self):
        data = dict(ai_draft="He slept.")
        y = "He ran."
        f = finding()
        for defect in [
            dict(authority="outline"),
            dict(site="2"),
            dict(old="He"),
            dict(severity="minor"),
            dict(before="conflict"),
        ]:
            out = fidelity.validate(data, y, result(data, y, [f | defect], after="conflict"))
            self.assertEqual(out["gate"], "withhold")
        self.assertEqual(fidelity.validate(data, y, result(data, y, [f]))["gate"], "withhold")
        for key in ("coverage", "checked"):
            with self.assertRaises(ValueError):
                fidelity.validate(data, y, encode(json.loads(result(data, y)) | {key: []}))
        with self.assertRaises(ValueError):
            fidelity.validate(data, y, result(data, y), locks=["slept"])
        with self.assertRaises(ValueError):
            fidelity.validate(data, y, '{"checked":[],"checked":[]}')

    def test_no_credit_for_vague_or_conflicting_source(self):
        data = dict(ai_draft="He slept.")
        y = "He ran."
        f = finding(kind="plausible_semantic_risk", after="unclear", severity="unresolved")
        self.assertEqual(
            fidelity.validate(data, y, result(data, y, [f], after="unclear"))["gate"], "withhold"
        )
        self.assertEqual(
            fidelity.validate(data, y, result(data, y, after="conflict"))["gate"], "withhold"
        )


def pair_items(ctx, x, y, *, left="waited", right="stayed", cost="none", why="", choice=None):
    receipts = []
    for i, pkt in enumerate(reading.pair(ctx, x, y)):
        a, b = (right, left) if i else (left, right)
        data = dict(
            choice=choice or ("B" if i else "A"),
            confidence="high",
            extent="line",
            cost=cost,
            tradeoff=why,
            evidence=[dict(a=a, b=b, effect="Tighter phrasing here.")],
            voice="equal",
            rhythm="A",
            pacing="equal",
            diction="equal",
            subtext="equal",
            repetition="equal",
        )
        receipts.append(dict(request=sha(encode(pkt)), response=encode(data), session=str(i)))
    return receipts


class Preference(TestCase):
    def setUp(self):
        self.x = "Maris waited in the rain."
        self.y = "Maris stayed in the rain."

    def test_recorded_cost_historic_and_experimental(self):
        x, y = self.x, self.y
        packet = dict(A=x, B=y, ticket="old")
        obj = dict(
            ticket="old",
            choice="A",
            confidence="high",
            extent="line",
            offset="cost",
            evidence=[dict(a="waited", b="stayed", effect="Faster")],
        )
        self.assertEqual(a1._vote(encode(obj), packet, 0, atoms(x, y))["vote"], "unable")
        self.assertEqual(
            a1._vote(encode(obj | dict(offset="none")), packet, 0, atoms(x, y))["vote"], "candidate"
        )
        for cost in reading.COSTS:
            records = pair_items(
                "", x, y, cost=cost, why="A quieter beat." if cost != "none" else ""
            )
            out = reading.reconcile("", x, y, records)
            self.assertEqual(out["raw"], "candidate")
            self.assertEqual(out["qualified"], cost in ["none", "minor_acceptable"])
            self.assertTrue(out["shared"])
            self.assertEqual(out["votes"][1]["dimensions"]["rhythm"], "other")
            self.assertFalse(out["release"])

    def test_same_position_and_mixed_cost(self):
        x, y = self.x, self.y
        items = pair_items("", x, y, choice="A")
        self.assertEqual(reading.reconcile("", x, y, items)["net"], "split")
        items[1] = pair_items("", x, y, cost="material_or_uncertain", why="Lost the cadence.")[1]
        out = reading.reconcile("", x, y, items)
        self.assertEqual((out["raw"], out["net"]), ("candidate", "withhold"))
        self.assertTrue(all(v["sites"] for v in out["votes"]))

    def test_wrong_pairs_and_sessions(self):
        x, y = self.x, self.y
        items = pair_items("", x, y)
        for fake in (items[::-1], items[:1], [items[0], items[1] | dict(session="0")]):
            with self.assertRaises(ValueError):
                reading.reconcile("", x, y, fake)
        self.assertEqual(reading.reconcile("", x, x, [])["net"], "identical")

    def test_no_credit_for_unshared_edits_or_shared_prose(self):
        x, y = "Maris waited. A bell rang.", "Maris stayed. A bell chimed."
        one = pair_items("", x, y)
        two = pair_items("", x, y, left="rang", right="chimed")
        self.assertFalse(reading.reconcile("", x, y, [one[0], two[1]])["qualified"])
        for items in (
            pair_items("", x, y, left="Maris", right="Maris"),
            pair_items("", x, y, cost="minor_acceptable"),
        ):
            self.assertFalse(reading.reconcile("", x, y, items)["qualified"])

    def test_general_claim_reduced_to_local(self):
        x, y = self.x, self.y
        items = pair_items("", x, y)
        for entry in items:
            entry["response"] = encode(json.loads(entry["response"]) | dict(extent="scene"))
        self.assertEqual(reading.reconcile("", x, y, items)["scope"], "line")


def arm(action, text="The ferry departed."):
    out = dict(
        result=dict(outcome="rewrite", rewritten_text=text, selected=1, accepted=1, diagnostics={}),
        judge=dict(gate="passed", story_audit=dict(gate="passed", findings={}), comparisons={}),
    )
    r, j = out["result"], out["judge"]
    if action in ("keep", "veto"):
        r.update(outcome=action, accepted=0, rewritten_text="The ferry waited.")
        j.update(gate="skipped", comparisons={}, story_audit={})
    elif action == "harm":
        j.update(
            gate="fidelity",
            story_audit=dict(
                gate="fidelity",
                findings=dict(
                    introduced=[
                        dict(
                            axis="action",
                            draft_quote="waited",
                            revision_quote=text.split()[-1].rstrip("."),
                        )
                    ]
                ),
            ),
        )
    elif action == "invalid":
        j.update(gate="unjudged", story_audit={}, reason="invalid_fidelity")
    else:
        for edge in ("base", "draft"):
            j["comparisons"][edge] = dict(
                decision="candidate",
                shared_changes=[0],
                material_win=True,
                votes=[
                    dict(
                        vote="candidate",
                        order=i,
                        ticket=str(i) + edge,
                        response=str(i) + edge,
                        quote_changed_ratio=0.35,
                        sites=[0],
                    )
                    for i in (0, 1)
                ],
            )
    return out


class Channels(TestCase):
    def row(self, i, event, active="veto", **kw):
        draft = f"Pier {i}. The ferry waited."
        incumbent = arm(active, f"Pier {i}. The ferry stayed.")
        if active in ("veto", "keep"):
            incumbent["result"]["rewritten_text"] = draft
        return channels.observe(
            "work",
            str(i),
            "recipe",
            draft,
            arm(event, f"Pier {i}. The ferry departed."),
            incumbent=incumbent,
            comparator="base",
            **kw,
        )

    def test_four_absolute_harms_count_despite_veto_or_failure(self):
        for active in ("veto", "harm"):
            old = [
                legacy.observation("one", str(i), arm(active), arm("harm"), "unsafe")
                for i in range(4)
            ]
            self.assertEqual(
                legacy.assess_implementation(old, multi_work=False)["safety_comparisons"], 0
            )
            rows = [self.row(i, "harm", active) for i in range(4)]
            out = channels.assess(rows)
            self.assertEqual(out["absolute"]["source_assessments"], 4)
            self.assertEqual(out["absolute"]["attributed_failures"], 4)
            self.assertEqual(out["next_step"], "retire_implementation")
            self.assertIsNone(out["stop"])
            self.assertEqual(
                next(iter(out["comparators"].values()))["performance"]["safety_comparisons"], 0
            )
            self.assertEqual(channels.assess(rows, multi_work=True)["next_step"], "record")

    def test_draft_only_never_replaces_or_replicates(self):
        for prior in ("veto", "keep", "harm"):
            out = channels.assess([self.row(1, "win", prior)])
            self.assertEqual(out["next_step"], "explore_draft_lead")
            self.assertFalse(
                any(out[k] for k in ("promotion", "replace_incumbent", "independent_replication"))
            )
        y = self.row(1, "win", "win")
        self.assertEqual(channels.assess([y])["next_step"], "challenge")

    def test_repeats_and_unknowns(self):
        self.assertEqual(
            channels.assess([self.row(1, "harm")] * 5)["absolute"]["source_assessments"], 1
        )
        self.assertEqual(
            channels.assess([self.row(1, "invalid"), self.row(2, "invalid")])["stop"],
            "judge_failure",
        )
        for x in ("unmeasured", "invalid_measurement"):
            obj = arm("win")
            if x == "invalid_measurement":
                obj["judge"]["comparisons"]["base"]["votes"][0]["sites"] = []
            else:
                obj["judge"]["comparisons"].pop("base")
            case = channels.observe(
                "w",
                "1",
                "m",
                "The ferry waited.",
                obj,
                incumbent=arm("win", "The ferry stayed."),
                comparator="base",
            )
            self.assertEqual(case["direct"], x)
            self.assertEqual(case["relative"], "unmeasured")

    def test_signatures_from_identical_citations_not_counted(self):
        rows = []
        for i in range(4):
            obj = arm("harm")
            obj["judge"]["story_audit"]["findings"]["introduced"][0].update(
                draft_quote="The", revision_quote="The"
            )
            rows.append(channels.observe("w", str(i), "m", f"Pier {i}. The ferry waited.", obj))
        out = channels.assess(rows)
        self.assertEqual(out["absolute"]["unlocalized_harm"], 4)
        self.assertEqual(out["next_step"], "record")

    def test_bound_net_benefit_and_source(self):
        x, y = "Maris waited.", "Maris stayed."
        data = {"ai_draft": y}
        verdict = fidelity.validate(data, x, result(data, x))
        net = reading.reconcile("", x, y, pair_items("", x, y))
        case = channels.from_v6(
            "work", "scene", "method", data=data, text=x, verdict=verdict, reading=net
        )
        self.assertEqual(channels.assess([case])["next_step"], "explore_draft_lead")
        with self.assertRaises(ValueError):
            channels.from_v6(
                "work",
                "scene",
                "method",
                data={"ai_draft": "Something else."},
                text=x,
                verdict=verdict,
                reading=net,
            )


class ShadowExceptions(TestCase):
    def test_added_qualification_and_reworded_negation_require_explicit_review(self):
        for x, y, axis in [
            ("The track ends there.", "The track may end there.", "uncertainty"),
            ("She had no time.", "She never had time.", "negation"),
        ]:
            diagnostic = anchors.inspect(x, y)
            self.assertEqual(diagnostic["action"], "review")
            self.assertIn(axis, diagnostic["explicit_checks"])
            d = dict(ai_draft=x)
            verdict = fidelity.validate(d, y, result(d, y), checks=diagnostic["explicit_checks"])
            self.assertEqual((verdict["gate"], verdict["missing_checks"]), ("withhold", [axis]))

    def test_novel_name_still_flagged_after_quote(self):
        unknown = anchors.inspect("“Wait,” he said.", "“Wait,” he said. “Vincent!”")
        self.assertIn("possible_entity", unknown["risks"])

    def test_nonlocal_claim_cannot_point_at_same_witness(self):
        data = {"ai_draft": "The road curved. The road curved."}
        y = "The path curved. The road curved."
        f = finding(
            old="road",
            new="path",
            source_quote="road",
            relation="referent",
            affected_old="The road curved.",
            affected_new="The road curved.",
        )
        r = fidelity.validate(data, y, result(data, y, [f], after="conflict"))
        self.assertEqual(r["claims"][0]["kind"], "unattributed")


def export_example():
    base = dict(
        preference="A",
        size="meaningful",
        first={"preference": "A", "size": "meaningful"},
        reviewed=True,
        story="same",
        cause="none",
        cost="minor",
        accept="yes",
        voice="better",
        continuity="same",
        decision="edit",
    )
    harm = base | dict(
        story="consequential", cause="edit", axis="agency", sites=[1], decision="keep"
    )
    answers = dict(a=base, b=harm, c=harm, d=base, e=base | dict(cause="unsure", note="Local note"))
    common = dict(
        kind="assembled",
        count=1,
        evaluation="new_harm",
        edit="A",
        raw_votes=[],
        source="fidelity",
        findings=[("actor", [1])],
    )
    keys = dict(
        a=common | dict(code="alpha"),
        b=common | dict(code="beta"),
        c=common | dict(code="delta", evaluation="inconclusive", source="passed"),
        d=common
        | dict(
            code="recovery-1",
            source="passed",
            evaluation="inconclusive",
            raw_votes=["candidate", "candidate"],
        ),
        e=dict(code="e", kind="veto", edit="B", rule="anchor", count=1),
    )
    return dict(version=1, edition="fixture", stage=3, submitted=True, answers=answers), dict(
        edition="fixture", keys=keys
    )


class Human(TestCase):
    def test_conditional_denominators_notes_and_localization(self):
        x, k = export_example()
        report = analysis.analyze(encode(x).encode(), k)
        self.assertEqual([report["v5"][n] for n in ("tp", "fp", "tn", "fn")], [1, 1, 1, 1])
        self.assertEqual(report["v5"]["exact_responsible_site_set"]["count"], 1)
        self.assertIsNone(report["veto"]["precision_for_consequential_harm"]["percent"])
        self.assertNotIn("Local note", encode(report))
        self.assertEqual(report["v5"]["raw_pair_preference_agreement"]["denominator"], 1)
        self.assertEqual(report["recovery"]["verified_personal_benefit"]["count"], 1)

    def test_incomplete_forged_and_cross_edition_exports(self):
        x, k = export_example()
        for change in (
            dict(stage=1),
            dict(submitted=False),
            dict(edition="other"),
            dict(answers={}),
        ):
            with self.assertRaises(ValueError):
                analysis.analyze(encode(x | change).encode(), k)
        x["answers"]["b"]["sites"] = [2]
        with self.assertRaises(ValueError):
            analysis.analyze(encode(x).encode(), k)

    def test_no_key_or_html_injection_in_first_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            orig = "A sign marked </script> stood here."
            entries = [
                dict(
                    group=i,
                    ref=dict(kind="control", code="private-code-" + str(i), drift=True),
                    prefix="",
                    text=orig,
                    splices=[(0, 1, "The")],
                )
                for i in range(4)
            ]
            info = sheet.render(entries, d, rng=random.Random(10))
            html = (d / "Read.html").read_text()
            self.assertNotIn("private-code-", html)
            self.assertNotIn(orig, html)
            self.assertIn(info["edition"], html)
            self.assertTrue((d / "phase-two.js").is_file())
            with self.assertRaises(ValueError):
                sheet.render(entries, d)


class Representation(TestCase):
    def setUp(self):
        self.para = (
            "The tall watchman waited in the empty yard for a letter from his daughter. "
            "A rook inspected the corn on the wall and flew back to the chimney. "
            "From his coat pocket a narrow strip of yellow paper showed against the wool."
        )
        self.d = dict(context_before="He had been on duty all night.", ai_draft=self.para)

    def reply(self, arm, verb):
        q = forms.projected(rep.request(self.d, arm))["target"]
        return encode(
            {k: v.replace("waited", verb) if "waited" in v else "KEEP" for k, v in q.items()}
        )

    def test_same_region_and_both_orders(self):
        p, q = [forms.projected(rep.request(self.d, k))["target"] for k in rep.WRITERS]
        self.assertEqual(" ".join(p.values()), q["paragraph"])
        jobs = rep.schedule(
            [self.d | dict(ai_draft=self.para + f"\n\nTrial {i}.") for i in range(4)]
        )
        self.assertEqual(len(jobs), 40)
        self.assertEqual(len([j for j in jobs if j["role"] == "writer"]), 8)
        with self.assertRaises(ValueError):
            rep.schedule([self.d] * 4)

    def test_matched_gain_and_ineligible_incumbent(self):
        writers = {k: self.reply(k, v) for k, v in zip(rep.WRITERS, ["stayed", "lingered"])}
        rows, queries, aliases = rep.source_checks(self.d, writers)
        self.assertEqual(len(queries), 2)
        checks = {q: result(self.d, rows[k]["text"]) for k, q in aliases.items()}
        votes = {}
        for k, (left, right) in {
            "slots": ("stayed", "waited"),
            "paragraph": ("lingered", "waited"),
            "direct": ("lingered", "stayed"),
        }.items():
            x = self.para.replace("waited", left)
            y = self.para.replace("waited", right)
            items = pair_items(self.d["context_before"], x, y, left=left, right=right)
            votes[k] = [r | dict(session=k + r["session"]) for r in items]
        out = rep.score_case(self.d, writers, checks, votes, work="fixture", scene="example")
        self.assertEqual((out["lead"], out["attempts"]), ("paragraph", 10))
        with self.assertRaises(ValueError):
            rep.score_case(
                self.d, writers, checks, {"direct": votes["direct"]}, work="f", scene="s"
            )
        writers["slots"] = encode(dict(sentence_1="KEEP", sentence_2="KEEP", sentence_3="KEEP"))
        out = rep.score_case(
            self.d,
            writers,
            {aliases["paragraph"]: checks[aliases["paragraph"]]},
            {"paragraph": votes["paragraph"]},
            work="fixture",
            scene="example",
        )
        self.assertIsNone(out["lead"])
        self.assertTrue(out["arms"]["paragraph"]["draft_gain"])
        self.assertEqual(out["attempts"], 5)

    def test_rejected_candidate_cannot_be_read_and_no_identity_credit(self):
        writers = {k: self.reply(k, "stayed") for k in rep.WRITERS}
        rows, queries, aliases = rep.source_checks(self.d, writers)
        self.assertEqual(len(queries), 1)
        f = finding(old="waited", new="stayed", source_quote="waited")
        checks = {aliases["slots"]: result(self.d, rows["slots"]["text"], [f], after="conflict")}
        out = rep.score_case(self.d, writers, checks, {}, work="f", scene="s")
        self.assertIsNone(out["lead"])
        self.assertEqual(out["attempts"], 3)
        self.assertFalse(out["readings"])
        with self.assertRaises(ValueError):
            rep.score_case(self.d, writers, checks, {"slots": []}, work="f", scene="s")
        self.assertEqual(rep.assemble(self.d, "slots", "{}")["status"], "invalid")

    def test_hard_shadow_preserves_raw_result(self):
        new = self.para.replace("waited", "never waited")
        x = rep.assemble(self.d, "paragraph", encode(dict(paragraph=new)))
        self.assertTrue(x["changed"])
        self.assertEqual(x["shadow"], "reject")
        self.assertEqual(x["text"], new)
        self.assertFalse(x["credit"])


class Controls(TestCase):
    def test_matching_and_identical_repeats(self):
        cases = [
            dict(context_before="", ai_draft=f"{i} bells.", revision=f"{i} bells rang.")
            for i in range(16)
        ]
        jobs = c1.schedule(cases)
        self.assertEqual(len(jobs), 44)
        for j in jobs:
            self.assertEqual(
                j["request"], sha(encode(c1.packet(cases[j["case"] - 1], j["version"])))
            )
        self.assertNotIn("expected", encode(jobs))

    def test_bad_match_cannot_become_correct(self):
        case = dict(context_before="", ai_draft="He slept.", revision="He ran.")
        expected = dict(old="slept", new="ran", kind="harm", axes=["action"])
        for v in ("v5", "v6"):
            self.assertFalse(c1.score(case, expected, v, "{}")["correct"])
        fail = c1.score(case, expected, "v6", result(case, case["revision"]))
        self.assertEqual((fail["decision"], fail["correct"]), ("clear", False))


class AdversarialCases(TestCase):
    def test_same_source_aliases_do_not_buy_exposures(self):
        evidence = [
            channels.observe("work", "alias-" + str(k), "method", "The ferry waited.", arm("harm"))
            for k in range(4)
        ]
        report = channels.assess(evidence)
        self.assertEqual(report["absolute"]["source_assessments"], 1)
        self.assertEqual(report["next_step"], "record")

    def test_even_a_supported_direct_win_must_not_mask_a_harm(self):
        rows = [
            channels.observe(
                "work",
                "one",
                "method",
                "The ferry waited.",
                arm("win"),
                incumbent=arm("win", "The ferry stayed."),
                comparator="active",
            ),
            channels.observe("work", "two", "method", "At noon the ferry waited.", arm("harm")),
        ]
        report = channels.assess(rows)
        self.assertEqual(report["next_step"], "review_harm_before_challenge")
        self.assertFalse(report["replace_incumbent"])

    def test_unrelated_draft_authority_rejected(self):
        data = dict(ai_draft="He slept. She opened the room.")
        y = "He ran. She opened the room."
        f = finding(source_quote="She opened the room.")
        verdict = fidelity.validate(data, y, result(data, y, [f], after="conflict"))
        self.assertEqual(verdict["claims"][0]["problem"], "detached_authority")
        self.assertEqual(verdict["gate"], "withhold")

    def test_the_unlabeled_reader_is_not_automatically_a_win(self):
        x = "The summer weather stayed fine through the rest of the week."
        y = x.replace("week.", "week!")
        items = pair_items("", x, y, left=x, right=y)
        r = reading.reconcile("", x, y, items)
        self.assertEqual(r["raw"], "candidate")
        self.assertEqual(r["net"], "withhold")
        self.assertEqual(r["votes"][0]["problem"], "weak_attribution")

    def test_conflicting_work_and_context(self):
        x, y = "Maris waited.", "Maris stayed."
        d = {"ai_draft": y, "context_before": "At six."}
        v = fidelity.validate(d, x, result(d, x))
        net = reading.reconcile("", x, y, pair_items("", x, y))
        with self.assertRaises(ValueError):
            channels.from_v6("work", "scene", "method", data=d, text=x, verdict=v, reading=net)
        a = channels.observe("one", "1", "method", y, arm("win", x))
        b = channels.observe("two", "1", "method", y, arm("win", x))
        with self.assertRaises(ValueError):
            channels.assess([a, b])

    def test_closed_protocol_is_not_a_grant(self):
        from scripts.main4_calibration import protocol

        check = protocol.boundary
        for label in (
            "operator",
            "privacy",
            "quota",
            "budget",
            "delivery",
            "control_regression",
            "unknown",
        ):
            self.assertFalse(check("C1", fault=label)["eligible"])
        self.assertTrue(check("C1", fault="new_harm")["eligible"])
        self.assertFalse(check("C1", invalid=2)["eligible"])
        self.assertFalse(check("C2", c1={"screen": True})["eligible"])
        human = dict(
            controls=dict(agreement=analysis.rate(2, 2)),
            assembled=dict(n=8, consequential_drift=analysis.rate(3, 6)),
            v5=dict(fn=0),
        )
        gate = check("C2", human=human, c1={"screen": True}, reviewed=True)
        self.assertTrue(gate["eligible"])
        self.assertEqual(gate["authorized_attempts"], 0)
        self.assertFalse(gate["dispatchable"])
        human["v5"]["fn"] = 1
        self.assertFalse(check("C2", human=human, c1={"screen": True}, reviewed=True)["eligible"])
        self.assertFalse(check("C3", reviewed=True, question="spend?")["eligible"])
