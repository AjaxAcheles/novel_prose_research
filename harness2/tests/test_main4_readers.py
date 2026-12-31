"""Offline invented controls. No source datasets, model, credential, or human ballot."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from scripts import research_systems
from scripts import story_contract as v5
from scripts.datasets import isolation
from scripts.datasets.local_research.view import Index, Sample
from scripts.main4 import alignment
from scripts.main4.common import encode
from scripts.main4_calibration import fidelity
from scripts.main4_readers import benchmark, evidence


def sample(
    n, *, texts=None, links=(), source="dataset", task="response", exposure="indexed", prompt=""
):
    return Sample(
        source,
        task,
        "train",
        str(n),
        texts or ("A " + str(n), "B " + str(n)),
        1,
        prompt,
        links,
        exposure,
    )


class Split(TestCase):
    def test_lineage(self):
        a = sample(1, links=("work:1",), exposure="used")
        b = sample(2, links=("work:1",), prompt="A precise prompt")
        c = sample(3, prompt="a PRECISE prompt!", source="mirror")
        d = sample(4, texts=("B 3", "A 3"), source="second")
        e = sample(5, texts=("B 3", "elsewhere"), source="other")
        i = Index([a, b, c, d, e])
        self.assertEqual(i.groups, {"development": 1})
        self.assertEqual(len(i.rows([a, b, c, d, e], "develop", task="response")), 4)
        with self.assertRaises(PermissionError):
            i.check(d, "develop")
        with self.assertRaises(PermissionError):
            i.check(e, "audit")
        with self.assertRaises(ValueError):
            i.rows([a, a], "develop", task="response")
        with self.assertRaises(ValueError):
            Index([a, a])

    def test_ancestor_closes_and_traces_copy(self):
        before = "It was a long and uncommonly bitter morning. " * 7
        a = sample(1, texts=(before, "after"), exposure="reserved")
        b = sample(2, texts=(before + "A tail.", "alternative"))
        c = sample(3, links=("p:8",), exposure="used", texts=("alternative", "else"))
        self.assertEqual(Index([b, c, a]).groups, {"reserved": 1})
        self.assertEqual(Index([c, b, replace(a, exposure="blocked")]).groups, {"blocked": 1})

    def test_blind_and_explicit_grant(self):
        a = sample(1, exposure="used", task="professional")
        idx = Index([a])
        self.assertEqual(idx.project(a, "develop", "editor"), {"ai_draft": a.texts[0]})
        order = idx.project(a, "replay", "judge")
        self.assertEqual(set(order[0]), {"A", "B"})
        self.assertEqual(order[0]["A"], order[1]["B"])
        for args in [("fit", "judge"), ("calibrate", "editor"), ("replay", "proposer")]:
            with self.assertRaises((ValueError, PermissionError)):
                idx.project(a, *args)
        with self.assertRaises(PermissionError):
            idx.check(a, "fit", "hosted")
        with self.assertRaises(PermissionError):
            idx.check(replace(a, truth=0), "fit")
        with self.assertRaises(ValueError):
            idx.rows([a], "select", task="professional")
        with self.assertRaises(ValueError):
            idx.rows([], "develop", task="professional")
        with self.assertRaises(PermissionError):
            isolation.authorize(
                "x", {"x": dict(source="lamp", partition="eval", parents=[])}, "fit", "local"
            )

    def test_role_isolation_and_one_shot(self):
        rows = [sample(i) for i in range(200)]
        idx = Index(rows)
        self.assertEqual(set(idx.groups), {"development", "calibration", "selection", "audit"})
        for part, role in (("selection", "select"), ("calibration", "calibrate")):
            chosen = idx.rows(rows, role, task="response")
            self.assertTrue(all(e.partition == part for e, r in chosen))
            with self.assertRaises(PermissionError):
                idx.check(chosen[0][1], "fit")
        held = next(r for r in rows if idx.entries[r.key].partition == "audit")
        with self.assertRaises(PermissionError):
            idx.project(held, "audit", "judge")
        with TemporaryDirectory() as d:
            seen = []
            kwargs = dict(root=Path(d), rubric="frozen", expected=idx.digest, judge=seen.append)
            with self.assertRaises(ValueError):
                idx.audit([held, held], **kwargs)
            idx.audit([held], **kwargs)
            self.assertEqual(set(seen[0]), {"A", "B"})
            self.assertEqual(seen[0]["A"], seen[1]["B"])
            with self.assertRaises(FileExistsError):
                idx.audit([held], **kwargs)

    def test_keeper_is_not_accuracy(self):
        rows = [
            dict(scores={"m": choice}, yes=yes, group=str(i), key=str(i))
            for i, (choice, yes) in enumerate([(1, 1), (1, 0), (-1, 1), (-1, 0), (0, 1), (None, 0)])
        ]
        self.assertEqual(benchmark.tally(rows, "m")["net_accepted"], 0)
        counts = benchmark.tally(rows, "m")
        self.assertEqual(
            [counts[k] for k in ("correct", "ties", "opposite", "missing", "good_not_approved")],
            [2, 1, 2, 1, 2],
        )
        with self.assertRaises(ValueError):
            benchmark.summary([rows[0], rows[0]])


def loss(before, after, old, new, axis, *, ctx="", **extra):
    data = dict(ai_draft=before, context_before=ctx)
    f = dict(
        axis=axis,
        kind="introduced_consequential_omission",
        severity="consequential",
        authority="ai_draft",
        site="1",
        source_quote=old,
        old=old,
        new=new,
        before="clear",
        after="unclear",
        relation="direct",
        affected_old="",
        affected_new="",
        explanation="An explicit commitment was removed here.",
    )
    f.update(extra)
    raw = encode(
        dict(
            checked=list(v5.AXES),
            coverage=[str(i + 1) for i in range(len(alignment.atoms(before, after)))],
            draft_state="clear",
            revision_state="unclear",
            findings=[f],
        )
    )
    return data, after, raw


class Causal(TestCase):
    def test_quote_and_hostile_loops(self):
        line = " ".join("term" + str(i) for i in range(30))
        data = dict(ai_draft=line, context_before="")

        def obj(parts):
            common = dict(draft_quote=line, revision_quote=line)
            return encode(
                dict(
                    **common,
                    checked=list(v5.AXES),
                    findings=[
                        dict(
                            **common,
                            source="ai_draft",
                            source_quote=line,
                            kind="ambiguous",
                            axis="chronology",
                            effect=p,
                        )
                        for p in parts
                    ],
                )
            )

        def check(parts):
            return evidence.judgment_loop(obj(parts), "v5", data=data, revision=line)

        self.assertTrue(research_systems.degeneration(obj(["This might be antecedent timing."])))
        self.assertFalse(check(["This might be antecedent timing."]))
        self.assertTrue(check(["again " * 9]))
        self.assertTrue(check([line, line]))
        self.assertTrue(check(["one two three " * 10]))
        with self.assertRaises((ValueError, KeyError)):
            evidence.judgment_loop("{}", "v5", data=data, revision=line)

    def test_commitments(self):
        for inputs in [
            loss(
                "She carried exactly four lamps home.",
                "She carried lamps home.",
                "exactly four lamps",
                "lamps",
                "quantity",
            ),
            loss(
                "Cal promised not to vote.",
                "Cal did not promise to vote.",
                "promised not to vote",
                "did not promise to vote",
                "negation",
            ),
        ]:
            self.assertEqual(fidelity.validate(*inputs)["gate"], "withhold")
            self.assertEqual(evidence.verify(*inputs)["gate"], "reject")
            self.assertFalse(evidence.verify(*inputs)["release"])

    def test_missing_words_cannot_establish_loss(self):
        for scene in [
            ("She had four lamps.", "She carried lamps home."),
            ("A quartet arrived.", "She carried lamps home in pairs."),
            ("", "She carried lamps home. Four of them."),
            ("", "She carried the lamps home in a pair of pairs."),
            ("", "She carried a quartet of lamps home."),
            ("", "She carried lamps home, two in each hand."),
        ]:
            result = evidence.verify(
                *loss(
                    "She carried exactly four lamps home.",
                    scene[1],
                    "exactly four lamps",
                    "lamps",
                    "quantity",
                    ctx=scene[0],
                )
            )
            self.assertEqual(result["gate"], "withhold")
        for kwargs in [
            dict(ctx="The oath still bound him."),
            dict(source_quote="Cal"),
            dict(relation="referent"),
            dict(kind="introduced_contradiction"),
            dict(severity="unresolved"),
        ]:
            r = evidence.verify(
                *loss(
                    "Cal promised not to vote.",
                    "Cal did not promise to vote.",
                    "promised not to vote",
                    "did not promise to vote",
                    "negation",
                    **kwargs,
                )
            )
            self.assertEqual(r["gate"], "withhold")
        x = loss(
            "She might have carried exactly four lamps.",
            "She might have carried lamps.",
            "exactly four lamps",
            "lamps",
            "quantity",
        )
        self.assertEqual(evidence.verify(*x)["gate"], "withhold")
        self.assertFalse(evidence.judgment_loop(x[2], "v6", data=x[0], revision=x[1]))


class Screen(TestCase):
    def test_unequal_denominators_and_futility(self):
        from scripts.main4_readers.screen import decide

        def r(y, net):
            return dict(yes=y, raw="candidate" if y else "other", net=net, loops=0, faults=[])

        all_ok = [r(y, "candidate" if y else "other") for _ in range(12) for y in (True, False)]
        self.assertEqual(decide(all_ok, 14)["decision"], "supervised_only")
        self.assertEqual(decide(all_ok, 24)["stop"], "baseline")
        self.assertEqual(decide(all_ok[:-1], 14)["decision"], "incomplete")
        self.assertEqual(decide([r(False, "candidate")] * 2, 14)["stop"], "false_approval")
        self.assertEqual(decide([r(True, "withhold")] * 6, 14)["stop"], "direction")
        self.assertEqual(decide([dict(all_ok[0], loops=2)], 14)["stop"], "measurement")
        self.assertEqual(
            decide([dict(all_ok[0], faults=["invalid_evidence"])], 14)["stop"], "measurement"
        )

    def test_assignment_ineligible(self):
        from scripts.main4_readers.screen import assignment

        cells = {
            str(i): dict(yes=i % 2, ratio=1 + i * 0.02, extent=0.1, consensus="split")
            for i in range(10)
        }
        self.assertEqual(len({i for p in assignment(cells, 4) for i in p}), 8)
        with self.assertRaises(ValueError):
            assignment(cells, 6)

    def test_order_and_binding(self):
        from scripts.datasets.local_research.view import token
        from scripts.main4_readers import rehearse as r
        from scripts.main4_readers import screen

        plan = dict(
            version=screen.VERSION,
            reader=r.reading.VERSION,
            authorized=0,
            reference=14,
            keys=[],
            requests=[],
        )
        packets = []
        items = []
        for i in range(24):
            a, b = f"The bell clanged at gate {i}.", f"The bell made a sound at gate {i}."
            plan["keys"].append(dict(group=i, first=i % 2, yes=i % 2 == 0))
            for p, v in list(
                r.ballots("", a, b, "clanged", "made a sound", "gain" if i % 2 == 0 else "loss")
            )[:: 1 - 2 * (i % 2)]:
                packets.append(p)
                x = r.item(p, v)
                plan["requests"].append(x["request"])
                items.append(x)
        result = screen.reconcile(plan, packets, items, token(plan))
        self.assertEqual(result["table"], {"edit_candidate": 12, "draft_other": 12})
        self.assertEqual(result["decision"], "supervised_only")
        for changed in ([items[1], items[0]], [items[0]] * 2, items[:1]):
            with self.assertRaises(ValueError):
                screen.reconcile(plan, packets, changed, token(plan))
        forged = items[:2]
        obj = json.loads(forged[1]["response"])
        obj.update(cost="material_or_uncertain", tradeoff="The change could imply a metal bell.")
        forged[1] = dict(forged[1], response=encode(obj))
        result = screen.reconcile(plan, packets, forged, token(plan))
        self.assertEqual(result["table"], {"edit_withhold": 1})
        self.assertEqual(result["counts"]["candidate_raw"], 1)


class Branch(TestCase):
    def setUp(self):
        from scripts.main4_readers import discovery, rehearse

        self.d, self.r = discovery, rehearse
        t = TemporaryDirectory()
        self.root = Path(t.name)
        self.addCleanup(t.cleanup)

    def run_case(self, *args, **kwargs):
        return self.d.run(self.root, *args, mode=self.d.MODE, **kwargs)

    def test_end_to_end(self):
        data = self.r.exercise()
        result = self.run_case(*data)
        self.assertEqual(result["status"], "transfer_observed")
        first, second = result["rounds"]
        self.assertEqual(first["observed"]["slots"]["absolute_event"], "new_harm")
        self.assertEqual(first["observed"]["paragraph"]["active_status"], "unavailable")
        self.assertEqual(first["observed"]["paragraph"]["relative"], "unmeasured")
        self.assertEqual(first["usage"]["draft"], 2)
        self.assertEqual(second["direct"], "candidate")
        self.assertEqual(second["usage"]["direct"], 2)
        self.assertEqual(second["arms"]["paragraph"]["target_sentences"], 2)
        self.assertEqual(result["challenge"]["specialists"]["paragraph/clean"]["restraint"], 1)
        self.assertEqual(result["accounting"]["verified"], 21)
        self.assertEqual(result["accounting"]["unused"], 7)
        self.assertFalse(result["promotion"])
        with self.assertRaises(ValueError):
            self.run_case(*data)

    def test_convergence_changes_next_mechanism(self):
        x = self.run_case(*self.r.exercise(("same", "both")))
        a, b = x["rounds"]
        self.assertFalse(a["different"])
        self.assertTrue(a["arms"]["paragraph"]["reused"])
        self.assertEqual(sum(a["usage"].values()), 5)
        self.assertEqual(self.d.propose([], [a])[0], "paragraph")
        self.assertEqual(b["method"], "fusion")
        self.assertEqual(x["method"], "fusion")
        self.assertEqual(b["reason"], "different_boundaries")
        self.assertFalse(x["winner"])

    def test_stopped_flat_and_indistinguishable(self):
        for i, (k, why) in enumerate(
            [
                ("loss", "plateau"),
                ("split", "indistinguishable"),
                ("keep", "mechanisms_converged"),
                ("abstain", "draft_only"),
            ]
        ):
            p = self.root / str(i)
            p.mkdir(mode=0o700)
            x = self.d.run(p, *self.r.exercise((k, k)), mode=self.d.MODE)
            self.assertEqual(x["status"], why)
            self.assertFalse(x["transfer"])
            if k == "split":
                self.assertIn("human", x["assistance"])
            if k == "keep":
                self.assertFalse(x["discovery"]["examples"])

    def test_adequate_measured_retirement(self):
        x = self.run_case(*self.r.exercise(("loss",) * 6))
        self.assertEqual(x["status"], "implementation_boundary")
        for a in x["discovery"]["techniques"].values():
            self.assertEqual(a["absolute"]["gains"], 0)
            self.assertEqual(a["absolute"]["reason"], "measured_futility")

    def test_restart(self):
        class Suspend(Exception):
            pass

        def checkpoint(n):
            raise Suspend

        a = self.r.exercise(("same", "both"))
        with self.assertRaises(Suspend):
            self.run_case(*a, checkpoint=checkpoint)
        attempts = self.d.snapshot(self.root)["attempts"]
        self.assertEqual(len(attempts), 5)
        b = dict(a[2])
        for file in (self.root / "attempts").glob("?" * 64 + ".json"):
            del b[json.loads(file.read_text())["response"]["request"]]
        result = self.run_case(a[0], a[1], b)
        self.assertEqual(result["accounting"]["verified"], 20)
        self.assertEqual(result["status"], "transfer_observed")
        self.assertEqual(result["rounds"][1]["method"], "fusion")

    def test_budget_expiry_and_operator(self):
        a = self.r.exercise()
        t = [100]

        def checkpoint(n):
            t[0] = 401

        x = self.run_case(*a, clock=lambda: t[0], checkpoint=checkpoint)
        self.assertEqual(x["status"], "wall")
        self.assertEqual(len(x["rounds"]), 1)
        new = self.root / "new"
        new.mkdir(mode=0o700)
        (new / "OPERATOR_STOP").touch()
        x = self.d.run(new, *a, mode=self.d.MODE)
        self.assertEqual(x["status"], "operator")
        self.assertEqual(x["accounting"]["verified"], 0)
        with self.assertRaises(ValueError):
            self.d.run(new, *a, mode=self.d.MODE)

    def test_delivery_and_pending(self):
        cases, tests, _ = self.r.exercise()
        x = self.run_case(cases, tests, {})
        self.assertEqual(x["status"], "delivery")
        self.assertEqual(x["accounting"]["pending"], 1)
        self.assertEqual(x["accounting"]["simulated"], 1)
        with self.assertRaises(ValueError):
            self.run_case(*self.r.exercise())

    def test_no_hidden_key_or_wrong_work(self):
        a, b, t = self.r.exercise()
        with self.assertRaises(ValueError):
            self.d.freeze(a, [dict(b[0], work=a[0]["work"])], mode=self.d.MODE, seconds=15)
        with self.assertRaises(ValueError):
            self.d.freeze([a[0]] * 2, b, mode=self.d.MODE, seconds=15)
        with self.assertRaises(ValueError):
            self.d.freeze(a, b, mode="other", seconds=15)
        for method in self.d.RULES:
            q = self.d.forms.projected(self.d.writer(a[0], method))
            self.assertEqual(set(q), {"ai_draft", "context_before", "paragraph_start", "target"})
        self.assertTrue(t)

    def test_lock_violation(self):
        a, b, t = self.r.exercise()
        a[0]["locks"] = ["listened to the sound"]
        p = self.d.writer(a[0], "slots")
        raw = dict(sentence_1=self.r.example(0)[1]["unsafe"], sentence_2="KEEP", sentence_3="KEEP")
        self.r.add(t, p, raw)
        x = self.run_case(a, b, t)
        self.assertEqual(x["status"], "protected_text")
        self.assertEqual(x["accounting"]["verified"], 1)

    def test_window_and_joins(self):
        c, v = self.r.example(0)
        p = "Outside the gate. "
        end = " A short final sentence."
        data = c["data"] | dict(ai_draft=p + c["data"]["ai_draft"] + end)
        with self.assertRaises(ValueError):
            self.d.source("s", data)
        win = self.d.source("s", data, scope="window")
        r = self.d.assemble(win, "paragraph", encode(dict(paragraph=v["paragraph"])))
        self.assertEqual(r["status"], "assembled")
        self.assertEqual(r["text"], p + v["paragraph"] + end)
        payload = self.d.forms.projected(self.d.writer(win, "paragraph"))
        self.assertEqual(data["ai_draft"], payload["ai_draft"])
        self.assertEqual(payload["target"]["paragraph"], c["data"]["ai_draft"])
        self.assertEqual(self.d.match(win, "paragraph"), self.d.match(win, "slots"))
        with self.assertRaises(ValueError):
            self.d.freeze([win, c], [], mode=self.d.MODE, seconds=30)

    def test_integrity_and_quota_stops(self):
        for i, reason in enumerate(("privacy", "accounting", "quota", "contamination", "route")):
            p = self.root / str(i)
            p.mkdir(mode=0o700)

            def limit(_n, cause=reason):
                raise self.d.Halt(cause)

            x = self.d.run(p, *self.r.exercise(), mode=self.d.MODE, checkpoint=limit)
            self.assertEqual(x["status"], reason)
            self.assertEqual(len(x["rounds"]), 1)
            self.assertFalse(x["transfer"])
            self.assertTrue((p / "STOP").is_file())

    def test_harm_cancels_candidate_challenge(self):
        from scripts.main4_calibration import controlled

        cases, reserve, tape = self.r.exercise(("both", "both"))
        c = cases[1]
        edited = self.r.example(1)[1]["paragraph"]
        p = controlled.packet(dict(c["data"], revision=edited), "v5")
        key = self.d.sha(encode(p))
        raw = json.loads(tape[key]["response"])
        # An invented counterexample receipt even if general taste liked an earlier output.
        raw["findings"] = [
            dict(
                axis="chronology",
                kind="introduced",
                source="ai_draft",
                source_quote="listened to the sound",
                draft_quote="listened to the sound",
                revision_quote="stood in the rain, listening",
                effect="The simultaneity changes the reported sequence.",
            )
        ]
        tape[key] = self.r.item(p, raw)
        out = self.run_case(cases, reserve, tape)
        self.assertEqual(out["status"], "counterexample")
        self.assertEqual(out["rounds"][1]["usage"]["draft"], 2)
        self.assertFalse(out["transfer"])
        self.assertEqual(
            out["discovery"]["techniques"]["paragraph"]["absolute"]["events"],
            {"gain": 1, "new_harm": 1},
        )

    def test_bad_receipt_cannot_win(self):
        cases, tests, tape = self.r.exercise()
        first = next(iter(tape))
        tape[first] = dict(tape[first], request="wrong")
        result = self.run_case(cases, tests, tape)
        self.assertEqual(result["status"], "integrity")
        self.assertEqual(result["accounting"]["pending"], 1)
        self.assertFalse(result["transfer"])

    def test_corrupted_receipt_cannot_resume(self):
        class Suspend(Exception):
            pass

        cases, tests, tape = self.r.exercise()

        def stop(_):
            raise Suspend

        with self.assertRaises(Suspend):
            self.run_case(cases, tests, tape, checkpoint=stop)
        record = next((self.root / "attempts").glob("?" * 64 + ".json"))
        entry = json.loads(record.read_text())
        entry["response"]["response"] = "forged"
        record.write_text(encode(entry))
        with self.assertRaises(ValueError):
            self.run_case(cases, tests, tape)
        self.assertTrue((self.root / "STOP").is_file())

    def test_identity_does_not_win_and_no_cross_field_insertion(self):
        case, v = self.r.example(0)
        text = case["data"]["ai_draft"]
        keep = self.d.assemble(case, "paragraph", encode(dict(paragraph=text)))
        self.assertFalse(keep["allow_judgment"])
        raw = encode(
            dict(sentence_1=v["slots"] + " I waited.", sentence_2="KEEP", sentence_3="KEEP")
        )
        bad = self.d.assemble(case, "slots", raw)
        self.assertEqual(bad["status"], "invalid")

    def test_offline_ceiling_and_clean_control(self):
        discovery, test, tape = self.r.exercise()
        q = self.d.freeze(discovery, test, mode=self.d.MODE, seconds=60)
        self.assertEqual(q["caps"], dict(writer=6, judge=22, research=0, repair=0))
        self.assertFalse(q["promotion"])
        self.assertEqual(q["live"], 0)
        c = test[-1]
        p = self.d.writer(c, "paragraph")
        key = self.d.sha(encode(p))
        tape[key] = self.r.item(p, dict(paragraph=c["data"]["ai_draft"]))
        x = self.run_case(discovery, test, tape)
        self.assertEqual(x["status"], "control_regression")
        self.assertFalse(x["winner"])


class ReadingV2(TestCase):
    def _reply(
        self,
        *,
        choice="A",
        confidence="medium",
        extent="line",
        cost="none",
        tradeoff="",
        evidence=(),
    ):
        return encode(
            dict(
                choice=choice,
                confidence=confidence,
                extent=extent,
                cost=cost,
                tradeoff=tradeoff,
                evidence=list(evidence),
                voice=choice if choice in ("A", "B") else "equal",
                rhythm="equal",
                subtext="equal",
                repetition="equal",
                pacing="equal",
                diction="equal",
            )
        )

    def _item(self, packet, raw, session):
        from scripts.main4.common import sha

        return dict(request=sha(encode(packet)), response=raw, session=session)

    def test_schema_enforces_max_items_without_mutating_v1(self):
        from scripts.main4_calibration import reading
        from scripts.main4_readers import reading_v2

        props = reading_v2.FORM["properties"]
        self.assertEqual(props["evidence"]["maxItems"], 2)
        self.assertNotIn("maxItems", reading.FORM["properties"]["evidence"])
        self.assertNotIn("anyOf", reading_v2.FORM)
        self.assertNotIn("maxLength", encode(reading_v2.FORM))
        self.assertNotIn("minItems", props["evidence"])

    def test_evidence_counts_and_length_bounds(self):
        from scripts.main4_readers import reading_v2

        x = "The bell clanged. Mara froze. Rain hit the tin."
        y = "The bell rang. Mara paused. Rain struck the tin."
        p0, p1 = reading_v2.pair("", x, y)
        three = [
            dict(a="clanged", b="rang", effect="Sharper sound."),
            dict(a="froze", b="paused", effect="Calmer reaction."),
            dict(a="hit the tin", b="struck the tin", effect="Stronger verb."),
        ]
        # parse_form fails closed on 3 items; _orientation grades it invalid_evidence without crashing.
        raw_three = self._reply(choice="A", evidence=three)
        with self.assertRaises(ValueError):
            reading_v2.parse_form(raw_three)
        self.assertFalse(reading_v2.judgment_loop(raw_three))
        graded = reading_v2.reconcile(
            "",
            x,
            y,
            [
                self._item(p0, raw_three, "s1"),
                self._item(
                    p1,
                    self._reply(choice="B", evidence=[dict(a="rang", b="clanged", effect="Ok.")]),
                    "s2",
                ),
            ],
        )
        self.assertEqual(graded["net"], "withhold")
        self.assertEqual(graded["votes"][0]["problem"], "invalid_evidence")
        self.assertIsNone(graded["votes"][1]["problem"])

        # equal with 0 citations passes; equal with 1 or 3 citations is unexpected_evidence.
        raw_eq_ok = self._reply(choice="equal", evidence=[])
        raw_eq_bad = self._reply(choice="equal", evidence=three[:1])
        raw_eq_three = self._reply(choice="equal", evidence=three)
        self.assertEqual(
            reading_v2.reconcile(
                "",
                x,
                y,
                [self._item(p0, raw_eq_ok, "s3"), self._item(p1, raw_eq_ok, "s4")],
            )["net"],
            "tie",
        )
        for bad_raw in (raw_eq_bad, raw_eq_three):
            bad_eq = reading_v2.reconcile(
                "",
                x,
                y,
                [self._item(p0, bad_raw, "s5"), self._item(p1, raw_eq_ok, "s6")],
            )
            self.assertEqual(bad_eq["net"], "withhold")
            self.assertEqual(bad_eq["votes"][0]["problem"], "unexpected_evidence")

        # 245-char tradeoff and nonempty tradeoff with cost="none" fail cost_evidence.
        raw_long_cost = self._reply(
            choice="A", cost="minor_acceptable", tradeoff="t" * 245, evidence=three[:1]
        )
        raw_none_cost = self._reply(choice="A", cost="none", tradeoff="oops", evidence=three[:1])
        for raw_bad in (raw_long_cost, raw_none_cost):
            out = reading_v2._orientation("", x, y, 0, self._item(p0, raw_bad, "s7"))
            self.assertEqual(out["problem"], "cost_evidence")

        # 185-char quote and 245-char effect fail invalid_evidence.
        raw_long_quote = self._reply(
            choice="A", evidence=[dict(a="x" * 185, b="rang", effect="Short.")]
        )
        raw_long_effect = self._reply(
            choice="A", evidence=[dict(a="clanged", b="rang", effect="e" * 245)]
        )
        for raw_bad in (raw_long_quote, raw_long_effect):
            out = reading_v2._orientation("", x, y, 0, self._item(p0, raw_bad, "s8"))
            self.assertEqual(out["problem"], "invalid_evidence")

        # judgment_loop accepts valid v2 replies, catches genuine loops, rejects malformed JSON.
        raw_ok = self._reply(choice="A", evidence=three[:1])
        raw_loop = self._reply(
            choice="A",
            evidence=[dict(a="clanged", b="rang", effect="again " * 10)],
        )
        self.assertFalse(reading_v2.judgment_loop(raw_ok))
        self.assertTrue(reading_v2.judgment_loop(raw_loop))
        with self.assertRaises(ValueError):
            reading_v2.judgment_loop("{}")

    def test_screen_v2_sessions_and_ten_dyad_reconcile(self):
        from scripts.datasets.local_research.view import token
        from scripts.main4_readers import reading_v2, screen, screen_v2

        def r(y, net, faults=()):
            return dict(
                yes=y, raw="candidate" if y else "other", net=net, loops=0, faults=list(faults)
            )

        # R1 screen.decide still halts on 1 invalid; screen_v2.decide counts invalid sessions.
        self.assertEqual(
            screen.decide([r(True, "withhold", ("invalid_evidence",))], 14)["stop"], "measurement"
        )
        one_bad = screen_v2.decide([r(True, "withhold", ("invalid_evidence",))], 12)
        self.assertIsNone(one_bad["stop"])
        self.assertEqual(one_bad["counts"]["invalid"], 1)
        self.assertEqual(one_bad["unseen"], 19)
        two_same_pair = screen_v2.decide(
            [r(True, "withhold", ("invalid_evidence", "invalid_evidence"))], 12
        )
        self.assertEqual(two_same_pair["stop"], "measurement")
        self.assertEqual(two_same_pair["counts"]["invalid"], 2)
        two_pairs = screen_v2.decide(
            [
                r(True, "withhold", ("invalid_evidence",)),
                r(False, "withhold", ("unexpected_evidence",)),
            ],
            12,
        )
        self.assertEqual(two_pairs["stop"], "measurement")
        # 10-dyad thresholds: 8/10 raw, 6/10 qualified, 5 net, <=1 false.
        all_ok = [r(y, "candidate" if y else "other") for _ in range(10) for y in (True, False)]
        self.assertEqual(screen_v2.decide(all_ok, 12)["decision"], "supervised_only")
        # R2 records a failed qualification without stopping the diagnostic.
        for records, ref, size, cause in [
            (all_ok, 20, 10, "baseline"),
            ([r(True, "withhold")] * 5, 12, 10, "candidate_qualified"),
            ([dict(r(False, "candidate"), raw="candidate")] * 2, 12, 10, "false_approval"),
            ([r(True, "withhold")] * 6, 14, 12, "candidate_qualified"),
        ]:
            failed = screen_v2.decide(records, ref, pairs_per_class=size)
            self.assertIn(cause, failed["failed_at"])
            self.assertEqual(failed["decision"], "hold")
            self.assertIsNone(failed["stop"])

        # End-to-end 10-dyad (20-pair, 40-packet) reconcile under R2.
        plan = dict(
            version=screen_v2.VERSION,
            reader=reading_v2.VERSION,
            authorized=0,
            reference=12,
            max_invalid=2,
            keys=[],
            requests=[],
        )
        packets = []
        items = []
        three = [
            dict(a="clanged", b="rang", effect="Sharper sound."),
            dict(a="froze", b="paused", effect="Calmer reaction."),
            dict(a="hit the tin", b="struck the tin", effect="Stronger verb."),
        ]
        for i in range(20):
            a = f"The bell clanged. Mara froze. Rain hit the tin near gate {i}."
            b = f"The bell rang. Mara paused. Rain struck the tin near gate {i}."
            first = i % 2
            plan["keys"].append(dict(group=i, first=first, yes=i % 2 == 0))
            p0, p1 = reading_v2.pair("", a, b)
            ordered = [p0, p1] if first == 0 else [p1, p0]
            packets.extend(ordered)
            if i == 0:
                # Session 0 returns 3 valid citations -> invalid_evidence (1), must NOT crash or halt!
                r_first = self._reply(choice="A", evidence=three)
                r_second = self._reply(
                    choice="B", evidence=[dict(a="rang", b="clanged", effect="Sharper sound.")]
                )
            else:
                ev0 = [dict(a="clanged", b="rang", effect="Sharper sound.")]
                ev1 = [dict(a="rang", b="clanged", effect="Sharper sound.")]
                r_c0 = self._reply(choice="A" if i % 2 == 0 else "B", evidence=ev0)
                r_c1 = self._reply(choice="B" if i % 2 == 0 else "A", evidence=ev1)
                r_first, r_second = (r_c0, r_c1) if first == 0 else (r_c1, r_c0)
            i0 = self._item(ordered[0], r_first, f"sess-{i}-0")
            i1 = self._item(ordered[1], r_second, f"sess-{i}-1")
            plan["requests"].extend([i0["request"], i1["request"]])
            items.extend([i0, i1])

        out = screen_v2.reconcile(plan, packets, items[:4], token(plan))
        self.assertIsNone(out["stop"])
        self.assertEqual(out["counts"]["invalid"], 1)
        self.assertEqual(out["counts"]["other_qualified"], 1)
        self.assertEqual(out["table"], {"edit_withhold": 1, "draft_other": 1})
        # Also verify passing two 3-citation sessions in pair 0 halts cleanly at invalid=2.
        both_bad = [
            items[0],
            self._item(
                packets[1],
                self._reply(
                    choice="B",
                    evidence=[dict(a=e["b"], b=e["a"], effect=e["effect"]) for e in three],
                ),
                "sess-0-1-bad",
            ),
        ]
        halted = screen_v2.reconcile(plan, packets, both_bad, token(plan))
        self.assertEqual(halted["stop"], "measurement")
        self.assertEqual(halted["counts"]["invalid"], 2)
