"""Synthetic, provider-free tests for scoped decisions, private-study adapters and N1."""

from unittest import TestCase
from unittest.mock import Mock, patch

from scripts import research_a1 as a1
from scripts import research_autonomy as guard
from scripts import research_branches as branches
from scripts import research_stops as stops
from scripts import research_study as study
from scripts.research_cases import digest
from scripts.research_stops import StopPolicy


def delivery(event, key=0, axis="negation"):
    r = dict(
        outcome="rewrite",
        accepted=2,
        selected=3,
        diagnostics=dict(pool_size=8),
        rewritten_text=f"fixture {key}",
    )
    j = dict(gate="passed", story_audit=dict(gate="passed", findings={}), comparisons={})
    if event == "failure":
        j["gate"] = "fidelity"
        j["story_audit"] = dict(gate="fidelity", findings=dict(introduced=[{"axis": axis}]))
    elif event == "uncertain":
        j["gate"] = "fidelity_uncertain"
        j["story_audit"] = dict(gate="fidelity_uncertain", findings={"ambiguous": [{"axis": axis}]})
    elif event in ("keep", "invalid", "no_target", "veto"):
        r.update(outcome=event, accepted=0)
        if event == "veto":
            r["diagnostics"]["echo_targets"] = 3
        if event == "no_target":
            r.update(selected=0, diagnostics=dict(pool_size=0))
        j["gate"] = "skipped"
    elif event == "degeneration":
        r["diagnostics"]["degeneration"] = 1
        j["gate"] = "constraints"
    elif event == "bad_vote":
        j["gate"] = "unjudged"
        j["reason"] = "invalid_fidelity"
    else:
        winner = event in ("gain", "weak")
        choice = "candidate" if winner else "tie"
        votes = [
            dict(
                order=i,
                ticket=str(i),
                response=str(i),
                vote="candidate" if winner else "equal",
                sites=[0],
                quote_changed_ratio=0.01 if event == "weak" else 0.3,
            )
            for i in (0, 1)
        ]
        vote = dict(decision=choice, material_win=winner, shared_changes=[0], votes=votes)
        j["comparisons"] = {"draft": vote, "base": vote}
    return dict(result=r, judge=j)


class Fixed(TestCase):
    def setUp(self):
        self.drafts = [
            f"At the end of shift {i} I left the road and climbed the path across the dunes."
            for i in range(6)
        ]

    def simulate(self, events, first=1):
        observed = []

        def measure(data, info):
            k = info["position"] - 1
            self.assertEqual(data["ai_draft"], self.drafts[k])
            self.assertEqual(data["context_before"], "\n\n".join(self.drafts[:k]))
            self.assertEqual(info["work"], digest("one work"))
            row = delivery(events[k], k)
            if not row["result"]["accepted"]:
                row["result"]["rewritten_text"] = data["ai_draft"]
            return row["result"], row["judge"]

        rows = study.run_fixed(
            self.drafts,
            work="one work",
            measure=measure,
            record=lambda info, r, j, out: observed.append(out),
            first=first,
        )
        self.assertEqual(observed, rows)
        return rows

    def test_failure_first_and_last_leave_same_complete_denominator(self):
        events = ["failure", "gain", "weak", "uncertain", "keep", "invalid"]
        for order in (events, events[::-1]):
            rows = self.simulate(order)
            self.assertEqual(len(rows), 6)
            self.assertEqual(sum(r["credit"] for r in rows), 1)
            self.assertTrue(all(r["technique_action"] == "fixed" and not r["stop"] for r in rows))
            self.assertEqual(
                next(r for r in rows if r["outcome"] == "new_harm")["revision_action"], "reject"
            )

    def test_original_prefix_only_and_fixed_suffix(self):
        rows = self.simulate(["never", "failure", "gain", "failure", "failure", "failure"], first=2)
        self.assertEqual([r["position"] for r in rows], [2, 3, 4, 5, 6])
        x = " ".join(["two-words"] * 1100)
        data, _ = study.fixed_work([x, self.drafts[1]], work="one")[1]
        self.assertTrue(x.endswith(data["context_before"]))
        self.assertLessEqual(len(study.words(data["context_before"])), 1000)
        with self.assertRaises(ValueError):
            study.fixed_work(self.drafts * 2, work="one")

    def test_operator_or_transport_fault_never_advances(self):
        call = Mock(side_effect=RuntimeError("delivery"))
        with self.assertRaisesRegex(RuntimeError, "delivery"):
            study.run_fixed(self.drafts, work="one", measure=call, record=Mock())
        self.assertEqual(call.call_count, 1)
        for mode in StopPolicy:
            for event in stops.HARD:
                self.assertEqual(mode.decide(event).stop_campaign, event)
            self.assertEqual(mode.decide("unknown_signal").stop_campaign, "integrity")

    def test_repeated_measurement_or_degeneration_stops(self):
        for event, reason in (("bad_vote", "judge_failure"), ("degeneration", "degeneration")):
            rows = self.simulate([event, "keep", event, "gain", "gain", "gain"])
            self.assertEqual(len(rows), 3)
            self.assertEqual(rows[-1]["stop"], reason)

    def test_modes_and_clearance_are_independent(self):
        self.assertEqual(StopPolicy.CONFIRMATION.decide("new_harm").technique_action, "fail_arm")
        self.assertEqual(StopPolicy.PRODUCTION.decide("new_harm").revision_action, "keep")
        self.assertIsNone(StopPolicy.DISCOVERY.decide("new_harm").stop_campaign)
        decision = study.disposition(**delivery("uncertain"))
        self.assertEqual(decision["revision_action"], "withhold")
        forged = delivery("gain")
        forged["judge"].pop("story_audit")
        with self.assertRaises(ValueError):
            study.disposition(**forged)
        withheld = delivery("gain")
        del withheld["judge"]["comparisons"]["base"]
        self.assertTrue(study.disposition(**withheld)["credit"])
        self.assertFalse(study.disposition(**withheld, mode=StopPolicy.DISCOVERY)["credit"])

    def test_mutation_or_false_identity_fails_before_the_next_beat(self):
        def changed(data, info):
            row = delivery("gain")
            data["ai_draft"] = "changed"
            return row["result"], row["judge"]

        def unchanged(data, info):
            row = delivery("gain")
            return dict(row["result"], rewritten_text=data["ai_draft"]), row["judge"]

        for callback in (changed, unchanged):
            record = Mock()
            with self.assertRaises(ValueError):
                study.run_fixed(self.drafts, work="one", measure=callback, record=record)
            record.assert_not_called()


class Evidence(TestCase):
    def test_split_preference_preserves_the_source_denominator(self):
        case = delivery("tie")
        case["judge"]["gate"] = "unjudged"
        row = stops.observation("one", "part", delivery("keep"), case, "inconclusive")
        self.assertTrue(row["assessed"])
        self.assertFalse(row["measured"])

    @staticmethod
    def sample(i, event, work="one", prior="tie", axis="negation"):
        outcome = {"failure": "unsafe", "gain": "gain", "tie": "no_gain"}.get(event, "unmeasured")
        return stops.observation(work, i, delivery(prior), delivery(event, i, axis), outcome)

    def assess(self, *events):
        return stops.assess_implementation(
            [self.sample(i, e) for i, e in enumerate(events)], multi_work=False
        )

    def test_repeats_shared_input_and_opportunity_floor(self):
        repeat = self.sample(0, "failure")
        r = stops.assess_implementation([repeat] * 8, multi_work=False)
        self.assertEqual(r["safety_comparisons"], 1)
        self.assertEqual(r["technique_action"], "record")
        self.assertAlmostEqual(r["failure_tail_advisory"], 0.84)
        self.assertEqual(self.sample(0, "failure", prior="failure")["differential"], [])
        self.assertEqual(self.assess(*["no_target"] * 10)["technique_action"], "defer")
        self.assertEqual(self.assess(*["keep"] * 10)["measured"], 0)
        self.assertEqual(self.assess(*["failure"] * 3)["technique_action"], "record")
        self.assertEqual(
            self.assess("failure", "failure", "failure", "tie")["reason"], "systemic_drift"
        )

    def test_cross_work_and_failure_axis_support(self):
        records = [self.sample(i, "failure" if i < 3 else "tie") for i in range(4)]
        self.assertEqual(
            stops.assess_implementation(records, multi_work=True)["technique_action"], "record"
        )
        records[0] = self.sample(0, "failure", "second", axis="actor")
        self.assertEqual(
            stops.assess_implementation(records, multi_work=True)["technique_action"], "record"
        )
        records[0] = self.sample(0, "failure", "second")
        r = stops.assess_implementation(records, multi_work=True)
        self.assertEqual(r["technique_action"], "retire_implementation")
        self.assertAlmostEqual(r["failure_tail_advisory"], 0.91296)

    def test_pause_vs_futility(self):
        self.assertEqual(
            self.assess("uncertain", "uncertain", "tie", "tie", "tie")["reason"], "source_ambiguity"
        )
        self.assertEqual(self.assess("veto", "invalid", "tie", "tie")["reason"], "writer_format")
        self.assertEqual(self.assess(*["tie"] * 5)["technique_action"], "record")
        self.assertEqual(self.assess(*["tie"] * 6)["reason"], "measured_futility")
        self.assertEqual(self.assess("gain", *(["tie"] * 9))["technique_action"], "record")

    def test_tallies_survive_branch_state_and_do_not_retire_a_family(self):
        state = branches.initial(a1.MODEL)
        active = state["active"]
        base = active["editor"]
        arms = dict(base=base, challenger=base | {"instruction": "voice"})
        for n in (1, 2):
            tasks = [str(n) + "a", str(n) + "b"]
            rows = dict(
                base={t: delivery("tie") for t in tasks},
                challenger={t: delivery("failure", t) for t in tasks},
            )
            history = [dict(arm=arm, round=n) for arm in arms]
            state, action, _, comp = branches.advance(
                state,
                arms,
                rows,
                dict(branch=active),
                history,
                attributed=True,
                provenance={t: (t, t) for t in tasks},
            )
            self.assertEqual(comp["challenger"]["implementation"]["opportunities"], 2 * n)
            self.assertEqual(action, "keep" if n == 1 else "retire")
        self.assertEqual(state["retired"], [branches.direction(base, {"instruction": "voice"})])
        self.assertNotIn(branches.direction(base, {"instruction": "concrete"}), state["retired"])

    def test_integrity_boundaries_and_ordinary_harm(self):
        report = dict(
            history=[{"applied_edits": 2}],
            comparison={
                "challenger": dict(outcomes={"first": "unsafe"}, new_failure=1, harm=True, failed=False)
            },
        )
        self.assertIsNone(a1.screen_stop(report, None))
        self.assertEqual(a1.screen_stop(report, "wall"), "wall")
        report["history"][0]["control_regression"] = True
        self.assertEqual(a1.screen_stop(report, None), "control_regression")

    def test_repeated_corruption_outranks_a_numerical_lead(self):
        for signal, reason in (
            ("degeneration", "degeneration"),
            ("invalid_measurements", "judge_failure"),
        ):
            report = dict(history=[{"arm": "base", signal: 2}], next={}, comparison={})
            self.assertEqual(guard.boundary([report], available=6, size=2)[0], reason)


class Recovery(TestCase):
    def setUp(self):
        self.old = [
            "A bell rang above the station.",
            "Nia did not sign the lease.",
            "Rain pattered on the roof.",
        ]
        self.new = [
            "A bell chimed above the station.",
            "Nia signed the lease.",
            "Rain drummed on the roof.",
        ]

    def recover(self, *, sep="\n\n", links=(), witness=None):
        x, y = (sep.join(q) for q in (self.old, self.new))
        sites = [[x.index(line), x.index(line) + len(line)] for line in self.old]
        report = dict(
            gate="fidelity",
            findings=dict(
                ambiguous=[],
                input_conflict=[],
                unresolved=[],
                introduced=[dict(draft_quote=witness or self.old[1], revision_quote=self.new[1])],
            ),
        )
        result = dict(rewritten_text=y, accepted=3, diagnostics=dict(applied_sites=sites))
        recovered = study.recover(x, result, report, links=links)
        self.assertFalse(recovered["credit"])
        return recovered

    def test_exact_dependency_group_reassembly_requires_new_review(self):
        item = self.recover()
        self.assertEqual(item["text"], "\n\n".join([self.new[0], self.old[1], self.new[2]]))
        self.assertEqual(item["status"], "needs_fresh_review")
        self.assertEqual(item["fragment_count"], 2)
        self.assertAlmostEqual(item["surviving_changed_ratio"], 2 / 3)
        self.assertEqual(self.recover(links=[(1, 2)])["restored"], [1, 2])
        self.assertEqual(self.recover(links=[(0, 2), (1, 2)])["status"], "all_restored")
        self.assertEqual(self.recover(sep=" ")["status"], "all_restored")

    def test_unresolved_location_or_join_never_yields_a_candidate(self):
        self.assertEqual(self.recover(witness="nothing here")["status"], "ambiguous_witness")
        self.assertEqual(self.recover(witness=self.old[0])["status"], "unlocalized")
        real = study.alignment.assemble

        def reject_mixed(a, b, plan, retain):
            if len(retain) == 2:
                return dict(text=a, status="broken")
            return real(a, b, plan, retain)

        with patch.object(study.alignment, "assemble", reject_mixed):
            self.assertEqual(self.recover()["status"], "unsafe_join")

    def test_possible_pronoun_link_rolls_back_its_neighbor(self):
        self.old[2] = "She folded the paper."
        self.new[2] = "She folded it twice."
        self.assertEqual(self.recover()["restored"], [1, 2])


class Budget(TestCase):
    def test_phase_order_role_ceilings_and_closed_reserve(self):
        self.assertEqual(sum(study.PHASE_CAPS.values()), 100)
        charges = [("baseline", "writer")] * 5
        with self.assertRaises(ValueError):
            study.check_attempt(charges, "baseline", "writer")
        with self.assertRaises(ValueError):
            study.check_attempt(charges, "recovery", "writer")
        with self.assertRaises(ValueError):
            study.check_attempt(charges, "reserve", "writer")
        with self.assertRaises(ValueError):
            study.check_attempt(charges + [("recovery", "fidelity")], "baseline", "literary")
        study.check_attempt(charges, "reserve", "writer", reserve_released=True)

    def test_all_100_possible_reservations_obey_separate_limits(self):
        # Boundary test only. An actual run cannot exhaust mutually exclusive outcomes.
        charges = []
        for phase, limits in (
            ("baseline", dict(writer=5, fidelity=5, literary=10)),
            ("recovery", dict(fidelity=6, literary=12)),
            ("discovery", dict(writer=6, fidelity=6, literary=24, research=10)),
            ("reserve", dict(writer=2, fidelity=6, literary=8)),
        ):
            for role, count in limits.items():
                for _ in range(count):
                    study.check_attempt(charges, phase, role, reserve_released=phase == "reserve")
                    charges.append((phase, role))
                with self.assertRaises(ValueError):
                    study.check_attempt(charges, phase, role, reserve_released=True)
        self.assertEqual(len(charges), 100)
