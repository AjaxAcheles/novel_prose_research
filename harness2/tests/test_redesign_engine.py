"""Research boundaries, diagnostic specificity and actual downstream choice."""

from unittest import TestCase, skipUnless
from unittest.mock import patch

from harness2.benchmarks.novel_prose import NovelProseAdapter

from scripts.main4_redesign import (
    baseline,
    boundary_check,
    codec,
    cycle,
    discover,
    host,
    indexed,
    marker_audit,
    mutations,
    opportunity,
    panel,
    style,
)
from scripts.main4_redesign.common import RUN, data, encode, old_bytes
from scripts.research_cases import digest

REGISTERED = (RUN / "memory/cycle.json").is_file()


class Discovery(TestCase):
    def test_off_and_wrong_adapter(self):
        adapter = NovelProseAdapter(rewrite_research=True)
        with patch.object(host, "Boundaries", side_effect=AssertionError("Unexpected activation")):
            self.assertIsNone(adapter.editorial_research_hooks())
            with self.assertRaises(ValueError):
                adapter.editorial_research_hooks(experimental_failure_memory=1)
            adapter._scenes = {"s": "not empty"}
            with self.assertRaises(ValueError):
                adapter.editorial_research_hooks(experimental_failure_memory=True)
            adapter._scenes = {}
            adapter.rewrite_research = False
            with self.assertRaises(ValueError):
                adapter.editorial_research_hooks(experimental_failure_memory=True)

    @skipUnless(REGISTERED, "Local research bundle only")
    def test_unchanged_static_scheduling(self):
        self.assertEqual(baseline.snapshot(), data("memory/defaults.json"))
        with self.assertRaises(ValueError):
            cycle.execute(experimental_failure_memory=False)

    def test_no_selection_from_one_source_and_no_unretirement(self):
        record = discover.observation("She sat at the door.", "She was at the door.")
        self.assertEqual(record["inferred"], "posture")
        self.assertNotIn("door", encode(record))
        self.assertEqual(digest(record["observed"]), record["evidence_id"])
        one = record | {"group": "one", "status": "failure"}
        two = one | {"group": "two"}
        self.assertIsNone(discover.infer([one, one, one])[0])
        self.assertEqual(discover.infer([one, two])[0], "posture")
        self.assertIsNone(discover.infer([one, two], ["posture"])[0])
        self.assertIsNone(
            discover.infer([one, two, one | {"status": "benign"}, two | {"status": "benign"}])[0]
        )
        with self.assertRaises(ValueError):
            discover.infer([one | {"observed": {}}])

    def test_conflict_and_substitution(self):
        conflicting = discover.observation("She might have been standing there.", "She was there.")
        self.assertIsNone(conflicting["inferred"])
        self.assertTrue(conflicting["uncertain"])
        self.assertIsNone(
            discover.observation("He sat in a booth.", "He was seated in a booth.")["inferred"]
        )
        self.assertIsNone(discover.observation("He stood.", "He stood there.")["inferred"])
        self.assertIsNone(
            discover.observation(
                "She began one and finished two.", "She finished one and began two."
            )["inferred"]
        )

    def test_no_executable_memory_or_hypothesis_accumulation(self):
        with self.assertRaises(ValueError):
            host.program("break out")
        with self.assertRaises(ValueError):
            host.validate_lesson([{"component": "stress.aspect"}])
        with self.assertRaises(ValueError):
            host.validate_lesson([{"component": "candidate.aspect"}] * 2)
        with self.assertRaises(ValueError):
            host.ProposalBus().research("other", "{}")

    def test_induced_exchange_reversible_and_no_tied_reuse(self):
        a = "Rin owns the shop and rents the flat."
        b = "Rin rents the shop and owns the flat."
        op = mutations.signature(a, b)
        self.assertIsNotNone(op)
        self.assertNotIn("Rin", str(op))
        trap, safe = mutations.mutate(a, op)
        self.assertEqual(trap, b)
        self.assertEqual(mutations.mutate(b, op)[0], a)
        self.assertIsNone(mutations.signature(a, safe))
        self.assertIsNone(mutations.mutate("The manager went home.", op))
        self.assertIsNone(mutations.signature("A and B and C", "B and A and C"))

    def test_matched_arm_assessment_checks_the_union(self):
        cases = cycle.challenges("aspect")
        table = cycle.feature_table(cases)
        metrics = {
            m: cycle.assess(cases, [i for i, x in enumerate(table) if host.permit(m, x)])[
                "summaries"
            ]
            for m in ("aspect", "all", "largest", "fallback")
        }
        self.assertEqual(metrics["aspect"]["transfer"]["exact"], 7)
        self.assertEqual(metrics["aspect"]["exception"]["harm"], 1)
        self.assertEqual(metrics["largest"]["transfer"]["exact"], 2)
        self.assertEqual(metrics["all"]["different_safe_cue"]["other_kept"], 0)
        self.assertEqual(metrics["fallback"]["transfer"]["exact"], 0)

    @skipUnless(REGISTERED, "Local research bundle only")
    def test_no_worker_on_repeat_and_negative_evidence_survives(self):
        with (
            patch.object(host.editor, "choose", side_effect=AssertionError("Worker in replay")),
            patch.object(host.evidence, "publish", side_effect=AssertionError("New shared write")),
        ):
            report = boundary_check.execute(True)
            self.assertEqual(len(report["negative_tests"]), 9)
            self.assertNotEqual(
                report["with_old_positive_only"], report["with_negative_memory_after_restart"]
            )
            again = cycle.execute(experimental_failure_memory=True)
            self.assertEqual(again["decision"]["retire"], [again["choice"]])
            self.assertEqual(again["actual_inference"], 0)

    def test_excluded_paths_before_open(self):
        for name in ("reader/forbidden", "returns/forbidden", "admin/forbidden"):
            with self.assertRaises(ValueError):
                old_bytes(name)


class Markers(TestCase):
    def test_count_and_multi_do_not_collapse(self):
        x = {"added": {"still": 1, "first time": 1}, "removed": {"creep": 1}, "count": 1}
        self.assertEqual(marker_audit.reasons(x), ["new_cliche", "marker_count"])
        self.assertEqual(marker_audit.reasons(x, {"first time"}), [])
        self.assertEqual(marker_audit.reasons(x, {"still"}), ["new_cliche"])
        self.assertEqual(marker_audit.reasons(x, {"creep", "first time"}, True), ["marker_count"])

    def test_exceptions_and_no_auto_veto(self):
        for s in (
            "“A storm of doubt,” he said.",
            "The museum title was A Storm of Doubt.",
            "I could hear him.",
        ):
            self.assertFalse(style.inspect("", s)["high"])
        self.assertTrue(style.inspect("", "A storm of doubt swept over him.")["high"])
        self.assertFalse(style.inspect("", "A storm of doubt swept over him.")["automatic_veto"])
        self.assertFalse(
            style.inspect("A storm of anger rose.", "A tempest of anger rose.")["high"]
        )
        self.assertIsNone(style.inspect("", "Something changed.")["safe"])

    @skipUnless(REGISTERED, "Local research bundle only")
    def test_fixed_panel(self):
        summary = data("veto/summary.json")
        self.assertEqual([summary[x]["n"] for x in ("all", "passed", "quality_wins")], [58, 18, 9])
        self.assertEqual(
            summary["all"]["reasons"],
            {"new_cliche": 35, "new_cliche+marker_count": 4, "marker_count": 19},
        )
        self.assertEqual(summary["ablations"]["both_off"]["action_rounds"], [13, 30, 37, 59])
        self.assertEqual(summary["quality_wins"]["eligible_except_veto"], 0)
        self.assertEqual(data("veto/sensitivity.json")["different_recipe_count"], [])
        self.assertFalse(data("veto/challenge.json")["repeat_study"])


class Addresses(TestCase):
    def setUp(self):
        self.source = {
            "prefix": "They waited.",
            "draft": "Here was the first lock.\n\nI saw a dog.\n\nI saw a cat.",
            "contract": {"locks": ["first lock"], "details": [], "requirements": []},
        }
        self.ranges = [[2, 2], [3, 3]]
        self.binding = digest(opportunity.packet(self.source, self.ranges))

    def apply(self, vals):
        return opportunity.compose(self.source, self.ranges, encode({"text": vals}), self.binding)

    def test_whole_text_and_layout(self):
        text, r = self.apply(["A dog.\n\nA second one.", "KEEP"])
        self.assertEqual(
            text, "Here was the first lock.\n\nA dog.\n\nA second one.\n\nI saw a cat."
        )
        self.assertEqual(codec.undo(text, r), self.source["draft"])
        self.assertEqual(self.apply(["KEEP", "KEEP"])[0], self.source["draft"])

    def test_malformed_slots_and_staleness(self):
        for bad in (
            ["KEEP"],
            ["KEEP"] * 3,
            ["I saw a dog.", "KEEP"],
            ["first lock", "KEEP"],
            ["", "KEEP"],
            ["A.\nB.", "KEEP"],
            ["KEEP and more", "KEEP"],
            ["A.\r\nB.", "KEEP"],
        ):
            with self.assertRaises(ValueError):
                self.apply(bad)
        self.source["prefix"] = "Changed source."
        with self.assertRaises(ValueError):
            self.apply(["KEEP", "KEEP"])
        for ranges in ([], [[True, 1]], [[2, 3], [3, 3]], [[2, 4]], [[2, 2], [1, 1]]):
            with self.assertRaises(ValueError):
                opportunity.packet(self.source, ranges)

    def test_block_dictionary_pointer_rejects_ambiguous_encoding(self):
        self.assertEqual(indexed.pointers(["Paris", " was", " wet"], " was wet"), "@001002")
        for case in ("000001#03\n", "000001@000000\n", "000001@000002\n", "000000#00"):
            with self.assertRaises(ValueError):
                indexed.read(case, ["old"], ["new"])
        book = {"a": [codec.Change(0, 1, "private")] * 3, "b": [codec.Change(0, 1, "others")] * 2}
        self.assertEqual(indexed.dictionary(book, "a"), ["others"])

    def test_local_vs_context_and_early_selection(self):
        text = "Fall before the bell"
        self.assertEqual(opportunity.repetition(text), 0)
        self.assertGreater(opportunity.repetition(text, "Fall before the bell"), 0)
        self.assertGreater(opportunity.repetition(text + ". " + text + "."), 0)
        self.assertEqual(
            opportunity.pick(opportunity.rank("", "A.\n\nWe went home on foot."), "first", 1)[0][
                "paragraph"
            ],
            2,
        )


class ContextWindows(TestCase):
    def test_bounds_and_optimality(self):
        for before, in_bounds in (
            (499, False),
            (500, True),
            (749, True),
            (750, True),
            (1000, True),
            (1001, False),
        ):
            self.assertEqual(
                panel.cell({"draft_words": 1500, "prefix_words": before}) is not None, in_bounds
            )
        candidates = [(0, "a", panel.CELLS[1]), (0, "b", panel.CELLS[0]), (1, "c", panel.CELLS[1])]
        self.assertEqual(set(panel.matching(candidates)), {"b", "c"})
        self.assertEqual(panel.matching(candidates), panel.matching(candidates[::-1]))

    @skipUnless(REGISTERED, "Local research bundle only")
    def test_no_real_data_and_no_authority(self):
        r = panel.exercise()
        self.assertEqual(r["cases"]["balanced"]["distinct_works"], 12)
        self.assertEqual(r["cases"]["bridge"]["distinct_works"], 0)
        self.assertEqual(r["cases"]["exposed"]["distinct_works"], 0)
        self.assertFalse(
            any(
                row[k]
                for row in r["cases"].values()
                for k in ("dispatch", "user_material_read", "training", "confirmation", "promotion")
            )
        )
        with self.assertRaises(ValueError):
            panel.screen([], {}, "2026-12-27", set())


@skipUnless((RUN / "memory/continuation.json").is_file(), "Local research bundle only")
class Continuation(TestCase):
    def test_new_identity_and_negative_history(self):
        from scripts.main4_redesign import succession

        with (
            patch.object(
                host.evidence, "publish", side_effect=AssertionError("Published proposal")
            ),
            patch.object(host.editor, "choose", side_effect=AssertionError("Premature worker")),
        ):
            x = succession.execute(True)
            c = x["card"]
            self.assertFalse(c["dispatch"] or c["published"] or c["promotion"])
            self.assertNotEqual(c["source"], c["projection"]["source"])
            self.assertEqual(x["unfiltered_top_one"], "stress.aspect")
            self.assertEqual(x["scoped_after_load"], "candidate.degree")
            self.assertNotIn(x["scoped_after_load"], x["unfiltered_under_load"])
            self.assertEqual(
                set(x["rejected"]),
                {
                    "reuse_old_source",
                    "stale_parent",
                    "changed",
                    "unbound",
                    "duplicate",
                    "uncited",
                    "retired",
                },
            )
