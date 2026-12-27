"""Small, invented-only software tests. Never load real manuscripts here."""

import copy
import unittest
from dataclasses import replace

from scripts.main4 import (
    alignment,
    authority,
    discovery,
    engine,
    mechanism,
    nomination,
    operations,
    opportunity,
    scope_challenge,
)


class Authorizations(unittest.TestCase):
    def setUp(self):
        self.fact = authority.Difference(
            "Ali sat nearby.", "At dawn.", "Ali was nearby.", "sat", "loss", "incidental"
        )

    def test_grant_and_revocation(self):
        d = self.fact
        checked = authority.binding(d)

        def current(item):
            return authority.disposition(item, "bounded", checked)

        self.assertEqual(current(d), "keep")
        self.assertEqual(current(replace(d, prefix="At dusk.")), "refer")
        self.assertEqual(current(replace(d, candidate="Ali arrived.")), "refer")
        self.assertEqual(current(replace(d, lock=True)), "restore")
        self.assertEqual(current(replace(d, authority="conflict")), "refer")
        self.assertEqual(current(replace(d, authority="committed")), "restore")
        self.assertEqual(current(replace(d, authority="outline")), "restore")
        self.assertEqual(current(replace(d, status="contradiction")), "restore")
        self.assertEqual(current(replace(d, importance="unknown")), "refer")
        self.assertEqual(authority.disposition(d, "strict", checked), "restore")

    def test_permission_cases(self):
        d = authority.work()
        self.assertEqual(d["n"], 60)
        self.assertEqual(d["by_policy"]["blanket"]["unlicensed"], 15)
        self.assertEqual(d["by_policy"]["strict"]["unnecessary_restore"], 10)
        self.assertEqual(d["by_policy"]["bounded"]["exact_route"], 60)

    def test_bound_material(self):
        t = "Ada took it. Ian took it next."
        records = [
            authority.bind(t, "item", "Ada", "Ada took it.", end=3),
            authority.bind(t, "item", "Ian", "Ian took it next.", start=3),
        ]
        pieces = {"accepted:1": t}
        self.assertEqual(authority.lookup(pieces, records, "item", 2), ("Ada", "located"))
        self.assertEqual(authority.lookup(pieces, records, "item", 3), ("Ian", "located"))
        self.assertEqual(authority.lookup({}, records, "item", 3), (None, "stale_or_unavailable"))
        bad = [replace(records[0], end=4), records[1]]
        self.assertEqual(authority.lookup(pieces, bad, "item", 3), (None, "conflict"))
        bad = [replace(records[0], lo=1)]
        self.assertEqual(authority.lookup(pieces, bad, "item", 2), (None, "stale_or_unavailable"))
        self.assertEqual(authority.ledger_cases()["answerable"], 8)


class Opportunity(unittest.TestCase):
    def test_stale_edit(self):
        a = "She made a decision to go."
        option = operations.propose(a)
        self.assertEqual(operations.paint(a, option), "She decided to go.")
        with self.assertRaises(ValueError):
            operations.paint("Later. " + a, option)
        with self.assertRaises(ValueError):
            operations.paint(a, option + option)
        self.assertFalse(operations.choose(operations.propose(a, locks=("decision",)), 1))

    def test_challenge_counts(self):
        result = opportunity.evaluate()
        self.assertEqual(len(result["cards"]), 32)
        self.assertFalse(any(v["guarded"]["repeat_study"] for v in result["stats"].values()))

    def test_only_text(self):
        rows = nomination.rank(
            "Too short.\n\nIt was an open and shut case.\n\nThe horses came down the long path."
        )
        self.assertEqual([x["paragraph"] for x in rows], [2, 3])
        self.assertEqual(nomination.shortlist(rows, "frames", 1)[0]["paragraph"], 2)


class Replay(unittest.TestCase):
    def observations(self):
        return [
            {
                "phase": "initial",
                "component": engine.RULE,
                "result": {"prevented": 4, "benign_preserved": 4, "cleanups": 8},
            },
            {
                "phase": "counterexample",
                "component": engine.RULE,
                "result": {"harm_left": 1, "unresolved": 0},
            },
            {"phase": "ranking", "component": "rank", "result": {"threshold": False}},
            {
                "phase": "nomination",
                "component": "nom",
                "result": {"trap_actions": 1, "advanced": []},
            },
        ]

    def test_shadow(self):
        obs = self.observations()
        rows = discovery.journal(obs)
        out = discovery.recover(rows, obs)
        self.assertFalse(out["production_authority"] or out["eligible_for_live_dispatch"])
        self.assertIn(engine.RULE, out["branch"]["retired"])
        bad = copy.deepcopy(rows)
        bad[1]["entry"]["observation"]["result"]["harm_left"] = 0
        for invalid in (bad, rows[:-1], rows[::-1], rows + rows):
            with self.assertRaises(ValueError):
                discovery.recover(invalid, obs)

    def test_in_memory_only(self):
        obs = {"coarse": {"action": 1}, "reviewed_subtype": "posture", "region_cues": ["posture"]}
        ledger = engine.lessons(obs, {"ranking": {}, "warning_filter": False, "traps": 1})
        recall = engine.retrieve(ledger)
        self.assertEqual(engine.constraints(recall, ledger), [engine.RULE])
        recall[0]["component"] = "other"
        with self.assertRaises(ValueError):
            engine.constraints(recall, ledger)
        results = mechanism.score(engine.RULE)["totals"]
        self.assertEqual(results["joint"], 8)
        self.assertFalse(engine.policy_decision(results)["promotion"])

    def test_adversarial_order_is_a_known_limit(self):
        # No release endorsement for a multiset comparison.
        failures = 0
        for _, src, harm, _ in scope_challenge.CHALLENGE:
            trial = engine.render(src, harm, alignment.plan(src, harm), engine.RULE)
            failures += trial["text"] == harm
        self.assertEqual(failures, 4)

    def test_scheduler_boundary(self):
        queue = engine.queue({"traps": True, "warning_filter": False}, 2, attempts=100)
        self.assertFalse(any(x["automatic_execution"] and x["ceiling"] > 0 for x in queue))
        snapshot = engine.record_snapshot(queue[0], [1, 2])
        self.assertEqual(set(snapshot), {"exploratory_schedule"})
        self.assertEqual(
            snapshot["exploratory_schedule"]["research_schedule"]["completed"][0]["scores"], []
        )
        with self.assertRaises(ValueError):
            engine.record_snapshot(queue[-1], [1])
