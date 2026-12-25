# ruff: noqa: E402 - initialize the repository import path before script imports
import json
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock

from harness2.benchmarks.novel_prose import workspace

workspace()
from scripts.candidate_isolation import probe_isolation
from scripts.research_cases import digest

from scripts import policy_rehearsal as sim
from scripts import research_policy as p
from scripts import research_schedule as sched


class Policy(TestCase):
    def setUp(self):
        d = TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        self.obs = [{"reason": "no_target", "count": 4, "private": "unseen"}]
        self.plan = p.propose_successor(p.BASE, self.obs, sim.CAPS)

    def state(self):
        return json.loads((self.root / "policy.json").read_text())

    def panel(self, start=0, stage="screen", plan=None):
        plan = plan or self.plan
        panel = list(range(start, start + (3 if stage == "confirm" else 5)))
        arms = p.fork_trial(
            p.BASE,
            plan,
            {
                "panel": panel,
                "reserve": [5, 6, 7],
                "settings": sim.SETTINGS,
                "caps": sim.CAPS,
                "memory": [],
            },
        )
        for arm in arms.values():
            arm.update(
                rows={i: sim.probe(arm["policy"]["selection"], i) for i in panel},
                control="local_abstention",
                verified=True,
                unsafe=False,
            )
        return arms, panel

    def step(self, start, stage, *, harm=False, loss=False, fresh=True, interrupt=None):
        arms, panel = self.panel(start, stage)
        if harm:
            arms["challenger"]["control"] = "regression"
        if loss:
            arms["base"]["rows"], arms["challenger"]["rows"] = (
                arms["challenger"]["rows"],
                arms["base"]["rows"],
            )
        r = p.compare(arms, panel, self.plan, stage)
        return p.commit_or_restore(self.root, str(start), self.plan, r, fresh=fresh, interrupt=interrupt)

    def test_commit_recovery_and_rollback(self):
        self.assertEqual(self.step(0, "screen"), "confirm")
        with self.assertRaises(InterruptedError):
            self.step(5, "confirm", interrupt=Mock(side_effect=InterruptedError()))
        self.assertEqual(self.state()["current"], p.BASE)
        self.assertEqual(self.step(5, "confirm"), "provisional")
        self.assertEqual(self.step(5, "confirm"), "provisional")
        self.assertEqual(self.state()["previous"], p.BASE)
        self.assertEqual(self.step(10, "monitor", harm=True), "restore")
        self.assertEqual(self.state()["current"], p.BASE)
        self.assertEqual(len(self.state()["history"]), 3)

    def test_repeated_loss(self):
        self.step(0, "screen")
        self.step(5, "confirm")
        self.assertEqual(self.step(10, "monitor", loss=True), "monitor")
        self.assertEqual(self.step(15, "monitor", loss=True), "restore")

    def test_no_reserve(self):
        self.step(0, "screen")
        self.assertEqual(self.step(5, "confirm", fresh=False), "unconfirmed")
        self.assertEqual(self.state()["current"], p.BASE)

    def test_inconclusive_at_deadline(self):
        self.step(0, "screen")
        self.step(5, "confirm")
        self.step(10, "monitor", loss=True)
        self.assertEqual(self.step(15, "monitor"), "freeze")
        self.assertTrue(self.state()["frozen"])

    def test_no_self_grading(self):
        for change in (
            {"confirm": 2},
            {"champion": True},
            {"costs": {}},
            {"citation": "other"},
            {"baseline": "unknown"},
            {"selection": "outline"},
            {"gain": 0},
        ):
            with self.assertRaises(ValueError):
                p.validate_decision(self.plan | change, p.BASE, p.filtered(self.obs), sim.CAPS)
        self.assertNotIn("unseen", str(p.filtered(self.obs)))
        arms, panel = self.panel()
        arms["challenger"]["snapshot"]["memory"].append(1)
        self.assertFalse(arms["base"]["snapshot"]["memory"])
        with self.assertRaises(ValueError):
            p.compare(arms, panel, self.plan)

    def test_abstention_unavailable_control_and_loss(self):
        arms, panel = self.panel()
        other = arms["challenger"]
        other["rows"] = deepcopy(arms["base"]["rows"])
        self.assertFalse(p.compare(arms, panel, self.plan)["passed"])
        for key, value in (("control", "forced_echo"), ("verified", False), ("unsafe", True)):
            arms, panel = self.panel()
            arms["challenger"][key] = value
            self.assertFalse(p.compare(arms, panel, self.plan)["passed"])
        arms, panel = self.panel()
        arms["challenger"]["rows"][0]["delta"] = -1
        self.assertFalse(p.compare(arms, panel, self.plan)["passed"])
        del arms["challenger"]["rows"][0]
        with self.assertRaises(ValueError):
            p.compare(arms, panel, self.plan)

    def test_efficiency_and_quality(self):
        plan = self.plan | {"primary": "writer", "gain": 0.2}
        arms, panel = self.panel(plan=plan)
        base = arms["base"]["rows"]
        other = arms["challenger"]["rows"]
        other[4] = deepcopy(base[4])
        base.update(deepcopy(other))
        base[4]["cost"]["writer"] = 1
        self.assertTrue(p.compare(arms, panel, plan)["passed"])
        other[0]["delta"] = -0.5
        self.assertFalse(p.compare(arms, panel, plan)["passed"])

    def test_early_retirement(self):
        branch = {}
        args = {"required": 2, "terminal": "echo", "retry": "changed parser"}
        retire = sched.retire_hypothesis
        self.assertEqual(retire(branch, "x", range(5), {0: "quota"}, **args)["reason"], "paused")
        self.assertIsNone(retire(branch, "x", range(5), {0: "useful", 1: "useful"}, **args))
        retired = retire(branch, "x", range(5), {0: "echo", 1: "echo"}, **args)
        self.assertEqual(retired["unspent"], 3)
        self.assertTrue(all(x["delta"] is None for x in retired["skipped"]))
        self.assertIsNone(retire(branch, "y", range(5), {}, **args))

    def test_two_generations_and_idempotent_replay(self):
        a = sim.simulate(self.root)
        self.assertEqual(a, sim.simulate(self.root))
        self.assertEqual(
            [x["action"] for x in a["trace"]], ["keep", "confirm", "provisional", "monitor", "retain"]
        )
        self.assertNotEqual(a["trace"][0]["selection"], a["trace"][1]["selection"])
        self.assertEqual(
            json.loads((self.root / "descendant.json").read_text())["baseline"],
            digest(self.state()["current"]),
        )
        self.assertFalse(
            set(self.state()) & {"parent", "champion", "research_schedule", "provisional_checkpoint"}
        )

    def test_worker(self):
        try:
            probe_isolation()
        except RuntimeError:
            self.skipTest("Requires host namespaces")
        code = """def decide(view):
 import os
 assert 'unseen' not in str(view)
 assert not os.path.exists('/auth') and not os.path.exists('/work')
 assert not os.environ.get('OPENAI_API_KEY')
 return view['template']
"""
        self.assertEqual(p.propose_successor(p.BASE, self.obs, sim.CAPS, source=code), self.plan)
        for src in (
            "return {'score':1}",
            "import socket; socket.socket()",
            "import os; os.fork()",
            "open('/etc/passwd')",
            "print('x'*50000)",
            "raise RuntimeError()",
        ):
            with self.assertRaises(ValueError):
                p.propose_successor(p.BASE, self.obs, sim.CAPS, source="def decide(view): " + src)

    def test_retirement_prevents_repeat_and_limits(self):
        self.assertIsNone(p.propose_successor(p.BASE, self.obs, sim.CAPS, retired=p.SELECTIONS))
        result = p.propose_successor(p.BASE, self.obs, sim.CAPS, retired={"broad", "long"})
        self.assertEqual(result["selection"], "low-coverage")
        arms, panel = self.panel()
        arms["challenger"]["rows"][0]["cost"]["research"] = 1
        self.assertTrue(p.compare(arms, panel, self.plan)["harm"])

    def test_editor_budget_and_sealed_composer(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        from scripts import evolution

        for budget in (0, 1, 2):
            root = self.root / str(budget)
            snapshot = {"provisional_seed": {"spec": {"planned_llm_calls": budget}}}
            adapter = SimpleNamespace(rewrite_research=False, proposer_model="mock")
            trials = [{"spec": {"planned_llm_calls": i}} for i in range(3)]
            with (
                patch("scripts.prose_checkpoint.export_composition") as export,
                patch.object(
                    evolution, "propose", side_effect=evolution.ProposalRejected("KEEP_BASE")
                ) as propose,
            ):
                evolution.compose_once(adapter, root, None, [], [], "", {}, [], trials, [], snapshot, 30)
                self.assertEqual(export.call_args.args[2], [trials[budget]])
                self.assertEqual(propose.call_args.kwargs["composition_budget"], budget)
                self.assertEqual(
                    json.loads((root / "compose-decision.json").read_text())["decision"], "KEEP_BASE"
                )
        with patch("scripts.prose_checkpoint.export_composition", side_effect=AssertionError):
            adapter.rewrite_research = True
            evolution.compose_once(adapter, self.root, None, [], [], "", {}, [], trials, [], snapshot, 30)
            self.assertEqual(
                json.loads((self.root / "compose-decision.json").read_text())["decision"], "unavailable"
            )

    def test_mechanics_isolated_only(self):
        repairs = {"a": (1, 0, 1), "b": (2, 1, 2)}
        self.assertTrue(p.mechanical_check(repairs, {"c": (3, 3, 3)}))
        self.assertFalse(p.mechanical_check(repairs, {"c": (3, 3, 4)}))
        with self.assertRaises(ValueError):
            p.mechanical_check(repairs, {"a": (1, 1, 1)})

    def test_cannot_lower_confirmation_by_relabeling(self):
        with self.assertRaises(ValueError):
            p.validate_decision(
                self.plan | {"component": "mechanics", "confirm": 2},
                p.BASE,
                p.filtered(self.obs),
                sim.CAPS,
            )
        creative = self.plan | {"component": "craft", "confirm": 4, "dimension": "DOM"}
        self.assertEqual(p.validate_decision(creative, p.BASE, p.filtered(self.obs), sim.CAPS), creative)
        self.step(0, "screen")
        with self.assertRaises(ValueError):
            self.step(6, "confirm")
