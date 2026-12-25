"""No live dispatch. Contract, switchboard and write-ahead proof tests."""

import json
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import TestCase
from unittest.mock import MagicMock, patch

from scripts.prose_common import read_json, write_json
from scripts.research_ledger import Pending
from scripts.research_transport import Pause
from scripts.story_contract import JUDGE

from scripts import research_editor as editor
from scripts import research_ollama as ollama
from scripts import research_roles as roles
from scripts import research_watch as runner
from scripts import research_watch_review as review
from scripts import research_watch_transport as route
from scripts import writer_providers as api


def fake_offer(model):
    now = datetime.now(timezone.utc)
    prefix, model_id = model.split("/", 1)
    server = api.CLINE_ROOT if prefix == "cline" else "https://integrate.api.nvidia.com/v1"
    return dict(
        model_id=model_id,
        upstream=prefix,
        zero_cost=True,
        pricing_page_sha256="123",
        endpoint=server + "/chat/completions",
        revision="x",
        offer_digest="y",
        purposes=["research-prose"],
        verified_at=(now - timedelta(seconds=1)).isoformat(),
        expires_at=(now + timedelta(minutes=4)).isoformat(),
    )


class Switchboard(TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.now = datetime(2026, 12, 26, tzinfo=timezone.utc)
        self.p = patch.object(route, "old_usage", return_value=0)
        self.p.start()
        self.addCleanup(self.p.stop)

    def test_before_and_after_midnight(self):
        offer = MagicMock(side_effect=fake_offer)
        with patch.object(route, "credential_present", return_value=True):
            for n in range(4):
                model, _ = route.select(self.folder, self.now - timedelta(seconds=1), n, {}, offer)
                self.assertEqual(model, route.LOCAL[n])
            offer.assert_not_called()
            self.assertEqual(route.select(self.folder, self.now, 0, {}, offer)[0], api.LIGHTNING)

    def test_refusal_and_cooldown(self):
        def blocked(model):
            if model == api.LIGHTNING:
                raise api.RouteBlocked("no offer")
            return fake_offer(model)

        cooldown = {}
        with patch.object(route, "credential_present", return_value=True):
            self.assertEqual(
                route.select(self.folder, self.now, 0, cooldown, blocked)[0], api.CLINE_FREE[0]
            )
            self.assertEqual(
                route.select(self.folder, self.now + timedelta(minutes=12), 0, cooldown, fake_offer)[0],
                api.CLINE_FREE[0],
            )
            self.assertEqual(
                route.select(self.folder, self.now + timedelta(minutes=46), 0, cooldown, fake_offer)[0],
                api.LIGHTNING,
            )
        with patch.object(route, "credential_present", return_value=False):
            self.assertEqual(route.select(self.folder, self.now, 1, {}, fake_offer)[0], route.LOCAL[1])

    def test_no_unknown_prices_or_held_writers(self):
        for key, value in [
            ("zero_cost", False),
            ("offer_digest", None),
            ("purposes", ["research"]),
            ("model_id", "other"),
        ]:
            with self.assertRaises(api.RouteBlocked):
                route.verify_offer(fake_offer(api.LIGHTNING) | {key: value}, api.LIGHTNING)
        for name in api.RESEARCH_WRITERS[1:]:
            with self.assertRaises(api.RouteBlocked):
                route.verify_offer(fake_offer(name), name)
        self.assertNotIn("ollama/gemma4:26b-a4b-it-qat", route.LOCAL)
        with self.assertRaises(api.ChargeReported):
            api.check_cost({"data": {"cost": None}})
        with self.assertRaises(api.ChargeReported):
            api.check_cost({"usage": {"nested": [{"price": "0.001"}]}})
        self.assertFalse(route.confirmed({"cost_status": "unknown"}, api.LIGHTNING, {}, "a", "b"))

    def test_cline_positive_two_catalogs_and_negative_price(self):
        model = api.CLINE_FREE[0]
        entry = dict(id=model.split("/", 1)[1], created=123, owned_by="z-ai")

        def catalog(pricing):
            responses = []
            for data in (entry, entry | dict(pricing=pricing)):
                out = MagicMock()
                out.__enter__.return_value.read.return_value = json.dumps(dict(data=[data])).encode()
                responses.append(out)
            return responses

        with patch.object(api, "build_opener") as op:
            for bad in (
                {},
                {"prompt": "0"},
                {"prompt": False, "completion": 0},
                {"prompt": "0", "completion": 0, "extra": 0.1},
                {"prompt": 1, "completion": 0},
            ):
                op.return_value.open.side_effect = catalog(bad)
                with self.assertRaises(api.RouteBlocked):
                    api.cline_offer(model)
            op.return_value.open.side_effect = catalog({"prompt": "0", "completion": 0})
            route.verify_offer(api.cline_offer(model), model)
            for bad in ("cline/z-ai/glm-5.3", "cline/arbitrary:free", "cline/~latest:free"):
                with self.assertRaises(api.RouteBlocked):
                    api.cline_offer(bad)

    def test_dedicated_and_corrupted_ledgers(self):
        folder, day = route.reserve(self.folder, "local", "slot", {"campaign": "n"})
        self.assertEqual(folder.name, "_daily_local")
        self.assertFalse((self.folder / "_daily").exists())
        self.assertEqual(route.journal(self.folder)["slot"]["status"], "pending")
        with self.assertRaises(Pending):
            route.reserve(self.folder, "local", "slot", {})
        route.settle((folder, day), "slot", "verified", {})
        path = folder / (day + ".json")
        r = read_json(path)
        r["content"]["slot"]["status"] = "refused"
        write_json(path, r)
        with self.assertRaisesRegex(Pause, "integrity"):
            route.journal(self.folder)

    def test_external_cap_respects_existing_day(self):
        with (
            patch.object(route, "today", return_value="2026-12-26"),
            patch.object(route, "old_usage", return_value=9),
        ):
            route.reserve(self.folder, "nvidia", "first", {})
            with self.assertRaisesRegex(Pause, "daily"):
                route.reserve(self.folder, "nvidia", "next", {})
        with patch.object(route, "today", return_value="2026-12-25"):
            with self.assertRaises(Pause):
                route.reserve(self.folder, "nvidia", "never", {})


class RoleChecks(TestCase):
    def test_role_table_and_invocations(self):
        for stage in ("propose", "propose-repair", "reflect", "reflect-repair", "compose"):
            model, effort = roles.spec("research", stage)
            args = roles.options(stage)
            self.assertEqual(model, roles.ASTRA if stage != "compose" else JUDGE)
            self.assertEqual(effort, "medium" if stage.startswith("reflect") else "high")
            self.assertIn(model.split("/", 1)[1], args)
            self.assertIn(f'model_reasoning_effort="{effort}"', args)
            with self.assertRaises(ValueError):
                roles.validate_args("research", stage, args + ["--model", "other"])
        for stage in ("rating-", "fidelity-"):
            self.assertEqual(roles.spec("judge", stage + "a" * 64), ("codex_cli/gpt-6.2-sol", "medium"))
        with self.assertRaises(ValueError):
            roles.spec("judge", "propose")
        with self.assertRaises(ValueError):
            roles.spec("research", "edit")
        self.assertEqual(
            roles.iso._codex_options("gpt-6.2-sol", edit=False).count('model_reasoning_effort="medium"'),
            1,
        )

    def test_runtime_calls_and_replay(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(route, "headroom", return_value=12):
            base = Path(temp)
            cfg = dict(
                watch={"tasks": []},
                writers=[route.LOCAL[0]],
                ollama=ollama.contract(route.LOCAL[0][7:]),
                campaign="mock",
                offline=False,
                caps=dict(writer=10, judge=60, research=10),
            )
            folder = base / "campaigns/mock"
            bus = route.WatchTransport(folder, cfg, time.time() + 60)
            bus.round = 1

            def save(model, audit, effort):
                write_json(
                    audit,
                    dict(
                        returncode=0,
                        answer="okay",
                        model=model.split("/", 1)[1],
                        channel="codex_cli",
                        reasoning_effort=effort,
                    ),
                )
                return "okay"

            def research(stage, prompt, audit, timeout):
                model, effort = roles.RESEARCH[stage]
                return save(model, audit, effort)

            def judge(model, prompt, **kw):
                self.assertEqual(model, JUDGE)
                self.assertFalse(kw["edit"] or kw["retry_quota"])
                return save(model, kw["audit"], "medium")

            with (
                patch.object(roles, "research", side_effect=research) as cli,
                patch.object(roles.iso, "codex_isolated", side_effect=judge) as judge_call,
            ):
                for stage in roles.RESEARCH:
                    for _ in range(2):
                        self.assertEqual(bus.research(stage, "fixture"), "okay")
                self.assertEqual(cli.call_count, 5)
                for label in ("independent-a-json-1", "x-story-json-1"):
                    self.assertEqual(bus.call("vote", None, label).text, "okay")
                self.assertEqual(judge_call.call_count, 2)
            journal = route.journal(base)
            self.assertEqual(review.reconcile(folder, cfg, journal), {"research": 5, "judge": 2})
            key = next(iter(journal))
            proof = read_json(folder / f"audit/{key}.json")
            self.assertFalse(
                roles.valid(
                    proof | {"reasoning_effort": "low"},
                    journal[key]["resource"],
                    journal[key]["role"],
                    "fixture",
                    "okay",
                )
            )
            write_json(folder / f"audit/{key}.json", proof | {"model": "other"})
            with self.assertRaisesRegex(Pause, "integrity"):
                review.reconcile(folder, cfg, journal)

    def test_echo_not_veto_and_comparator_not_a_rescue(self):
        row = dict(
            result=dict(
                outcome="veto", selected=2, llm_calls=1, accepted=0, diagnostics=dict(echo_targets=2)
            )
        )
        summary = {}
        runner.diagnostics(summary, {"a": row})
        self.assertEqual(summary["veto"], 0)
        self.assertEqual(summary["echo_only_inputs"], 1)
        h = dict(
            arm="challenger",
            literary=0,
            degeneration=0,
            echo_only_inputs=0,
            assigned=2,
            malformed_or_truncated_replies=0,
            qualified=0,
        )
        self.assertEqual(
            runner.evaluate_stop([h, h | {"arm": "base", "literary": 2}]), "no_challenger_review"
        )
        self.assertEqual(runner.evaluate_stop([h | {"echo_only_inputs": 2}]), "echo_only")

    def test_guard_does_not_mutate_scoring(self):
        row = dict(
            quality=dict(eligible=True, win=True),
            markers={"veto": ["marker_count"]},
            judge=dict(gate="passed", comparisons={}),
            edit_ratio=0.5,
        )
        q = runner.selection({"base": {"a": row}})["base"]["a"]
        self.assertFalse(q["quality"]["win"])
        self.assertTrue(row["quality"]["win"])

    def test_actual_six_arms_and_high_panel(self):
        state = dict(sequence=0, models={}, no_yield=0, high=0)
        for model in (route.LOCAL[0], api.LIGHTNING, api.CLINE_FREE[0]):
            cfg = runner.contract(state, model, "comparison", "pin")
            self.assertEqual([t[9:15] for t in cfg["watch"]["tasks"]], ["50216b", "14716a"])
            self.assertEqual(cfg["caps"], dict(writer=10, judge=60, research=2))
            self.assertEqual(cfg["judge"], JUDGE)
            self.assertEqual(cfg["quality"], "rd-quality-1")
            self.assertFalse(cfg["promotion"])
            self.assertEqual(len(runner.v3.portfolio(cfg)), 6)
            self.assertEqual(cfg, json.loads(json.dumps(cfg)))
        scenes, tasks = runner.inputs(state, "adaptive")
        self.assertTrue(all(runner.quality.features(scenes[t]["ai_draft"])["slop"] >= 20 for t in tasks))


class FakeRounds(TestCase):
    def test_memory_and_checkpoint_survive_rotation(self):
        from scripts import research_policy, wqrm_shadow

        def fake_research(stage, prompt, audit, timeout):
            if stage.startswith("reflect"):
                answer = "[]"
            elif stage == "compose":
                answer = '{"merge":[]}'
            else:
                answer = json.dumps(
                    dict(
                        hypothesis="Probe retention after prior echoes.",
                        proposals={"temperature": 0.6, "selection": "broad"},
                        decision="def decide(view): return 'coverage'",
                        policy="def decide(view): return min(view['choices'])",
                    )
                )
            model, effort = roles.RESEARCH[stage]
            write_json(
                audit,
                dict(
                    returncode=0,
                    answer=answer,
                    model=model.split("/", 1)[1],
                    channel="codex_cli",
                    reasoning_effort=effort,
                ),
            )
            return answer

        def abstain(bus, task, inp, recipe):
            return dict(
                rewritten_text=inp["ai_draft"],
                llm_calls=0,
                attempts=[],
                selected=0,
                accepted=0,
                coverage=0,
                outcome="no_target",
                diagnostics={},
                raw_edit=0.0,
                retained_edit=0.0,
                local_cpu_seconds=0.0,
            )

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(runner, "ROOT", Path(tmp)),
            patch.object(review, "ROOT", Path(tmp)),
            patch.object(runner, "RUNS", Path(tmp) / "campaigns"),
            patch.object(runner.loop, "probe_isolation"),
            patch.object(ollama, "verify"),
            patch.object(route, "headroom", return_value=11),
            patch.object(route, "select", return_value=(route.LOCAL[0], {})),
            patch.object(roles, "research", side_effect=fake_research),
            patch.object(research_policy, "loop_select", return_value="selection"),
            patch.object(editor, "execute", side_effect=abstain),
            patch.object(wqrm_shadow, "observe", return_value=None),
            patch.object(runner.signal, "signal"),
        ):
            (Path(tmp) / "OBSERVED_ISSUES.md").touch()
            for n in (1, 2):
                p = runner.plan()
                self.assertEqual(p["config"]["watch"]["sequence"], n)
                self.assertEqual(runner.run(n), 0)
                obs = review.finalize(n, 0)
                self.assertGreaterEqual(len(obs["rows"]), 12)
                self.assertEqual(obs["nudge"], "no_challenger_review")
                self.assertFalse(obs["leads"])
            state = runner.load_state()
            self.assertEqual(state["completed"], 2)
            self.assertEqual(state["usage"]["research"], 4)
            self.assertEqual(state["no_yield"], 2)
            self.assertGreater(len(obs["retrieved"]), 0)


class StallRotation(TestCase):
    def test_consecutive_abstentions_reach_all_six_starting_methods(self):
        methods = {
            runner.strategy(dict(models={}, high=n, no_yield=n+4), route.LOCAL[0], "adaptive")
            ["active"]["editor"]["paradigm"]
            for n in range(8, 14)
        }
        self.assertEqual(methods, set(runner.systems.BUDGETS))
