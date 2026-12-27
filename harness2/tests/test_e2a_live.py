"""Offline transport and ledger tests only. All test grants are in TemporaryDirectory."""

import json
import tempfile
from pathlib import Path
from unittest import TestCase, skipUnless
from unittest.mock import patch

from scripts.main4_e2a import book, measure, route, transport
from scripts.main4_e2a import common as c
from scripts.main4_redesign import judgment as j

AVAILABLE = (c.PREVIOUS / "grant/proposal-v2.json").is_file() and (
    c.HERE / "state/initial.sha256"
).is_file()


def simulated_thread():
    return dict(
        id="11111111-1234-4321-bcda-011101211111",
        model=route.MODEL,
        modelProvider="openai",
        reasoningEffort="medium",
        cliVersion=route.VERSION,
        ephemeral=True,
        path=None,
        cwd=route.CWD,
        environments=[],
        forkedFromId=None,
        parentThreadId=None,
        turns=[],
        preview="",
    )


def response():
    return dict(
        thread=simulated_thread(),
        model=route.MODEL,
        reasoningEffort="medium",
        modelProvider="openai",
        isolatedDynamicTools=True,
        instructionSources=[],
        activePermissionProfile={"id": "evolution"},
        approvalPolicy="never",
        cwd=route.CWD,
        multiAgentMode="explicitRequestOnly",
        sandbox={"type": "readOnly", "networkAccess": False},
    )


def fake_session(n):
    return {
        "effective": {
            "model": route.MODEL,
            "model_provider": "openai",
            "forced_login_method": "chatgpt",
            "model_reasoning_effort": "medium",
            "approval_policy": "never",
            "web_search": "disabled",
            "default_permissions": "evolution",
        },
        "model": route.MODEL,
        "effort": "medium",
        "thread_model": route.MODEL,
        "thread_effort": "medium",
        "version": route.VERSION,
        "thread_hash": c.sha("test" + str(n)),
        "isolated_dynamic_only": True,
        "ephemeral": True,
        "catalog_medium": True,
        "turns_before": 0,
        "environments": [],
        "dynamic_tools": [],
        "instruction_sources": [],
        "network_for_tools": False,
        "provider_fallback": False,
        "sandbox": response()["sandbox"],
        "disabled": list(route.DISABLE),
        "quota_available": {"primary": True},
    }


def pretend(packet, answer, n):
    now = c.stamp()
    trace = transport.Trace("thread", packet)
    header = {"threadId": "thread", "turnId": str(n)}
    start = {"threadId": "thread", "turn": {"id": str(n), "items": []}}
    trace.update("turn/started", start)
    for item in (
        {
            "type": "userMessage",
            "id": "1",
            "content": transport.user_turn("thread", packet)["input"],
        },
        {"type": "reasoning", "id": "2", "content": ["sensitive test marker"]},
        {"type": "agentMessage", "id": "3", "text": answer},
    ):
        trace.update("item/completed", header | {"item": item})
    trace.update(
        "turn/completed",
        {"threadId": "thread", "turn": {"id": str(n), "status": "completed", "items": []}},
    )
    return {
        "session": fake_session(n),
        "time": now,
        "wall": 0.2,
        "end": c.stamp(),
        "rpc_submissions": 1,
        "submitted_at": now,
        "status": "received",
        "input_echo_expected": c.sha(packet["prompt"]),
        "delivery": trace.result(),
    }


class Route(TestCase):
    def test_no_inherited_tools(self):
        request = route.start_options()
        self.assertTrue(request["isolatedDynamicTools"] and request["ephemeral"])
        self.assertFalse(request["allowProviderModelFallback"])
        self.assertEqual(request["dynamicTools"], [])
        self.assertEqual(request["environments"], [])
        self.assertEqual(request["baseInstructions"] + request["developerInstructions"], "")
        self.assertIn("memories", route.DISABLE)
        self.assertIn("multi_agent_v2", route.DISABLE)
        self.assertIn("permissions.evolution.network.enabled=false", route.settings())
        for key, value in (
            ("reasoningEffort", "high"),
            ("model", "other"),
            ("modelProvider", "other"),
            ("isolatedDynamicTools", False),
            ("instructionSources", ["source"]),
            ("sandbox", {"type": "readOnly", "networkAccess": True}),
            ("approvalPolicy", "on-request"),
        ):
            with self.assertRaises(ValueError):
                route.validate_start(response() | {key: value})
        for key, value in (
            ("model", "other"),
            ("environments", ["source"]),
            ("turns", ["previous"]),
            ("ephemeral", False),
        ):
            with self.assertRaises(ValueError):
                route.validate_start(response() | {"thread": simulated_thread() | {key: value}})
        self.assertEqual(route.validate_start(response()), simulated_thread()["id"])

    def test_single_item_trace(self):
        packet = {"prompt": "Public practice passage", "schema": {}}
        r = pretend(packet, "example", 1)
        self.assertNotIn("sensitive test marker", c.encode(r))
        self.assertEqual(r["delivery"]["raw"], "example")
        t = transport.Trace("a", packet)
        for event in (
            "model/rerouted",
            "error",
            "item/commandExecution/outputDelta",
            "thread/compacted",
        ):
            with self.assertRaises(ValueError):
                t.update(event, {"threadId": "a", "willRetry": True})
        with self.assertRaises(ValueError):
            t.item({"id": "1", "type": "webSearch"}, True)
        with self.assertRaises(ValueError):
            t.item(
                {"id": "2", "type": "userMessage", "content": [{"type": "text", "text": "other"}]},
                True,
            )
        with self.assertRaises(ValueError):
            t.update("item/started", {"threadId": "b"})
        with self.assertRaises(ValueError):
            t.update(
                "thread/settings/updated", {"threadId": "a", "threadSettings": {"model": "other"}}
            )
        t.restrict_id("z")
        with self.assertRaises(ValueError):
            t.restrict_id("x")

    def test_no_duplicate_json_fields(self):
        with self.assertRaises(ValueError):
            c.strict('{"one":1,"one":2}')
        with self.assertRaises(ValueError):
            c.strict('{"one":NaN}')


@skipUnless(AVAILABLE, "The registered research material is required")
class Ledger(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reg = c.Registry()
        cls.policy = {"requests": [cls.reg.request(i) for i in range(1, 25)], "artificial": True}
        cls.fixture = {
            x["file"]: x["response"]
            for x in c.strict(c.prior("checks/synthetic-forms-v2.json"))["bindings"]
        }

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "study"
        self.root.mkdir()
        self.log = self.fresh()

    def fresh(self):
        return book.Journal(self.root, self.reg, self.policy).load()

    def queue(self, answer=None):
        identifier = self.log.reserve()
        self.log.launch(identifier)
        n = self.log.n
        if answer is None:
            answer = c.encode(self.fixture[self.reg.ordered[n - 1]["file"]])
        self.log.receipt(pretend(self.reg.fetch(n), answer, n))

    def example(self):
        n = self.log.n
        raw = self.log.receipts[n]["payload"]["proof"]["delivery"]["raw"]
        answer = c.strict(raw)
        is_review = "observations" in answer
        sid = self.reg.ordered[n - 1]["source"]
        return {
            "position": n,
            "binding": j.token(self.reg.fetch(n), raw),
            "verdict": "support",
            "facts": {r["item"]: r["state"] for r in answer.get("observations", [])},
            "sites": [] if is_review else list(self.reg.cases[sid][1].targets),
            "reasons": ["source"] if is_review else ["cadence"],
            "explanation": "Artificial software test only. Never a real assessment.",
        }

    def test_registry_and_packet_isolation(self):
        self.assertEqual(len(self.reg.ordered), 24)
        for i in range(1, 25):
            p = self.reg.fetch(i)
            out = transport.user_turn("opaque", p)
            self.assertEqual(
                out["input"], [{"type": "text", "text": p["prompt"], "text_elements": []}]
            )
            self.assertEqual(out["outputSchema"], p["schema"])
            self.assertNotIn("source", out)
        for i in (0, 25, True):
            with self.assertRaises(ValueError):
                self.reg.fetch(i)
        with self.assertRaises(ValueError):
            c.prior("reader/forbidden")
        with self.assertRaises(ValueError):
            c.prior("grant/../path")

    def test_denied_count_and_no_release(self):
        self.log.reserve()
        self.log.failed("denied_before_process")
        after = self.fresh()
        self.assertEqual((after.n, after.phase, len(after.receipts)), (1, "closed", 1))
        with self.assertRaises(ValueError):
            after.reserve()

    def test_interrupted_and_duplicate(self):
        key = self.log.reserve()
        other = self.fresh()
        with self.assertRaises(ValueError):
            other.reserve()
        other.launch(key)
        with self.assertRaises(ValueError):
            self.log.launch(key)
        next_ = self.fresh()
        with self.assertRaises(ValueError):
            next_.launch(key)
        with self.assertRaises(ValueError):
            next_.reserve()
        self.assertEqual(next_.n, 1)

    def test_corrupt_or_incomplete(self):
        self.queue()
        self.log.decide(self.example())
        target = self.root / "state/log/003.json"
        obj = json.loads(target.read_bytes())
        obj["payload"]["proof"]["delivery"]["raw"] = "changed"
        target.write_text(c.encode(obj))
        with self.assertRaises(ValueError):
            self.fresh()

    def test_invalid_no_second_role(self):
        self.queue("{")
        self.assertEqual(self.log.phase, "terminal")
        with self.assertRaises(ValueError):
            self.log.reserve()
        self.log.close()
        self.assertEqual(self.fresh().n, 1)

    def test_old_or_unchecked_assessment(self):
        self.queue()
        v = self.example()
        with self.assertRaises(ValueError):
            self.log.decide(v | {"binding": "0" * 64})
        with self.assertRaises(ValueError):
            self.log.decide(v | {"facts": {}})
        with self.assertRaises(ValueError):
            self.log.reserve()
        self.log.decide(v | {"verdict": "unsupported"})
        self.assertEqual(self.log.phase, "terminal")

    def test_replay_full_closed_schedule(self):
        with patch.object(route, "startup", side_effect=AssertionError("Provider contacted")):
            for n in range(1, 25):
                self.queue()
                self.log.decide(self.example())
                if n == 4:
                    self.log = self.fresh()
            self.assertEqual(self.log.termination, "complete")
            self.log.close()
            self.assertEqual(self.fresh().head, self.log.head)
            self.assertEqual(len(self.log.reviews), 24)
            result = measure.evaluate(self.reg, self.log.inbox)
            self.assertEqual(result["bounds"]["B"], [6, 6])
            with self.assertRaises(ValueError):
                self.log.reserve()

    def test_futility_after_three_ties(self):
        for n in range(1, 13):
            fixture = self.fixture[self.reg.ordered[n - 1]["file"]]
            tie = "choice" in fixture
            if tie:
                fixture = fixture | {"choice": "equal", "evidence": []}
            self.queue(c.encode(fixture))
            v = self.example()
            if tie:
                v.update(verdict="neutral", reasons=["neutral"], sites=[])
            self.log.decide(v)
        self.assertEqual(self.log.termination, "futility")
        self.assertEqual(measure.evaluate(self.reg, self.log.inbox)["bounds"]["C"], [-3, 3])
        with self.assertRaises(ValueError):
            self.log.reserve()

    def test_invalid_paired_support(self):
        raw = self.fixture[self.reg.ordered[2]["file"]]
        for obj in (
            raw | {"ticket": "bad"},
            raw | {"evidence": []},
            raw | {"evidence": [{"a": "absent", "b": "absent", "effect": "short"}]},
        ):
            self.assertFalse(measure.structural(self.reg, 3, c.encode(obj))["ok"])

    def test_real_stop_external_and_lock(self):
        (self.root / "STOP").write_text("operator")
        with self.assertRaises(ValueError):
            self.log.reserve()
        (self.root / "state").mkdir()
        with c.exclusive(self.root):
            with self.assertRaises(BlockingIOError):
                with c.exclusive(self.root):
                    pass
