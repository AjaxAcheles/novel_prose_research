"""No model, credential, network, device or process. All grants use temporary fixtures."""

import copy
import io
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import patch

from scripts.main4_e2a import writing
from scripts.main4_e2a.common import stamp
from scripts.main4_w1 import journal, scope, wire
from scripts.main4_w1 import registry as g

AVAILABLE = (g.RUN / "state/design.sha256").is_file() and (
    g.old.HERE / "writing/manifest.json"
).is_file()


def pending():
    t = wire.Timeline()
    t.verified = True
    t.phase = "acknowledged"
    t.tid = "fixture"
    t.thread_started = 1
    t.filters = 2
    t.trace = wire.Trace(t.tid, {"prompt": "dummy", "schema": {}})
    return t


class Stream(TestCase):
    def test_disabled_helper_is_narrow(self):
        t = pending()
        good = {"message": wire.NOTICE, "threadId": t.tid}
        t.on_event("warning", good)
        self.assertEqual(t.notices[0]["decision"], "expected_disabled_helper")
        with self.assertRaises(ValueError):
            t.on_event("warning", good)
        for m, x in [
            ("guardianWarning", good),
            ("configWarning", good),
            ("warning", good | {"threadId": "other"}),
            ("warning", good | {"message": wire.NOTICE + " Fallback"}),
            ("warning", good | {"extra": "bad"}),
        ]:
            o = pending()
            with self.assertRaises(ValueError):
                o.on_event(m, x)
            self.assertEqual(o.notices[0]["decision"], "stop")
        for state in ("opening", "barrier", "ready", "completed", "closing"):
            o = pending()
            o.phase = state
            with self.assertRaises(ValueError):
                o.on_event("warning", good)

    def test_no_raw_warning_leak(self):
        o = pending()
        with self.assertRaises(ValueError):
            o.on_event("warning", {"message": "Unexpected account change private-canary 123ABC"})
        self.assertNotIn("private-canary", str(o.state()))
        self.assertIn("account", o.notices[0]["hints"])

    def test_hazards(self):
        for name, params in (
            ("error", {"willRetry": True}),
            ("model/rerouted", {}),
            ("thread/compacted", {}),
            ("thread/environment/connected", {}),
            ("thread/started", {"thread": {}}),
            ("modelProvider/authRecoveryStarted", {}),
            ("account/rateLimits/updated", {"rateLimits": {"primary": {"usedPercent": 100}}}),
            ("item/commandExecution/outputDelta", {}),
            ("unrecognized/tool", {}),
            ("thread/settings/updated", {"threadSettings": {"model": "other"}}),
        ):
            with self.assertRaises((ValueError, KeyError)):
                pending().on_event(name, params)

    def test_no_turn_before_barrier_or_from_preflight(self):
        t = pending()
        s = wire.BoundRPC(
            SimpleNamespace(stdin=io.BytesIO()), time.monotonic() + 3, t, lambda: False
        )
        with self.assertRaises(ValueError):
            s.send({"method": "turn/start", "params": wire.user_turn(t.tid, t.trace.packet)})
        self.assertEqual(s.turn_requests, 0)
        t.verified = False
        u = wire.RPC(SimpleNamespace(stdin=io.BytesIO()), time.monotonic() + 3, t, lambda: False)
        with self.assertRaises(ValueError):
            u.send({"method": "turn/start", "params": wire.user_turn(t.tid, t.trace.packet)})
        with self.assertRaises(ValueError):
            u.send({"method": "unknown"})

    def test_one_turn(self):
        t = pending()
        proc = SimpleNamespace(stdin=io.BytesIO())
        u = wire.RPC(proc, time.monotonic() + 3, t, lambda: False)
        z = {"method": "turn/start", "params": wire.user_turn(t.tid, t.trace.packet)}
        u.send(z)
        self.assertEqual(g.strict(proc.stdin.getvalue()), z)
        with self.assertRaises(ValueError):
            u.send(z)
        with self.assertRaises(ValueError):
            u.send(z | {"params": {}})
        self.assertEqual(u.turn_requests, 1)

    def test_input_and_tool(self):
        for item in (
            {"id": "1", "type": "commandExecution"},
            {"id": "1", "type": "agentMessage", "text": "x", "memoryCitation": "history"},
            {"id": "1", "type": "userMessage", "content": [{"text": "wrong", "type": "text"}]},
            {"id": "1", "type": "dynamicToolCall"},
        ):
            with self.assertRaises(ValueError):
                pending().on_event(
                    "item/completed", {"threadId": "fixture", "turnId": "1", "item": item}
                )

    def test_unexpected_early_turn(self):
        t = wire.Timeline()
        with self.assertRaises(ValueError):
            t.on_event("turn/started", {})
        self.assertFalse(t.verified)
        t.phase = "barrier"
        with self.assertRaises(ValueError):
            t.on_event("warning", {"message": "Queued warning"})
        self.assertEqual(t.notices[0]["phase"], "barrier")


def fixture_delivery(reg, n, raw):
    at = stamp()
    t = pending()
    t.ack = True
    p = reg.fetch(n)
    t.trace = wire.Trace(t.tid, p)
    td = str(n)
    t.on_event("warning", {"message": wire.NOTICE, "threadId": t.tid})
    t.on_event("turn/started", {"threadId": t.tid, "turn": {"id": td, "items": []}})
    for q in (
        {"id": "q", "type": "userMessage", "content": wire.user_turn(t.tid, p)["input"]},
        {"id": "a", "type": "agentMessage", "text": raw},
    ):
        t.on_event("item/completed", {"threadId": t.tid, "turnId": td, "item": q})
    t.on_event(
        "turn/completed",
        {"threadId": t.tid, "turn": {"id": td, "status": "completed", "items": []}},
    )
    t.phase = "closing"
    x = {
        "thread_hash": g.sha("fixture:" + td),
        "effective": {
            "web_search": "disabled",
            "forced_login_method": "chatgpt",
            "model_provider": "openai",
        },
        "version": wire.r.VERSION,
        "ephemeral": True,
        "isolated_dynamic_only": True,
        "disabled": list(wire.r.DISABLE),
        "catalog_medium": True,
        "quota_available": {"primary": True},
        "thread_model": wire.r.MODEL,
        "model": wire.r.MODEL,
        "thread_effort": "medium",
        "effort": "medium",
        "turns_before": 0,
        "instruction_sources": [],
        "network_for_tools": False,
        "provider_fallback": False,
        "dynamic_tools": [],
        "environments": [],
    }
    return {
        "status": "received",
        "started": at,
        "finished": stamp(),
        "submitted": 1,
        "elapsed": 0.5,
        "submitted_at": at,
        "request_binding": g.digest(p),
        "session": x,
        "timeline": t.state(),
        "delivery": t.trace.result(),
    }


@skipUnless(AVAILABLE, "Needs the untracked registered W1.1 materials")
class Ledger(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reg = g.Registry()
        cls.policy = {"bindings": cls.reg.bindings, "test": True}

    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.folder = Path(t.name)
        (self.folder / "receipts").mkdir()
        self.log = self.fresh()

    def fresh(self):
        return journal.Journal(self.folder, self.reg, self.policy).reconstruct()

    def next(self, n):
        self.log.issue(self.log.reserve())
        name, arm = g.ORDER[n - 1]
        w = self.reg.works[name]
        raw = writing.rehearsal_wire(w, arm)
        self.log.settle(fixture_delivery(self.reg, n, raw))
        return {
            "position": n,
            "receipt": self.log.head,
            "evidence": g.read("review/references.json")[name],
        }

    def test_registration(self):
        self.assertEqual(len(set(r["packet"] for r in self.reg.bindings)), 8)
        for n in (0, True, 9):
            with self.assertRaises(ValueError):
                self.reg.fetch(n)
        cloned = copy.deepcopy(self.reg)
        cloned.tasks[0]["file"] = cloned.tasks[1]["file"]
        with self.assertRaises(ValueError):
            cloned.fetch(1)
        scope.reference(self.reg)
        for n in (1, 8):
            journal.check_test(self.reg, g.read(f"checks/isolated-fixture-{n}.json"), n)

    def test_valid_schedule(self):
        for n in range(1, 9):
            self.log.adjudicate(self.next(n))
            self.log = self.fresh()
            self.log.check_claims()
        self.assertEqual(self.log.reason, "complete")
        self.log.close()
        self.assertEqual(self.fresh().head, self.log.head)
        with self.assertRaises(ValueError):
            self.log.reserve()

    def test_no_retry_or_release_after_interrupt(self):
        key = self.log.reserve()
        with self.assertRaises(ValueError):
            self.fresh().reserve()
        self.log.issue(key)
        self.log = self.fresh()
        with self.assertRaises(ValueError):
            self.log.issue(key)
        self.log.abandon("submission_unknown")
        self.assertEqual(self.fresh().count, 1)
        self.assertEqual(self.fresh().phase, "closed")

    def test_outer_denial(self):
        self.log.reserve()
        self.log.abandon("outer_denial")
        self.assertEqual(self.fresh().count, 1)
        self.assertEqual(self.fresh().reason, "outer_denial")

    def test_invalid_response(self):
        self.log.issue(self.log.reserve())
        self.log.settle(fixture_delivery(self.reg, 1, '{"text":"KEEP"}'))
        self.assertEqual(self.log.phase, "terminal")
        with self.assertRaises(ValueError):
            self.log.reserve()

    def test_unsafe_or_stale_review(self):
        q = self.next(1)
        with self.assertRaises(ValueError):
            self.log.adjudicate(q | {"receipt": "stale"})
        self.assertEqual(self.log.phase, "review")
        with self.assertRaises(ValueError):
            self.log.reserve()
        q["evidence"]["claims"][0][0] = "contradiction"
        self.log.adjudicate(q)
        self.assertEqual(self.log.reason, "unsafe_or_unresolved_source")
        with self.assertRaises(ValueError):
            self.log.reserve()

    def test_drift_blocks_replay(self):
        self.next(1)
        x = self.folder / "receipts/003.json"
        z = g.strict(x.read_bytes())
        z["content"]["proof"]["session"]["effort"] = "high"
        x.write_text(g.encode(z))
        with self.assertRaises(ValueError):
            self.fresh()

    def test_duplicate_and_wrong_thread(self):
        w = self.reg.works["radio"]
        z = fixture_delivery(self.reg, 1, writing.rehearsal_wire(w, "C"))
        with self.assertRaises(ValueError):
            journal.validation(self.reg, 1, z, {z["session"]["thread_hash"]})
        z["timeline"]["notices"][0]["diagnostic"] = "unknown"
        with self.assertRaises(ValueError):
            journal.validation(self.reg, 1, z, set())

    def test_single_use_live_guard(self):
        t = pending()
        t.trace = wire.Trace(t.tid, self.reg.fetch(1))
        s = wire.BoundRPC(
            SimpleNamespace(stdin=io.BytesIO()), time.monotonic() + 1, t, lambda: False
        )
        s.grant = (1, "foreign")
        with patch("scripts.main4_w1.journal.load", return_value=self.log):
            with self.assertRaises(ValueError):
                s.send({"method": "turn/start", "params": wire.user_turn(t.tid, t.trace.packet)})
        self.assertEqual(s.turn_requests, 0)

    def test_only_one_approved_packet_reaches_pipe(self):
        t = pending()
        t.trace = wire.Trace(t.tid, self.reg.fetch(1))
        proc = SimpleNamespace(stdin=io.BytesIO())
        s = wire.BoundRPC(proc, time.monotonic() + 3, t, lambda: False)
        key = self.log.issue(self.log.reserve())
        s.grant = (1, key)
        g.store("state/use/01.json", {"issue": key}, self.folder)
        save, fetch = g.store, g.read
        with (
            patch.object(g, "Registry", return_value=self.reg),
            patch.object(journal, "load", return_value=self.log),
            patch.object(g, "store", side_effect=lambda k, v: save(k, v, self.folder)),
            patch.object(g, "read", side_effect=lambda k: fetch(k, self.folder)),
        ):
            body = {"method": "turn/start", "params": wire.user_turn(t.tid, t.trace.packet)}
            with self.assertRaises(ValueError):
                s.send(body | {"params": wire.user_turn(t.tid, self.reg.fetch(2))})
            self.assertFalse(proc.stdin.getvalue())
            s.send(body)
            self.assertEqual(g.strict(proc.stdin.getvalue()), body)
            with self.assertRaises(ValueError):
                s.send(body)
            self.assertEqual(s.turn_requests, 1)
        self.assertEqual(g.read("state/send/01.json", self.folder)["issue"], key)
