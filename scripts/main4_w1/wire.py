"""Fresh W1.1 sessions. No writer is dispatched from preflight or through the fixture."""

import contextlib
import os
import re
import select
import signal
import subprocess
import time
from pathlib import Path

from scripts.main4_e2a import route as r
from scripts.main4_e2a.common import stamp
from scripts.main4_e2a.transport import Trace, user_turn
from scripts.main4_w1.registry import digest, require, sha, size, strict

EXTRA = ("--disable", "code_mode_host", "--disable", "shell_tool")
NOTICE = (
    "Code Mode is unavailable because code-mode host is disabled. Code mode will fail closed; "
    "enable `features.code_mode_host` and install `codex-code-mode-host`."
)
LIMIT = 240
WINDOW = 475000
OVERHEAD = 65536
PHASES = (
    "client",
    "opening",
    "barrier",
    "ready",
    "submitting",
    "acknowledged",
    "started",
    "answer",
    "completed",
    "closing",
)
TERMS = (
    "retry",
    "reconnect",
    "no longer",
    "model",
    "effort",
    "quota",
    "account",
    "auth",
    "usage limit",
    "rate limit",
    "429",
    "network",
    "connection",
    "time",
    "token",
    "window",
    "context",
    "truncat",
    "unavailable",
    "degraded",
    "code mode",
    "disabled",
    "mode host",
    "tool",
    "web",
    "shell",
    "mcp",
    "access",
    "permission",
    "credential",
    "denied",
    "isolation",
    "sandbox",
    "memory",
    "agent",
    "upgrade",
    "configuration",
    "feature",
    "fallback",
    "rerout",
    "limit",
    "exhausted",
    "API",
    "invalid",
    "missing",
    "interrupted",
    "unsupported",
    "not found",
    "format",
    "service",
)
STOP_METHODS = {
    "warning",
    "error",
    "guardianWarning",
    "configWarning",
    "modelProvider/authRecoveryStarted",
    "modelProvider/authRecoveryCompleted",
    "model/rerouted",
    "thread/compacted",
    "thread/environment/connected",
}
INERT = {
    "remoteControl/status/changed",
    "account/updated",
    "account/rateLimits/updated",
    "thread/status/changed",
    "thread/readState/changed",
    "thread/started",
    "thread/settings/updated",
    "model/verification",
    "model/safetyBuffering/updated",
    "turn/moderationMetadata",
    "turn/started",
    "turn/completed",
    "item/started",
    "item/completed",
    "thread/tokenUsage/updated",
    "item/agentMessage/delta",
    "item/reasoning/summaryTextDelta",
    "item/reasoning/summaryPartAdded",
    "item/reasoning/textDelta",
}


def launch_args():
    cmd = r.command(connected=True) + list(EXTRA)
    require(
        cmd.count("--share-net") == 1
        and "--unshare-all" in cmd
        and "--clearenv" in cmd
        and all(not a.startswith("/media/") for a in cmd)
        and "--bind" not in cmd,
        "Invalid client namespace",
    )
    return cmd


def signature():
    return r.route_signature() | {
        "command_digest": digest(launch_args()),
        "extra_flags": list(EXTRA),
        "notice_sha256": sha(NOTICE),
        "timeout": LIMIT,
        "model_turns_per_job": 1,
    }


def capacity(reg):
    meta = strict((Path.home() / ".codex" / "models_cache.json").read_bytes())
    match = [x for x in meta["models"] if x["slug"] == r.MODEL]
    require(
        meta["client_version"] == r.VERSION
        and len(match) == 1
        and any(s["effort"] == "medium" for s in match[0]["supported_reasoning_levels"]),
        "Missing Sol medium",
    )
    m = match[0]
    available = m["context_window"] * m["effective_context_window_percent"] // 100
    require(available >= WINDOW, "Different allowance")
    rows = []
    for n in range(1, 9):
        count = size(
            {"id": 16, "method": "turn/start", "params": user_turn("x" * 36, reg.fetch(n))}
        )
        need = count + 2048 + 2 * OVERHEAD
        require(need < available, "Insufficient headroom")
        rows.append({"position": n, "request_bytes": count, "reserve_including_full_wire": need})
    return {
        "context": m["context_window"],
        "usable": available,
        "max_wire_bytes": 2048,
        "reserve_each": OVERHEAD,
        "cases": rows,
        "exact_token_estimate": None,
        "hard_provider_output_cap": None,
    }


def details(body):
    if type(body) is not dict:
        return ""
    for k in ("message", "summary", "details"):
        if type(body.get(k)) is str:
            return body[k]
    if isinstance(body.get("error"), dict):
        return details(body["error"])
    return ""


def summarize(raw):
    # Keep a digest, an exact statement only for our fixed, public CLI notice, and
    # otherwise a closed vocabulary. No account tokens, generated text or private paths.
    return {
        "message_sha256": sha(raw),
        "bytes": len(raw.encode()),
        "diagnostic": NOTICE if raw == NOTICE else None,
        "hints": [word for word in TERMS if word.lower() in raw.lower()],
    }


class Timeline:
    def __init__(self):
        self.phase = "client"
        self.notices = []
        self.seen = []
        self.tid = None
        self.announced = None
        self.thread_started = 0
        self.verified = False
        self.trace = None
        self.ack = False
        self.filters = 0
        self.n = 0

    def state(self):
        return {
            "phase": self.phase,
            "barrier_passed": self.verified,
            "confirmed_thread": self.thread_started,
            "turn_acknowledged": self.ack,
            "events": list(self.seen),
            "notices": self.notices,
            "checked_settings": self.filters,
            "user_echo": bool(
                self.trace and any(m["item"] == "userMessage" for m in self.trace.items.values())
            ),
            "agent_final": bool(
                self.trace and any(m["item"] == "agentMessage" for m in self.trace.items.values())
            ),
            "turn_id_digest": sha(self.trace.turn) if self.trace and self.trace.turn else None,
        }

    def diagnostic(self, method, p):
        msg = details(p)
        target = p.get("threadId")
        exact = (
            method == "warning"
            and msg == NOTICE
            and set(p) <= {"threadId", "message"}
            and self.verified
            and self.phase in ("submitting", "acknowledged", "started")
            and target in (None, self.tid)
            and not self.notices
        )
        self.notices.append(
            {
                "method": method,
                "phase": self.phase,
                "at": stamp(),
                "ordinal": self.n,
                "target": "absent" if not target else "matching" if target == self.tid else "other",
                **summarize(msg),
                "decision": "expected_disabled_helper" if exact else "stop",
            }
        )
        if not exact:
            if p.get("willRetry"):
                raise r.Failure("retry_signal")
            if re.search(r"rate limit|usage limit|quota|\b429\b", msg, re.I):
                raise r.Failure("quota")
            raise r.Failure("unresolved_notice")

    def on_event(self, m, p):
        self.n += 1
        if m not in INERT and m not in STOP_METHODS:
            self.notices.append(
                {
                    "event_type_digest": sha(m),
                    "phase": self.phase,
                    "at": stamp(),
                    "decision": "stop",
                }
            )
            raise r.Failure("unsupported_event")
        if m not in (
            "item/agentMessage/delta",
            "item/reasoning/textDelta",
            "item/reasoning/summaryTextDelta",
        ):
            self.seen.append(m)
        if m in STOP_METHODS:
            self.diagnostic(m, p)
            return
        if m == "thread/started":
            tid = r.validated_thread(p["thread"], True)
            require(
                self.tid in (None, tid) and not self.verified and not self.thread_started,
                "Other session",
            )
            self.announced = tid
            self.thread_started += 1
        target = p.get("threadId")
        if target:
            require(target in (self.tid, self.announced), "Foreign event")
        if m == "thread/settings/updated":
            x = p["threadSettings"]
            require(
                x["model"] == r.MODEL
                and x["effort"] == r.EFFORT
                and x["modelProvider"] == "openai"
                and x.get("environments", []) == []
                and x.get("approvalPolicy", "never") == "never"
                and x.get("cwd", r.CWD) == r.CWD
                and not x.get("sandboxPolicy", {}).get("networkAccess", False),
                "Settings drift",
            )
        if m == "account/rateLimits/updated":
            i = p["rateLimits"]
            if any(i[k]["usedPercent"] >= 100 for k in ("primary", "secondary") if i.get(k)):
                raise r.Failure("quota")
        if self.trace is None:
            if m.startswith(("turn/", "item/")) or m == "thread/tokenUsage/updated":
                raise r.Failure("unexpected_prior_turn")
            return
        if m == "turn/started":
            self.phase = "started"
        if m == "item/completed" and p["item"]["type"] == "agentMessage":
            self.phase = "answer"
        if m == "turn/completed":
            self.phase = "completed"
        if self.trace.done and m == "thread/tokenUsage/updated":
            require(
                p["threadId"] == self.tid and p["turnId"] == self.trace.turn,
                "Foreign late telemetry",
            )
            usage = p["tokenUsage"]["total"]
            require(all(type(v) is int and v >= 0 for v in usage.values()), "Bad late accounting")
            if self.trace.usage is not None:
                require(
                    all(usage[k] == v for k, v in self.trace.usage["usage"].items()),
                    "Late usage drift",
                )
            return
        self.trace.update(m, p)

    def config(self, cfg):
        require(
            cfg.get("model") == r.MODEL
            and cfg.get("model_reasoning_effort") == r.EFFORT
            and cfg.get("model_provider") == "openai"
            and cfg.get("forced_login_method") == "chatgpt"
            and cfg.get("web_search") == "disabled"
            and cfg.get("approval_policy") == "never"
            and cfg.get("default_permissions") == r.PROFILE
            and all(
                cfg["features"].get(k) is False
                for k in (*r.DISABLE, "code_mode_host", "shell_tool")
            ),
            "Effective settings changed",
        )
        self.filters += 1


class RPC(r.Session):
    def __init__(self, proc, until, trail, stopped):
        super().__init__(proc, until)
        self.on_event = trail.on_event
        self.trail = trail
        self.stopped = stopped
        self.turn_requests = 0

    def receive(self):
        while b"\n" not in self.buffer:
            if self.stopped():
                raise r.Failure("operator_stop")
            left = self.until - time.monotonic()
            if left <= 0:
                raise r.Failure("timeout")
            if not select.select([self.proc.stdout], [], [], min(left, 0.4))[0]:
                continue
            data = os.read(self.proc.stdout.fileno(), 65536)
            if not data:
                raise r.Failure("closed_pipe")
            self.buffer += data
            require(len(self.buffer) <= 1000000, "Frame limit")
        line, self.buffer = self.buffer.split(b"\n", 1)
        obj = strict(line)
        if "error" in obj and "id" in obj:
            self.trail.diagnostic("rpc_error", obj["error"])
        return obj

    def send(self, obj):
        require(
            not self.stopped()
            and obj["method"]
            in (
                "initialize",
                "initialized",
                "config/read",
                "model/list",
                "account/rateLimits/read",
                "thread/start",
                "turn/start",
            ),
            "Unauthorized RPC",
        )
        if obj["method"] == "turn/start":
            require(
                self.trail.verified
                and self.trail.trace
                and not self.turn_requests
                and obj["params"] == user_turn(self.trail.tid, self.trail.trace.packet),
                "Unbound or repeated submission",
            )
            self.turn_requests += 1
        super().send(obj)

    def drain(self, quiet=0.4, limit=5):
        until = time.monotonic() + limit
        while True:
            if self.stopped():
                raise r.Failure("operator_stop")
            if time.monotonic() > until:
                raise r.Failure("unstable_barrier")
            if not self.buffer and not select.select([self.proc.stdout], [], [], quiet)[0]:
                break
            self.event(self.receive())

    def cross(self):
        self.trail.config(self.ask("config/read", {"cwd": r.CWD, "excludeOrigins": True})["config"])
        self.drain()


def barrier(client, *, online):
    t = client.trail
    t.phase = "opening"
    if online:
        tid, context = r.begin(client)
    else:
        require(client.initialize(), "Invalid version")
        t.config(client.ask("config/read", {"cwd": r.CWD, "excludeOrigins": True})["config"])
        tid = r.validate_start(client.ask("thread/start", r.start_options()))
        context = {"thread_hash": sha(tid), "fixture": True}
    t.tid = tid
    t.phase = "barrier"
    client.cross()
    require(
        t.announced == tid and t.thread_started == 1 and not t.notices and not client.turn_requests,
        "Pending notifications",
    )
    t.phase = "ready"
    t.verified = True
    return context


def transact(client, packet, proof):
    """Post a single exact text and its schema, then validate the event stream, including late notices."""
    t = client.trail
    require(t.verified and t.phase == "ready" and not client.turn_requests, "No fresh slot")
    client.drain(quiet=0.08)
    t.trace = Trace(t.tid, packet)
    t.phase = "submitting"
    proof["request_binding"] = digest(packet)
    proof["submitted_at"] = stamp()
    result = client.ask("turn/start", user_turn(t.tid, packet))
    t.trace.restrict_id(result["turn"]["id"])
    t.ack = True
    if t.phase == "submitting":
        t.phase = "acknowledged"
    while not t.trace.done:
        client.event(client.receive())
    delivery = t.trace.result()
    t.phase = "closing"
    client.cross()
    require(client.turn_requests == 1, "More than one request")
    require(
        not t.trace.usage
        or t.trace.usage.get("window") is None
        or t.trace.usage["window"] >= 158786,
        "Low reported headroom",
    )
    return delivery


class BoundRPC(RPC):
    """A preflight session has no writer capability, even if called by mistake."""

    grant = None

    def send(self, obj):
        if obj.get("method") == "turn/start":
            from scripts.main4_w1 import journal
            from scripts.main4_w1 import registry as g

            require(self.grant is not None and not self.turn_requests, "Uncharged or second turn")
            n, issue = self.grant
            reg = g.Registry()
            book = journal.load(reg)
            require(
                book.phase == "issued"
                and book.count == n
                and book.head == issue
                and not book.stopped()
                and obj["params"] == user_turn(self.trail.tid, reg.fetch(n))
                and g.read(f"state/use/{n:02}.json")["issue"] == issue,
                "Unapproved request",
            )
            g.store(
                f"state/send/{n:02}.json",
                {
                    "issue": issue,
                    "packet": digest(reg.fetch(n)),
                    "thread_hash": sha(self.trail.tid),
                    "before_send": stamp(),
                },
            )
        super().send(obj)


@contextlib.contextmanager
def live_client(trail, stopped, *, grant=None):
    """Only the sealed campaign may submit user text. No connection to the test server."""
    with subprocess.Popen(
        launch_args(),
        cwd="/tmp",
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
        env=r.ENV,
        bufsize=0,
    ) as child:
        client = BoundRPC(child, time.monotonic() + LIMIT, trail, stopped)
        client.grant = grant
        try:
            yield client
        finally:
            with contextlib.suppress(OSError):
                child.stdin.close()
            if child.poll() is None:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=3)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(child.pid, signal.SIGKILL)
                child.wait(timeout=3)
