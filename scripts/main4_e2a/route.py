"""Ephemeral local Codex protocol startup and no-turn validation. No prompt dispatch here."""

import contextlib
import csv
import hashlib
import json
import os
import re
import select
import shutil
import signal
import subprocess
import time
from pathlib import Path

from scripts import candidate_isolation as iso
from scripts.main4.common import encode, require, sha
from scripts.research_cases import digest

MODEL = "gpt-6.2-sol"
EFFORT = "medium"
VERSION = "0.180.0"
CWD = "/work/sandbox_candidate"
PROFILE = "evolution"
BINARY = "/opt/codex-bin/codex"
DISABLE = (
    "apps",
    "plugins",
    "hooks",
    "memories",
    "multi_agent",
    "multi_agent_v2",
    "browser_use",
    "computer_use",
    "image_generation",
)
ENV = {"PATH": "/usr/local/bin:/usr/bin:/bin", "LANG": "C.UTF-8", "HARNESS2_NO_DOTENV": "1"}


def binary():
    require(os.environ.get("HARNESS2_NO_DOTENV") == "1", "No dotenv")
    p = Path(shutil.which("codex") or "").resolve()
    require(p.is_file() and p.name == "codex" and VERSION in str(p), "Unapproved CLI")
    return p


def hash_file(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def settings():
    # Reuse the verified host's named, root-denying, offline tool profile.
    previous = iso._codex_options(MODEL, edit=False)
    only = [previous[i + 1] for i, t in enumerate(previous) if t == "-c"]
    require(
        'web_search="disabled"' in only
        and 'model_reasoning_effort="medium"' in only
        and 'model_provider="openai"' in only
        and 'forced_login_method="chatgpt"' in only
        and any('":root"="deny"' in x and '"/auth"="deny"' in x for x in only)
        and "permissions.evolution.network.enabled=false" in only,
        "Changed protections",
    )
    return only + [
        f'model="{MODEL}"',
        "analytics.enabled=false",
        'model_reasoning_summary="none"',
        "project_doc_max_bytes=0",
        "mcp_servers={}",
    ]


def argv():
    return [
        BINARY,
        "app-server",
        "--stdio",
        "--strict-config",
        *[x for a in settings() for x in ("-c", a)],
        *[a for feature in DISABLE for a in ("--disable", feature)],
    ]


def command(*, connected):
    require(type(connected) is bool, "Missing connection intent")
    cmd = iso._namespace(network=connected)
    iso._mount_reference_pool(cmd, {})
    cmd += [
        "--dir",
        "/packages",
        "--tmpfs",
        "/auth",
        "--setenv",
        "CODEX_HOME",
        "/auth",
        "--setenv",
        "HARNESS2_NO_DOTENV",
        "1",
        "--ro-bind",
        str(binary()),
        BINARY,
        "--tmpfs",
        CWD,
        "--remount-ro",
        CWD,
    ]
    if connected:
        for name in ("ssl/certs", "resolv.conf", "hosts", "nsswitch.conf"):
            f = Path("/etc") / name
            if f.exists():
                cmd += ["--ro-bind", str(f.resolve()), str(f)]
        # Standard file login, visible to the trusted CLI only. Never open,
        # copy, log or load credential bytes in the harness.
        cmd += ["--ro-bind", str(Path.home() / ".codex" / "auth.json"), "/auth/auth.json"]
    cmd += ["--chdir", CWD, *argv()]
    return cmd


def start_options():
    return {
        "cwd": CWD,
        "model": MODEL,
        "modelProvider": "openai",
        "allowProviderModelFallback": False,
        "approvalPolicy": "never",
        "permissions": PROFILE,
        "experimentalRawEvents": False,
        "ephemeral": True,
        "environments": [],
        "dynamicTools": [],
        "isolatedDynamicTools": True,
        "baseInstructions": "",
        "developerInstructions": "",
        "useSearchMcp": False,
        "config": {"model_reasoning_effort": EFFORT, "web_search": "disabled"},
    }


class Failure(ValueError):
    pass


class Session:
    """Linewise JSON-RPC with a single process deadline and a bounded input buffer."""

    def __init__(self, proc, until):
        self.proc = proc
        self.until = until
        self.buffer = b""
        self.number = 0
        self.methods = []
        self.on_event = self.initial_event

    def initial_event(self, m, p):
        if m in (
            "error",
            "warning",
            "configWarning",
            "model/rerouted",
            "turn/started",
            "item/started",
            "turn/completed",
            "modelProvider/authRecoveryStarted",
        ):
            raise Failure("startup_event_" + m.replace("/", "_"))

    def send(self, obj):
        raw = (encode(obj) + "\n").encode()
        sent = 0
        while sent < len(raw):
            count = self.proc.stdin.write(raw[sent:])
            if not count:
                raise Failure("short_write")
            sent += count
        self.proc.stdin.flush()

    def receive(self):
        while b"\n" not in self.buffer:
            remain = self.until - time.monotonic()
            if remain <= 0 or not select.select([self.proc.stdout], [], [], remain)[0]:
                raise Failure("timeout")
            chunk = os.read(self.proc.stdout.fileno(), 65536)
            if not chunk:
                raise Failure("transport_ended")
            self.buffer += chunk
            if len(self.buffer) > 1_000_000:
                raise Failure("transport_frame")
        line, self.buffer = self.buffer.split(b"\n", 1)
        return json.loads(line)

    def event(self, x):
        if "id" in x:
            raise Failure("unapproved_rpc")
        method = x["method"]
        require(
            type(method) is str and re.fullmatch(r"[a-zA-Z0-9_./-]{1,100}", method), "Bad event"
        )
        self.methods.append(method)
        if len(self.methods) > 12000:
            raise Failure("event_limit")
        self.on_event(method, x.get("params", {}))

    def ask(self, method, params):
        self.number += 1
        self.send({"id": self.number, "method": method, "params": params})
        while True:
            msg = self.receive()
            if msg.get("id") == self.number and "method" not in msg:
                if "error" in msg:
                    # Preserve a category only. RPC bodies can contain account or path data.
                    raise Failure(
                        "rpc_" + method.replace("/", "_") + "_" + str(msg["error"].get("code"))
                    )
                return msg["result"]
            self.event(msg)

    def initialize(self):
        r = self.ask(
            "initialize",
            {
                "clientInfo": {"name": "research_client", "version": "1.0.0"},
                "capabilities": {"experimentalApi": True},
            },
        )
        self.send({"method": "initialized", "params": {}})
        return VERSION in r["userAgent"]


@contextlib.contextmanager
def startup(connected=False, seconds=65):
    cmd = command(connected=connected)
    until = time.monotonic() + seconds
    with subprocess.Popen(
        cmd,
        cwd="/tmp",
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
        env=ENV,
        bufsize=0,
    ) as child:
        try:
            yield Session(child, until)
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


def validated_thread(thread, empty=False):
    require(
        thread["model"] == MODEL
        and thread["modelProvider"] == "openai"
        and thread["reasoningEffort"] == EFFORT
        and thread.get("cliVersion") == VERSION
        and thread["ephemeral"] is True
        and not thread["path"]
        and thread["cwd"] == CWD
        and thread["environments"] == []
        and not thread["forkedFromId"]
        and not thread["parentThreadId"]
        and not thread.get("gitInfo")
        and re.fullmatch(r"[0-9a-f-]{36}", thread["id"]),
        "Thread or model mismatch",
    )
    if empty:
        require(thread["turns"] == [] and not thread.get("preview"), "Nonempty history")
    return thread["id"]


def validate_start(r):
    thread = r["thread"]
    tid = validated_thread(thread, True)
    require(
        r["model"] == MODEL
        and r["reasoningEffort"] == EFFORT
        and r["modelProvider"] == "openai"
        and r["isolatedDynamicTools"] is True
        and r["instructionSources"] == []
        and r["activePermissionProfile"]["id"] == PROFILE
        and r["approvalPolicy"] == "never"
        and r["cwd"] == CWD
        and r["multiAgentMode"] == "explicitRequestOnly"
        and r["sandbox"]["networkAccess"] is False
        and (
            r["sandbox"]["type"] == "readOnly"
            or (
                r["sandbox"]["type"] == "workspaceWrite"
                and r["sandbox"]["writableRoots"] == ["/tmp"]
            )
        ),
        "Session exposure",
    )
    return tid


def begin(s):
    require(s.initialize(), "Different client version")
    cfg = s.ask("config/read", {"cwd": CWD, "excludeOrigins": True})["config"]
    essential = {
        "model": MODEL,
        "model_provider": "openai",
        "forced_login_method": "chatgpt",
        "model_reasoning_effort": EFFORT,
        "approval_policy": "never",
        "web_search": "disabled",
        "default_permissions": PROFILE,
    }
    require(
        all(cfg.get(k) == v for k, v in essential.items())
        and all(cfg["features"].get(k) is False for k in DISABLE),
        "Effective configuration mismatch",
    )
    listing = s.ask("model/list", {"limit": 100, "modelProvider": "openai"})["data"]
    models = [r for r in listing if r.get("model") == MODEL]
    require(
        len(models) == 1
        and not models[0]["hidden"]
        and any(v["reasoningEffort"] == EFFORT for v in models[0]["supportedReasoningEfforts"]),
        "Missing route",
    )
    limits = s.ask("account/rateLimits/read", {"excludeResetCreditDetails": True})["rateLimits"]
    checks = {k: limits[k]["usedPercent"] < 100 for k in ("primary", "secondary") if limits.get(k)}
    if not checks or not all(checks.values()):
        raise Failure("quota")
    info = s.ask("thread/start", start_options())
    tid = validate_start(info)
    return tid, {
        "thread_hash": sha(tid),
        "effective": essential,
        "version": VERSION,
        "isolated_dynamic_only": True,
        "ephemeral": True,
        "environments": [],
        "dynamic_tools": [],
        "instruction_sources": [],
        "turns_before": 0,
        "network_for_tools": False,
        "disabled": list(DISABLE),
        "provider_fallback": False,
        "catalog_medium": True,
        "quota_available": checks,
        "model": info["model"],
        "effort": info["reasoningEffort"],
        "sandbox": info["sandbox"],
        "thread_model": info["thread"]["model"],
        "thread_effort": info["thread"]["reasoningEffort"],
    }


def route_signature():
    return {
        "binary_sha256": hash_file(binary()),
        "bwrap_sha256": hash_file(Path(shutil.which("bwrap"))),
        "cli": VERSION,
        "config": settings(),
        "model": MODEL,
        "effort": EFFORT,
        "command_digest": digest(command(connected=True)),
        "env": ENV,
        "start_options": start_options(),
        "disabled": list(DISABLE),
        "timeout_seconds": 240,
        "automatic_retries": 0,
    }


def fit(reg):
    from scripts.main4 import forms
    from scripts.main4_e2a.common import AREA, prior, size, strict
    from scripts.main4_redesign import judgment as j

    # Local published model metadata only. No login details or stored sessions.
    catalog = strict((Path.home() / ".codex" / "models_cache.json").read_bytes())
    rows = [r for r in catalog["models"] if r["slug"] == MODEL]
    require(
        len(rows) == 1
        and any(m["effort"] == EFFORT for m in rows[0]["supported_reasoning_levels"])
        and catalog["client_version"] == VERSION,
        "Unconfirmed model metadata",
    )
    selected = rows[0]
    usable = selected["context_window"] * selected["effective_context_window_percent"] // 100
    # Historical metadata only. No answers, candidate text, token guesses or role IDs.
    table = AREA / "sol-calibration-01/controlled/RECEIPTS.csv"
    with table.open() as handle:
        past = [
            (int(r["input_tokens"]), int(r["output_tokens"]) - int(r["reasoning_output_tokens"]))
            for r in csv.DictReader(handle)
            if (r["model"], r["effort"], r["status"]) == (MODEL, EFFORT, "answered")
        ]
    require(len(past) == 87, "Missing capacity reference")
    visible = max(t[1] for t in past)
    bound = 65536
    fixtures = {r["file"]: r for r in strict(prior("checks/synthetic-forms-v2.json"))["bindings"]}
    results = []
    for task in reg.ordered:
        packet = reg.fetch(task["position"])
        limit = 16384 if task["role"] == "review" else 5000
        rc = fixtures[task["file"]]["response"]
        if task["role"] == "review":
            # Synthetic capacity witness only. Disjoint from live code and evidence.
            rc["other_account"] = "No further change."
            for r in rc["observations"]:
                r["account"] = "Form rehearsal only. No actual finding."
                for k, ref in (("source_quote", "draft"), ("new_quote", "proposal")):
                    q = r[k][:52]
                    if j.span(forms.projected(packet)[ref], q, 220):
                        r[k] = q
                    require(
                        j.span(forms.projected(packet)[ref], r[k], 220),
                        "Ungrounded capacity witness",
                    )
        else:
            for k, ref in (("a", "A"), ("b", "B")):
                require(
                    j.span(forms.projected(packet)[ref], rc["evidence"][0][k], 180),
                    "Invalid witness",
                )
        forms.parse(packet["schema"], encode(rc), limit)
        # RPC fields, quoting and escaped whitespace are explicitly charged.
        from scripts.main4_e2a.transport import user_turn

        rpc_bytes = size({"id": 6, "method": "turn/start", "params": user_turn("x" * 36, packet)})
        total = rpc_bytes + bound + bound + limit
        require(usable >= total and size(rc) < visible, "Capacity reference not met")
        results.append(
            {
                "id": task["position"],
                "rpc_bytes": rpc_bytes,
                "form_witness_bytes": size(rc),
                "guard_bytes": limit,
                "conservative_fit_units": total,
            }
        )
    return {
        "context": selected["context_window"],
        "effective_pct": selected["effective_context_window_percent"],
        "usable": usable,
        "overhead_reserve": bound,
        "reasoning_reserve": bound,
        "exact_tokens": None,
        "output_cap_external": None,
        "history_count": len(past),
        "largest_previous_visible": visible,
        "historical_metadata_digest": hash_file(table),
        "largest_previous_input": max(t[0] for t in past),
        "route": MODEL,
        "configured_effort": EFFORT,
        "version": VERSION,
        "maximum_fit_units": max(t["conservative_fit_units"] for t in results),
        "cases": results,
    }
