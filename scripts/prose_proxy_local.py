#!/usr/bin/env python3
"""One serialized, offline Ollama role. No resident service or external fallback."""

import errno
import fcntl
import json
import os
import re
import signal
import socket
import subprocess
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

from scripts import local_rewriter as client
from scripts import research_ollama as ollama
from scripts.prose_common import read_json
from scripts.prose_reader_study import require
from scripts.research_cases import digest, local
from scripts.research_ledger import transaction

QWEN, MISTRAL, DOLPHIN = (ollama.TAGS[i] for i in (0, 3, 4))
PINS = {
    QWEN: "56671c2ab9385f9cfcb404638e32cd62d88e3501d44822208363c010179a3c90",
    MISTRAL: "a87f7a7022474ac6eb62539fbe7c6302e60194bbb9002010aa13fe2f454ad479",
    DOLPHIN: "669007b377b48d4b3cf669555897441fcd86d93aa5cea037eed3d4df51a535a5",
}
ADDRESS = ("127.0.0.1", 11434)


def available_gib():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 2**20
    raise RuntimeError("RAM check unavailable")


def inactive():
    with socket.socket() as sock:
        if sock.connect_ex(ADDRESS) != errno.ECONNREFUSED:
            return False
    for path in Path("/proc").glob("[0-9]*/comm"):
        try:
            if path.read_text().strip() in {
                "ollama",
                "ollama_llama_server",
                "ollama-runner",
            }:
                return False
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
    return True


def terminate(p):
    if p is None or p.poll() is not None:
        return
    p.terminate()
    try:
        p.wait(timeout=15)
    except subprocess.TimeoutExpired:
        p.kill()
        p.wait()


def namespace(models, bridge):
    # Only a private Unix socket crosses the loopback-only network namespace.
    command = [
        "/usr/bin/bwrap",
        "--unshare-all",
        "--die-with-parent",
        "--new-session",
        "--cap-drop",
        "ALL",
        "--ro-bind",
        "/usr",
        "/usr",
        "--symlink",
        "usr/bin",
        "/bin",
        "--symlink",
        "usr/lib",
        "/lib",
        "--symlink",
        "usr/lib64",
        "/lib64",
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--tmpfs",
        "/tmp",
        "--ro-bind",
        "/sys/devices/system",
        "/sys/devices/system",
        "--ro-bind",
        str(models),
        "/models",
        "--bind",
        bridge,
        "/bridge",
        "--chdir",
        "/tmp",
        "--clearenv",
    ]
    env = {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "HOME": "/tmp",
        "OLLAMA_MODELS": "/models",
        "OLLAMA_HOST": "127.0.0.1:11434",
        "OLLAMA_MAX_LOADED_MODELS": "1",
        "OLLAMA_NUM_PARALLEL": "1",
        "OLLAMA_NO_CLOUD": "1",
        "OLLAMA_NOPRUNE": "1",
        "CUDA_VISIBLE_DEVICES": "-1",
        "OLLAMA_VULKAN": "0",
        "OLLAMA_KEEP_ALIVE": "5m",
        "HARNESS2_NO_DOTENV": "1",
    }
    for k, v in env.items():
        command.extend(("--setenv", k, v))
    return [
        *command,
        "/bin/bash",
        "-ec",
        """
test "$(ls /proc/sys/net/ipv4/conf | sort | xargs)" = "all default lo"
socat UNIX-LISTEN:/bridge/ollama.sock,fork TCP4:127.0.0.1:11434 &
exec /usr/local/bin/ollama serve
""",
    ]


def check_route(route):
    tag = route["tag"]
    require(PINS.get(tag) == route["digest"], "Unexpected local model")
    ollama.verify(route)
    matches = [
        m
        for m in client._request("/api/tags", timeout=8)["models"]
        if m["name"].casefold() == tag.casefold()
    ]
    require(
        len(matches) == 1
        and not matches[0].get("remote_host")
        and not matches[0].get("remote_model"),
        "Nonlocal tag",
    )


@contextmanager
def scope(tag):
    require(
        os.getenv("HARNESS2_NO_DOTENV") == "1" and inactive(),
        "Expected an idle host and clean environment",
    )
    route = ollama.contract(tag)
    require(PINS.get(tag) == route["digest"], "Manifest mismatch")
    models = Path.home() / ".ollama/models"
    name, version = tag.split(":")
    manifest = (
        models
        / "manifests/registry.ollama.ai"
        / (name if "/" in name else "library/" + name)
        / version
    )
    size = 0
    for layer in read_json(manifest)["layers"]:
        require(re.fullmatch("sha256:[0-9a-f]{64}", layer["digest"]), "Invalid layer")
        blob = models / "blobs" / layer["digest"].replace(":", "-")
        require(blob.stat().st_size == layer["size"], "Incomplete model")
        size += layer["size"]
    require(
        available_gib() >= size / 2**30 + 8, "Not enough free memory for a scoped load"
    )
    env = {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "LANG": "C.UTF-8",
        "HARNESS2_NO_DOTENV": "1",
    }

    def child(cmd):
        return subprocess.Popen(
            cmd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    with tempfile.TemporaryDirectory(prefix="reader-loop-") as bridge:
        server = relay = None
        try:
            server = child(namespace(models, bridge))
            sock = Path(bridge) / "ollama.sock"
            for _ in range(60):
                require(server.poll() is None, "Private Ollama startup failed")
                if sock.exists():
                    break
                time.sleep(0.5)
            require(sock.exists(), "No scope socket")
            relay = child(
                [
                    "/usr/bin/socat",
                    "TCP4-LISTEN:11434,bind=127.0.0.1,reuseaddr,fork",
                    "UNIX-CONNECT:" + str(sock),
                ]
            )
            for _ in range(50):
                time.sleep(0.5)
                require(
                    relay.poll() is None and server.poll() is None,
                    "Ollama bridge failed",
                )
                try:
                    client._request("/api/tags", timeout=3)
                    break
                except client.WriterRequestError:
                    continue
            check_route(route)
            print(
                "Scoped local model",
                tag,
                "PID",
                server.pid,
                "available GiB",
                round(available_gib(), 1),
                flush=True,
            )
            yield route
        finally:
            # Signal the actual serve process inside our bwrap tree, never an unrelated daemon.
            if server is not None and server.poll() is None:
                pending = [server.pid]
                while pending:
                    pid = pending.pop()
                    try:
                        node = Path(f"/proc/{pid}")
                        pending.extend(
                            map(
                                int, (node / f"task/{pid}/children").read_text().split()
                            )
                        )
                        if (node / "comm").read_text().strip() == "ollama" and (
                            node / "cmdline"
                        ).read_bytes().split(b"\0")[1:2] == [b"serve"]:
                            os.kill(pid, signal.SIGTERM)
                    except (FileNotFoundError, ProcessLookupError):
                        continue
                try:
                    server.wait(timeout=12)
                except subprocess.TimeoutExpired:
                    pass
            terminate(relay)
            terminate(server)
            for _ in range(50):
                if inactive():
                    break
                time.sleep(0.2)
            require(inactive(), "Verify orphan or occupied port before continuing")
            print("Scoped shutdown verified", flush=True)


@contextmanager
def exclusive(root):
    root.mkdir(parents=True, exist_ok=True)
    with local(root, "session.lock").open("a") as file:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def unpack(record):
    require(record["receipt"] == digest(record["content"]), "Changed study receipt")
    return record["content"]


def sealed(value):
    return {"content": value, "receipt": digest(value)}


def notation(schema):
    if "enum" in schema:
        return "|".join(schema["enum"])
    if schema["type"] == "object":
        return {k: notation(v) for k, v in schema["properties"].items()}
    if schema["type"] == "array":
        return [notation(schema["items"])]
    return "string"


def spec_text(schema, revision=3):
    """Describe constraints separately. Do not demonstrate an invalid enum string."""
    fields = []

    def shape(node, path):
        if node["type"] == "object":
            return {k: shape(v, path + [k]) for k, v in node["properties"].items()}
        if node["type"] == "array":
            fields.append(
                ".".join(path)
                + ': [] or nested arrays of separate string IDs such as [["1","2"]].'
            )
            return []
        if "enum" in node:
            fields.append(".".join(path) + ": choose ONE of " + ", ".join(node["enum"]))
        elif revision >= 3:
            return "string"
        return ""

    example = shape(schema, [])
    if revision >= 3:
        return (
            "\n\nReturn exactly one JSON object with this structure. Replace each string placeholder with actual text. "
            "Each text field must be a single nonempty string, never an array. Keep explanations under 18 words. "
            "Never omit a key. Use double quotes. No Markdown. For a rewrite, include the whole edited text. "
            "For any empty slot choose exactly one allowed label.\n"
            + json.dumps(example, separators=(",", ":"))
            + "\n"
            + "\n".join(fields)
        )
    return (
        "\n\nReturn JSON only. Fill this structure exactly, no other keys. "
        "Use double-quoted string values. Each explanation at most 18 words. "
        "Use one choice per field, never combine labels. No Markdown.\n"
        + json.dumps(example, separators=(",", ":"))
        + "\n"
        + "\n".join(fields)
    )


def matches(value, schema):
    if "enum" in schema:
        return value in schema["enum"]
    if schema["type"] == "object":
        fields = schema["properties"]
        return (
            isinstance(value, dict)
            and set(value) == set(fields)
            and all(matches(value[k], v) for k, v in fields.items())
        )
    if schema["type"] == "array":
        return (
            isinstance(value, list)
            and schema.get("minItems", 0) <= len(value) <= schema["maxItems"]
            and all(matches(v, schema["items"]) for v in value)
        )
    return isinstance(value, str)


class Boundary(Exception):
    """Return control before reserving another call."""


def verify_local_loss(root, slot, record):
    # Host evidence, never a successful model receipt. Only usable when the
    # transaction's full original pending state and dead scope were preserved.
    from scripts.prose_reader_study import pinned

    host = json.loads(
        pinned(
            local(root, "checks/interrupt-103-host.json"),
            "577121347302368791035bc5c76d6a7749a511647f514e6604826c5bf5e1b78d",
        )
    )
    old = unpack(
        json.loads(
            pinned(
                local(root, "checks/interrupt-103-original.json"),
                host["original_sha256"],
            )
        )
    )
    require(
        host["slot"] == slot
        and host["exit_code"] == 143
        and not host["allow_retry"]
        and not host["remaining_process"]
        and not host["listener"]
        and host["exclusive_lock"]
        and not host["reply_available"]
        and host["route"] == "isolated loopback only"
        and old["entries"][slot]["state"] == "pending"
        and old["entries"][slot]["request"] == record["request"]
        and record
        == {
            "request": record["request"],
            "done_reason": "lost_local",
            "host": digest(host),
            "value": None,
        },
        "Unverified local interruption",
    )


class LocalStudy:
    def __init__(self, root, config):
        self.root = root
        self.batch = None
        self.closing = False
        self.config = config
        self.identity = digest(config)
        self.budget = config["roles"]
        self.initial = sealed({"study": self.identity, "entries": {}})

    def entries(self):
        path = local(self.root, "reservations.json")
        state = unpack(read_json(path) if path.exists() else self.initial)
        require(state["study"] == self.identity, "Study changed")
        return state["entries"]

    def verify(self):
        entries = self.entries()
        for slot, entry in entries.items():
            require(
                entry["state"] in ("settled", "failed_local"),
                "Unsettled request. Never redispatch",
            )
            result = unpack(read_json(local(self.root, f"receipts/{slot}.json")))
            require(
                digest(result) == entry["proof"]
                and result["request"] == entry["request"],
                "Changed reply",
            )
            request = entry["request"]
            tag, limit = self.budget[request["role"]]
            if entry["state"] == "failed_local":
                verify_local_loss(self.root, slot, result)
            else:
                require(
                    result["model"] == tag
                    and result["digest"] == PINS[tag]
                    and result["done_reason"] in ("stop", "length"),
                    "Bad model receipt",
                )
            require(
                request["study"] == self.identity
                and slot == digest([request["role"], request["unit"]])
                and sum(
                    v["request"]["role"] == request["role"] for v in entries.values()
                )
                <= limit,
                "Invalid route or cost",
            )
        return entries

    def call(self, route, role, unit, system, prompt, schema, limit, temperature=0.1):
        tag, cap = self.budget[role]
        require(
            route["tag"] == tag and route["digest"] == PINS[tag],
            "Model not allowed for role",
        )
        slot = digest([role, unit])
        opts = {
            "seed": int(slot[:7], 16),
            "temperature": temperature,
            "num_ctx": 8192,
            "num_predict": limit,
            "num_thread": 8,
            "num_gpu": 0,
        }
        entries = self.entries()
        # Before revision 2 there was no prompt revision in the reservation.
        revision = entries[slot]["request"].get("revision", 1) if slot in entries else 3
        legacy = role == "curate" and unit in {"0b197ee70497822f", "1c716bc8ef2d8236"}
        if revision in (2, 3):
            prompt += spec_text(schema, revision)
        elif not legacy:
            template = json.dumps(notation(schema), separators=(",", ":"))
            prompt += (
                "\n\nOutput exactly one compact JSON object with these exact keys. "
                "Replace string with text. For | alternatives use exactly one option. "
                "No markdown, extra fields, lists of explanations or commentary. Each explanation at most 18 words. "
                "For a fiction rewrite include the full passage.\n" + template
            )
        payload = {
            "model": tag,
            "stream": False,
            "keep_alive": "5m",
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "format": schema,
            "options": opts,
        }
        if tag == QWEN:
            payload["think"] = False
        request = {
            "study": self.identity,
            "role": role,
            "unit": unit,
            "payload": digest(payload),
            "options": opts,
        }
        path = local(self.root, f"receipts/{slot}.json")
        if revision in (2, 3):
            request["revision"] = revision
        if slot in entries:
            old = entries[slot]
            require(
                old["request"] == request
                and old["state"] in ("settled", "failed_local"),
                "Changed or unresolved call",
            )
            proof = unpack(read_json(path))
            require(
                digest(proof) == old["proof"] and proof["request"] == request,
                "Changed reply",
            )
            if old["state"] == "failed_local":
                verify_local_loss(self.root, slot, proof)
            return proof["value"]
        if self.batch == 0 or self.closing:
            raise Boundary("operator" if self.closing else "batch")
        require(
            not path.exists()
            and all(
                v["state"] in ("settled", "failed_local") for v in entries.values()
            ),
            "Unresolved reservation",
        )
        require(not local(self.root, "STOP").exists(), "Operator stop")
        require(
            sum(v["request"]["role"] == role for v in entries.values()) < cap,
            "Role ceiling",
        )
        require(available_gib() >= 6, "Memory boundary")
        check_route(route)
        with transaction(
            self.root, "reservations", sealed({"study": self.identity, "entries": {}})
        ) as record:
            state = unpack(record)
            require(
                state == {"study": self.identity, "entries": entries}, "Changed ledger"
            )
            state["entries"][slot] = {
                "request": request,
                "state": "pending",
                "start": time.time(),
            }
            record.update(sealed(state))
        if self.batch is not None:
            self.batch -= 1
        result = client._request("/api/chat", payload, timeout=600)
        require(
            result.get("model") == tag
            and result.get("done") is True
            and result.get("done_reason") in ("stop", "length")
            and not result.get("message", {}).get("thinking"),
            "Unverified delivery",
        )
        raw = result["message"]["content"]
        value = None
        if result["done_reason"] == "stop":
            try:
                value = json.loads(raw)
                if not matches(value, schema):
                    value = None
            except (TypeError, ValueError):
                pass
        proof = {
            "request": request,
            "digest": route["digest"],
            "raw": raw,
            "value": value,
            **{
                k: result.get(k)
                for k in (
                    "model",
                    "done_reason",
                    "total_duration",
                    "load_duration",
                    "prompt_eval_count",
                    "eval_count",
                )
            },
        }
        from scripts.prose_common import write_json

        write_json(path, sealed(proof))
        with transaction(self.root, "reservations", {}) as record:
            state = unpack(record)
            entry = state["entries"][slot]
            require(
                entry["state"] == "pending" and entry["request"] == request,
                "Wrong reservation",
            )
            entry.update(
                state="settled",
                proof=digest(proof),
                finish=time.time(),
                remaining_gib=round(available_gib(), 3),
            )
            record.update(sealed(state))
        print(
            role,
            slot[:8],
            result["done_reason"],
            result.get("prompt_eval_count"),
            result.get("eval_count"),
            flush=True,
        )
        return value
