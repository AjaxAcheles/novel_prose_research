"""Mount only the data each untrusted research process is authorized to read."""
from __future__ import annotations

import hashlib
import json
import os
import re
import select
import selectors
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

from harness2.core.proposer import ProposerError
from harness2.native_cli import cli_errors, json_records, with_quota_retry

from scripts.prose_common import ROOT, read_json, write_json

MAX_FRAME = 512_000
MAX_LOCAL_SECONDS = 60
MAX_LLM_CALLS = 3
_SCIENCE = re.compile(
    r"^(?:numpy|scipy|sklearn|scikit.learn|lightgbm|joblib|threadpoolctl|spacy|thinc|blis|"
    r"cymem|murmurhash|preshed|srsly|pydantic|catalogue|confection|wasabi|weasel|onnxruntime|"
    r"packaging|typing_extensions|narwhals|cloudpickle)(?:[._-]|$)", re.I,
)
SAFE_ENV = {
    "PATH": "/usr/bin:/bin",
    "LANG": "C.UTF-8",
    "HOME": "/tmp",
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "PYTHONDONTWRITEBYTECODE": "1",
}


def redact(text):
    return re.sub(r"[0-9]{6,}:[A-Za-z0-9_-]{15,}|eyJ[A-Za-z0-9_.-]{20,}", "[redacted]", text)


def _namespace(*, network=False):
    binary = shutil.which("bwrap")
    if not binary:
        raise RuntimeError("Bubblewrap is required for novel_prose code evolution")
    command = [binary, "--unshare-all", "--die-with-parent", "--new-session", "--cap-drop", "ALL"]
    if network:
        command += ["--share-net"]
    command += ["--ro-bind", "/usr", "/usr", "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
                "--symlink", "usr/bin", "/bin", "--symlink", "usr/lib", "/lib",
                "--symlink", "usr/lib64", "/lib64", "--clearenv"]
    for name, value in SAFE_ENV.items():
        command += ["--setenv", name, value]
    return command


def _packages(command):
    import sysconfig

    packages = Path(sysconfig.get_path("purelib"))
    command += ["--dir", "/packages"]
    for entry in sorted(packages.iterdir()) if packages.is_dir() else ():
        if _SCIENCE.match(entry.name):
            command += ["--ro-bind", str(entry.resolve()), f"/packages/{entry.name}"]


def _mount_reference_pool(command, sources):
    command += ["--dir", "/reference_pool"]
    for book_id, path in sources.items():
        if not re.fullmatch(r"[A-Za-z0-9_-]+", book_id):
            raise ValueError("Invalid reference pool identifier")
        command += ["--ro-bind", str(path.resolve()), f"/reference_pool/{book_id}.txt"]


def probe_isolation():
    result = subprocess.run([*_namespace(), "/usr/bin/true"], capture_output=True, timeout=15)
    if result.returncode:
        raise RuntimeError("Bubblewrap namespace creation failed. Novel-prose evolution requires isolation.")


def _codex_options(model, *, edit):
    access = "write" if edit else "read"
    fs = (f'{{":root"="deny",":minimal"="read","/work/sandbox_candidate"="{access}",'
          '"/reference_pool"="read","/packages"="read","/opt/codex-bin"="read",'
          '"/tmp"="write","/auth"="deny"}')
    args = ["--ignore-user-config", "--skip-git-repo-check", "--ephemeral", "--json",
            "-c", 'forced_login_method="chatgpt"', "-c", 'model_provider="openai"',
            "-c", 'approval_policy="never"', "-c", 'web_search="disabled"',
            "-c", 'default_permissions="evolution"', "-c", f"permissions.evolution.filesystem={fs}",
            "-c", "permissions.evolution.network.enabled=false"]
    if model != "default":
        args += ["--model", model]
    return args


def codex_isolated(model, prompt, *, candidate, sources, audit, edit, timeout=900):
    """The provider sees the supplied prompt. Its tools get only the explicit mounts."""
    channel, _, model_id = model.partition("/")
    executable = shutil.which("codex")
    auth = Path.home() / ".codex" / "auth.json"
    if channel != "codex_cli" or not executable or not auth.is_file():
        raise RuntimeError("Code evolution requires codex_cli and the cached Codex file login")
    binary = Path(executable).resolve()
    with tempfile.TemporaryDirectory(prefix="prose-codex-") as tmp:
        home = Path(tmp)
        shutil.copyfile(auth, home / "auth.json")
        command = _namespace(network=True)
        if edit:
            _packages(command)
        _mount_reference_pool(command, sources)
        for name in ("ssl/certs", "resolv.conf", "hosts", "nsswitch.conf"):
            entry = Path("/etc") / name
            if entry.exists():
                command += ["--ro-bind", str(entry.resolve()), str(entry)]
        command += ["--ro-bind", str(binary.parent), "/opt/codex-bin",
                    "--bind", str(home), "/auth", "--setenv", "CODEX_HOME", "/auth",
                    "--setenv", "PYTHONPATH", "/packages",
                    "--" + ("bind" if edit else "ro-bind"), str(candidate.resolve()),
                    "/work/sandbox_candidate", "--chdir", "/work/sandbox_candidate",
                    f"/opt/codex-bin/{binary.name}", "exec", *_codex_options(model_id, edit=edit), "-"]
        def run():
            try:
                return subprocess.run(command, input=prompt, capture_output=True, text=True, timeout=timeout)
            except subprocess.TimeoutExpired as exc:
                raise ProposerError(f"Isolated Codex timed out after {timeout:g}s") from exc
        result = with_quota_retry(run, cli="codex")
    records = list(json_records(result.stdout or ""))
    answer = [redact(r["item"]["text"]) for r in records if r.get("type") == "item.completed"
              and r.get("item", {}).get("type") == "agent_message"]
    audit.parent.mkdir(parents=True, exist_ok=True)
    # Save the protocol metadata without shell output or environment values.
    write_json(audit, {"channel": "codex_cli", "model": model_id, "returncode": result.returncode,
                       "answer": answer[-1] if answer else ""})
    if result.returncode or not answer:
        detail = cli_errors(result).replace(str(home), "<private-codex-home>")
        detail = redact(detail)
        raise ProposerError(f"Isolated Codex failed (exit {result.returncode}): {detail[-400:]}")
    return answer[-1]


class CodexJudge:
    """One isolated invocation per uncached vote. The host alone keeps the audit."""

    def __init__(self, model, *, audit, timeout=900):
        channel, _, model_id = model.partition("/")
        if channel != "codex_cli" or not model_id.strip():
            raise ValueError("The novel-prose judge requires codex_cli/<model>")
        self.model, self.audit, self.timeout = model, audit, timeout

    def call(self, prompt, context, label):
        if context is not None:
            raise ValueError("The judge accepts blind prompt text only")
        digest = hashlib.sha256(json.dumps([self.model, label, prompt]).encode()).hexdigest()
        record = self.audit / f"{digest}.json"
        if record.is_file():
            cached = read_json(record)
            if cached.get("returncode") == 0 and cached.get("answer"):
                return SimpleNamespace(text=cached["answer"])
        with tempfile.TemporaryDirectory(prefix="prose-blind-judge-") as tmp:
            text = codex_isolated(self.model, prompt, candidate=Path(tmp), sources={}, audit=record,
                                  edit=False, timeout=self.timeout)
        return SimpleNamespace(text=text)


def _worker_command(candidate):
    command = _namespace()
    _packages(command)
    return [*command, "--ro-bind", str(candidate.resolve()), "/work/sandbox",
            "--ro-bind", str(ROOT / "scripts" / "candidate_worker.py"), "/entry.py",
            "--chdir", "/work/sandbox", "/usr/bin/python3", "-I", "/entry.py"]


def execute_candidate(candidate, scene_input, *, budget, complete):
    """Run a worker with no network or corpus mounts. Meter model calls in the parent."""
    if type(budget) is not int or not 0 <= budget <= MAX_LLM_CALLS:
        raise ValueError("Candidate budget must be an integer from zero to three")
    calls = 0
    exceeded = False
    error = ""
    text = ""
    started = time.monotonic()
    provider_wall = 0.0
    with subprocess.Popen(_worker_command(candidate), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL, env={}, bufsize=0) as proc:
        os.set_blocking(proc.stdin.fileno(), False)

        def local_remaining():
            return MAX_LOCAL_SECONDS - (time.monotonic() - started - provider_wall)

        def send(value):
            data = memoryview(json.dumps(value, ensure_ascii=False).encode() + b"\n")
            while data:
                remaining = local_remaining()
                if remaining <= 0 or not select.select([], [proc.stdin], [], remaining)[1]:
                    raise ValueError("Candidate did not read its input within the local execution budget")
                try:
                    data = data[os.write(proc.stdin.fileno(), data):]
                except BlockingIOError:
                    continue

        try:
            send({"scene": scene_input, "budget": budget})
            buffer = bytearray()
            with selectors.DefaultSelector() as selector:
                selector.register(proc.stdout, selectors.EVENT_READ)
                while True:
                    remaining = local_remaining()
                    if remaining <= 0:
                        raise ValueError("Candidate exceeded its 60-second local execution budget")
                    if b"\n" not in buffer:
                        if not selector.select(remaining):
                            raise ValueError("Candidate exceeded its 60-second local execution budget")
                        chunk = os.read(proc.stdout.fileno(), 8192)
                        if not chunk:
                            raise ValueError("Candidate exited without a result")
                        buffer.extend(chunk)
                        if len(buffer) > MAX_FRAME:
                            raise ValueError("Candidate returned an oversized protocol message")
                        continue
                    line, _, buffer = buffer.partition(b"\n")
                    message = json.loads(line)
                    if message.get("op") == "result" and isinstance(message.get("text"), str):
                        text = message["text"]
                        proc.stdin.close()
                        if proc.wait(timeout=min(remaining, 3)) != 0:
                            raise ValueError("Candidate worker exited unsuccessfully")
                        break
                    if message.get("op") != "model" or not all(isinstance(message.get(k), str)
                                                                for k in ("prompt", "system")):
                        raise ValueError("Invalid candidate protocol message")
                    if calls >= budget:
                        exceeded = True
                        raise ValueError("Candidate exceeded its branch model call budget")
                    calls += 1
                    start_call = time.monotonic()
                    try:
                        response = complete(message["prompt"], message["system"], calls)
                    finally:
                        provider_wall += time.monotonic() - start_call
                    send({"calls": calls, "text": response})
        except (ValueError, TypeError, AttributeError, OSError, subprocess.TimeoutExpired) as exc:
            error = str(exc)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
    return {"rewritten_text": text if not error else "", "llm_calls": calls,
            "local_cpu_seconds": max(0.0, time.monotonic() - started - provider_wall),
            "budget_exceeded": exceeded, "runtime_error": error}
