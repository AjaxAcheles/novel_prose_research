"""Mount only the data each untrusted research process is authorized to read."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
import os
import re
import select
import selectors
import shutil
import signal
import subprocess
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

from harness2.core.proposer import ProposerError
from harness2.native_cli import cli_errors, json_records, with_quota_retry

from scripts.prose_common import ROOT, read_json, write_json
from scripts.local_rewriter import WriterTransportError, validate_temperature

MAX_FRAME = 512_000
MAX_LOCAL_SECONDS = 60
MAX_LLM_CALLS = 2
MAX_ALTERNATIVES = 64
MAX_ALTERNATIVE_CHARS = 24_000
MAX_TRACE_CHARS = 160_000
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


def _codex_options(model, *, edit, composition=False):
    access = "write" if edit else "read"
    fs = (f'{{":root"="deny",":minimal"="read","/work/sandbox_candidate"="{access}",'
          '"/reference_pool"="read","/packages"="read","/opt/codex-bin"="read",'
          '"/tmp"="write","/auth"="deny"}')
    if composition:
        fs = fs[:-1] + ',"/work/research_evidence"="read"}'
    args = ["--ignore-user-config", "--skip-git-repo-check", "--ephemeral", "--json",
            "-c", 'forced_login_method="chatgpt"', "-c", 'model_provider="openai"',
            "-c", 'approval_policy="never"', "-c", 'model_reasoning_effort="medium"',
            "-c", 'web_search="live"' if edit else 'web_search="disabled"',
            "-c", 'default_permissions="evolution"', "-c", f"permissions.evolution.filesystem={fs}",
            "-c", f"permissions.evolution.network.enabled={str(edit).lower()}"]
    if model != "default":
        args += ["--model", model]
    return args


def codex_isolated(model, prompt, *, candidate, sources, audit, edit, timeout=900, retry_quota=True, research_evidence=None):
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
        if research_evidence is not None:
            command += ["--ro-bind", str(Path(research_evidence).resolve()), "/work/research_evidence"]
        for name in ("ssl/certs", "resolv.conf", "hosts", "nsswitch.conf"):
            entry = Path("/etc") / name
            if entry.exists():
                command += ["--ro-bind", str(entry.resolve()), str(entry)]
        command += ["--ro-bind", str(binary.parent), "/opt/codex-bin",
                    "--bind", str(home), "/auth", "--setenv", "CODEX_HOME", "/auth",
                    "--setenv", "PYTHONPATH", "/packages",
                    "--" + ("bind" if edit else "ro-bind"), str(candidate.resolve()),
                    "/work/sandbox_candidate", "--chdir", "/work/sandbox_candidate",
                    f"/opt/codex-bin/{binary.name}", "exec", *_codex_options(model_id, edit=edit, composition=research_evidence is not None), "-"]
        def run():
            try:
                return subprocess.run(command, input=prompt, capture_output=True, text=True, timeout=timeout)
            except subprocess.TimeoutExpired as exc:
                raise ProposerError(f"Isolated Codex timed out after {timeout:g}s") from exc
        result = with_quota_retry(run, cli="codex") if retry_quota and not os.environ.get("PROSE_BOUNDED_GATE") else run()
    records = list(json_records(result.stdout or ""))
    answer = [redact(r["item"]["text"]) for r in records if r.get("type") == "item.completed"
              and r.get("item", {}).get("type") == "agent_message"]
    audit.parent.mkdir(parents=True, exist_ok=True)
    # Save the protocol metadata without shell output or environment values.
    write_json(audit, {"channel": "codex_cli", "model": model_id, "reasoning_effort": "medium", "returncode": result.returncode,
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


def _edit_stats(stats):
    """Only numeric diagnostics may leave the sandbox alongside the rewrite."""
    reasons = {"story", "voice", "empty", "cosmetic", "dialogue", "quantity", "polarity",
               "modality", "logic", "low_gain", "overlap", "scene_length", "alignment", "duplicate"}
    if not isinstance(stats, dict) or not isinstance(stats.get("rejected"), dict):
        raise ValueError("Expected select_edits output with edit_stats")
    generated, accepted, rejected = stats.get("generated"), stats.get("accepted"), stats["rejected"]
    if (not rejected.keys() <= reasons
            or any(type(n) is not int or not 0 <= n <= 1_000_000 for n in (generated, accepted, *rejected.values()))
            or generated != accepted + sum(rejected.values())):
        raise ValueError("Invalid edit counts")
    return {"generated": generated, "accepted": accepted, "rejected": rejected}


def _verify_splices(draft, message, accepted, *, edit_policy="semantic"):
    """Reconstruct the scene on the host using only checked source-bound edits."""
    from sandbox.edit_policy import select_edits, source_id, _WORD

    applied = message.get("applied")
    if not isinstance(applied, list) or len(applied) != accepted:
        raise ValueError("Missing applied edit records")
    edits = []
    cursor = 0
    reconstructed = []
    for entry in applied:
        if not isinstance(entry, dict):
            raise ValueError("Invalid applied edit")
        start, end, text = entry.get("start"), entry.get("end"), entry.get("text")
        if (type(start) is not int or type(end) is not int or not cursor <= start < end <= len(draft)
                or not isinstance(text, str) or source_id(draft, start, end) != entry.get("source_id")):
            raise ValueError("Invalid source binding")
        reconstructed.extend((draft[cursor:start], text))
        cursor = end
        edits.append(dict(start=start, end=end, text=text, weakness=entry.get("weakness", 1),
                          gain=entry.get("gain", 1), risk=entry.get("risk", 0),
                          source_id=entry["source_id"]))
    reconstructed.append(draft[cursor:])
    if "".join(reconstructed) != message["text"]:
        raise ValueError("Applied edits do not reproduce the scene")
    if edit_policy == "revision":
        old, new = len(_WORD.findall(draft)), len(_WORD.findall(message["text"]))
        if not .75 * old <= new <= min(2500, 1.30 * old):
            raise ValueError("Invalid combined revision length")
    if edit_policy in ("legacy", "revision"):
        check = select_edits(draft, edits, policy=edit_policy)
        if check["rewritten_text"] != message["text"] or check["edit_stats"]["accepted"] != accepted:
            raise ValueError("Applied edits do not reproduce a valid scene")
    else:
        if edit_policy != "semantic":
            raise ValueError("Unknown edit policy")
        if any(" ".join(draft[e["start"]:e["end"]].split()) == " ".join(e["text"].split()) for e in edits):
            raise ValueError("Identical accepted edit")
        old, new = len(_WORD.findall(draft)), len(_WORD.findall(message["text"]))
        if not .75 * old <= new <= min(2500, 1.30 * old):
            raise ValueError("Applied edits exceed scene length")
    return [{"start": e["start"], "end": e["end"], "replacement_length": len(e["text"]),
             "component": e.get("component") if e.get("component") in ("left", "right") else None}
            for e in applied]


def _digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def _provider_matches(text, responses):
    """Prove exact matches with host-returned strings or complete tagged blocks."""
    from sandbox.edit_policy import tagged_blocks

    matches = []
    for index, response in enumerate(responses, 1):
        if not isinstance(response, str):
            continue
        if response.strip() == text.strip():
            matches.append(index)
            continue
        targets = {key: key for key in re.findall(r"\[(P\d+)\]", response)}
        if any(body == text.strip() for _, body in tagged_blocks(response, targets)):
            matches.append(index)
    return matches


def _audit_alternatives(draft, message, responses, *, diagnostic_text=False):
    """Validate candidate-reported alternatives against source and accepted output.

    Rejected proposals are evidence supplied by the candidate. The host can
    establish source binding and exact provider-response matches, but cannot
    infer that the candidate tried an unreported method.
    """
    from sandbox.edit_policy import source_id, _semantic_flags, _quote_spans, _windows, _FIRST_PERSON, _QUOTE

    raw = message.get("alternatives")
    available = isinstance(raw, list)
    raw = raw if available else []
    applied = message.get("applied") or []
    accepted = {(e["start"], e["end"], e["text"]) for e in applied}
    records = []
    invalid = 0
    remaining = MAX_TRACE_CHARS
    quote_spans = _quote_spans(draft)
    first_person = _FIRST_PERSON.search(_QUOTE.sub(" ", draft))
    existing_windows = _windows(draft)
    warnings = Counter()
    seen_accepted = set()
    reasons = {"story", "voice", "empty", "cosmetic", "dialogue", "quantity", "polarity",
               "modality", "logic", "low_gain", "overlap", "scene_length", "alignment", "duplicate"}
    # All applied edits are checked first, even if a candidate omits the trace.
    # Match their reported alternatives so the same edit is not counted twice.
    candidates = list(applied)
    candidates.extend(e for e in raw if not isinstance(e, dict) or e.get("status") != "accepted")
    for index, entry in enumerate(candidates[:MAX_ALTERNATIVES], 1):
        if not isinstance(entry, dict):
            invalid += 1
            continue
        start, end, text = entry.get("start"), entry.get("end"), entry.get("text")
        if (type(start) is not int or type(end) is not int or not 0 <= start < end <= len(draft)
                or not isinstance(text, str)
                or len(text) > min(MAX_ALTERNATIVE_CHARS, remaining)
                or entry.get("source_id") != source_id(draft, start, end)):
            invalid += 1
            continue
        key = start, end, text
        selected = index <= len(applied) and key in accepted
        if selected and key in seen_accepted:
            invalid += 1
            continue
        if not selected and entry.get("reason") not in reasons:
            invalid += 1
            continue
        if selected:
            seen_accepted.add(key)
        remaining -= len(text)
        original = draft[start:end]
        flags = _semantic_flags(original, text)
        if any(left < start < right or left < end < right for left, right in quote_spans):
            flags.append("dialogue")
        if (_windows(text) - _windows(original)) & existing_windows:
            flags.append("duplicate")
        if not first_person and _FIRST_PERSON.search(_QUOTE.sub(" ", text)):
            flags.append("voice")
        flags = sorted(set(flags))
        if selected:
            warnings.update(flags)
        provider_matches = _provider_matches(text, responses)
        origin = entry.get("origin")
        origin = origin if origin in ("writer", "offline", "fallback") else None
        score_inputs = {k: entry.get(k) for k in ("weakness", "gain", "risk")
                        if type(entry.get(k)) in (int, float) and 0 <= entry[k] <= 1}
        conflict = entry.get("conflict") if entry.get("conflict") in ("story", "voice") else None
        record = {
            "id": f"{start}:{end}:{_digest(text)}:{index}",
            "start": start, "end": end, "source_id": source_id(draft, start, end),
            "replacement_sha256": _digest(text), "replacement_length": len(text),
            "status": "accepted" if selected else "rejected", "reason": None if selected else entry["reason"],
            "reported_origin": origin, "provider_matches": provider_matches,
            "origin": ("offline" if not responses else "matches_writer" if provider_matches else "unresolved"),
            "component": entry.get("component") if entry.get("component") in ("left", "right") else None,
            "flags": flags, "selection_scores": score_inputs, "reported_conflict": conflict,
        }
        if diagnostic_text:
            record["replacement"] = text
        records.append(record)
    return {
        "trace_available": available,
        "reported_count": len(raw) if available else None,
        "invalid_records": invalid,
        "omitted_count": max(0, (message.get("edit_stats") or {}).get("generated", 0) - len(records)),
        "alternatives": records,
    }, dict(warnings)


def execute_candidate(candidate, scene_input, *, budget, complete, require_edits=False, verify_splices=False,
                      edit_policy="semantic", diagnostic_text=False):
    """Run a worker with no network or corpus mounts. Meter model calls in the parent."""
    if type(budget) is not int or not 0 <= budget <= MAX_LLM_CALLS:
        raise ValueError("Candidate budget must be an integer from zero to two")
    revision = edit_policy == "revision"
    if revision:
        from scripts.story_contract import projection
        if projection(scene_input) != scene_input or not verify_splices or not require_edits:
            raise ValueError("Invalid revision projection or splice policy")
    calls = 0
    exceeded = False
    error = ""
    failure_kind = None
    text = ""
    diagnostics = {}
    response_texts = []
    model_trace = []
    started = time.monotonic()
    provider_wall = 0.0
    child_usage = None
    with subprocess.Popen(_worker_command(candidate), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL, env={}, bufsize=0) as proc:
        os.set_blocking(proc.stdin.fileno(), False)

        def local_remaining():
            return MAX_LOCAL_SECONDS - (time.monotonic() - started - provider_wall)

        def reap(timeout=None):
            """Collect this child's actual CPU time without counting other workers."""
            nonlocal child_usage
            deadline = None if timeout is None else time.monotonic() + timeout
            while proc.returncode is None:
                pid, status, usage = os.wait4(proc.pid, 0 if deadline is None else os.WNOHANG)
                if pid:
                    proc.returncode = os.waitstatus_to_exitcode(status)
                    child_usage = usage
                    break
                if time.monotonic() >= deadline:
                    raise subprocess.TimeoutExpired(proc.args, timeout)
                time.sleep(.005)
            return proc.returncode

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
            send({"scene": scene_input, "budget": budget, "revision": revision})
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
                        if require_edits or verify_splices:
                            diagnostics["edit_stats"] = _edit_stats(message.get("edit_stats"))
                        if verify_splices:
                            diagnostics["spans"] = _verify_splices(
                                scene_input["ai_draft"], message, diagnostics["edit_stats"]["accepted"],
                                edit_policy=edit_policy)
                            attribution, warnings = _audit_alternatives(
                                scene_input["ai_draft"], message, response_texts,
                                diagnostic_text=diagnostic_text)
                            diagnostics["attribution"] = attribution
                            diagnostics["editor_warnings"] = warnings
                        proc.stdin.close()
                        if reap(timeout=min(remaining, 3)) != 0:
                            raise ValueError("Candidate worker exited unsuccessfully")
                        break
                    if message.get("op") != "model" or not all(isinstance(message.get(k), str)
                                                                for k in ("prompt", "system")):
                        raise ValueError("Invalid candidate protocol message")
                    options = {}
                    if "temperature" in message:
                        options["temperature"] = validate_temperature(message["temperature"])
                    if "response_format" in message:
                        if message["response_format"] not in ("plain", "tagged", "structured"):
                            raise ValueError("Invalid candidate response format")
                        options["response_format"] = message["response_format"]
                    if "target_words" in message:
                        count = message["target_words"]
                        if type(count) is not int or not 1 <= count <= 10_000:
                            raise ValueError("Invalid candidate target word count")
                        options["target_words"] = count
                    if "source_span" in message:
                        span = message["source_span"]
                        if (not isinstance(span, list) or len(span) != 2
                                or any(type(n) is not int for n in span)
                                or not 0 <= span[0] < span[1] <= len(scene_input["ai_draft"])):
                            raise ValueError("Invalid source-bound writer request")
                        options["source_span"] = span
                    if calls >= budget:
                        exceeded = True
                        raise ValueError("Candidate exceeded its branch model call budget")
                    calls += 1
                    call_trace = {"index": calls,
                                  "prompt_sha256": _digest(message["system"] + "\0" + message["prompt"]),
                                  "status": "failed", **options}
                    model_trace.append(call_trace)
                    response_texts.append(None)
                    start_call = time.monotonic()
                    try:
                        response = complete(message["prompt"], message["system"], calls, **options)
                    except WriterTransportError as exc:
                        failure_kind = exc.kind
                        call_trace.update(failure_kind=exc.kind, provider_invoked=exc.provider_invoked)
                        raise
                    except ProposerError as exc:
                        failure_kind = "provider_error"
                        call_trace.update(failure_kind=failure_kind, provider_invoked=True)
                        raise ValueError("Local writer request failed") from exc
                    finally:
                        provider_wall += time.monotonic() - start_call
                        call_trace["wall_seconds"] = time.monotonic() - start_call
                    if not isinstance(response, str) or len(response.encode()) > MAX_FRAME:
                        raise ValueError("Invalid or oversized writer response")
                    response_texts[-1] = response
                    call_trace.update(status="returned", response_sha256=_digest(response),
                                      response_length=len(response))
                    if diagnostic_text and len(response) <= 64_000:
                        call_trace["response"] = response
                    send({"calls": calls, "text": response})
        except (ValueError, TypeError, AttributeError, OSError, subprocess.TimeoutExpired) as exc:
            error = str(exc)
        finally:
            if proc.returncode is None:
                # Popen.poll/kill internally use waitpid, losing wait4 accounting.
                try:
                    os.kill(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                reap()
    if require_edits or verify_splices or diagnostic_text:
        diagnostics.setdefault("attribution", {})["calls"] = model_trace
        diagnostics["attribution"]["source_sha256"] = _digest(scene_input["ai_draft"])
        diagnostics["attribution"]["output_sha256"] = _digest(text) if not error else None
    local_wall = max(0.0, time.monotonic() - started - provider_wall)
    return {**diagnostics, "rewritten_text": text if not error else "", "llm_calls": calls,
            "local_cpu_seconds": (child_usage.ru_utime + child_usage.ru_stime
                                  if child_usage is not None else local_wall),
            "local_wall_seconds": local_wall,
            "local_peak_rss_kib": child_usage.ru_maxrss if child_usage is not None else None,
            "local_cpu_measured": child_usage is not None,
            "provider_wall_seconds": provider_wall, "budget_exceeded": exceeded, "runtime_error": error,
            "runtime_failure_kind": failure_kind or ("candidate_protocol" if error else None)}
