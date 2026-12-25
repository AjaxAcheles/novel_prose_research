"""Host-side Ollama inference for the isolated prose rewrite bridge."""
from __future__ import annotations

import hashlib
from collections import Counter
import json
import math
import os
import random
import re
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from harness2.core.proposer import ProposerError
from scripts.prose_common import write_json

OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_MODEL = (
    'ollama/Tohur/natsumura-storytelling-rp-llama-3.1:8b-Q4_K_M,'
    'ollama/R4C3R/mistral-7b-instruct-v0.3-heretic:q4_k_m,'
    'ollama/huihui_ai/dolphin3-abliterated:8b-llama3.1-q4_K_M'
)
PLAIN_END = "[END_REWRITE]"


class WriterRequestError(ProposerError):
    def __init__(self, kind, message, *, status=None, errno=None):
        super().__init__(message)
        self.kind, self.status, self.errno = kind, status, errno


class WriterTransportError(ValueError):
    """A classified request/response failure without manuscript or provider text."""

    def __init__(self, kind, message, *, provider_invoked):
        super().__init__(message)
        self.kind = kind
        self.provider_invoked = provider_invoked


def _save_audit(path, record, *, capture_text=False):
    if capture_text:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(record, stream, ensure_ascii=False)
    else:
        write_json(path, record)


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        raise WriterRequestError("redirect", "Ollama redirects are prohibited")


def _request(path, payload=None, *, timeout):
    if OLLAMA_URL != "http://127.0.0.1:11434" or path not in ("/api/chat", "/api/tags"):
        raise WriterRequestError("endpoint", "Local Ollama endpoint required")
    data = None if payload is None else json.dumps(payload).encode()
    request = Request(OLLAMA_URL + path, data=data, headers={"Content-Type": "application/json"})
    try:
        # The rewrite bridge communicates only with the local, uncredentialed server.
        with build_opener(ProxyHandler({}), _NoRedirect()).open(request, timeout=timeout) as response:
            result = json.load(response)
    except HTTPError as exc:
        raise WriterRequestError("http_error", f"Local Ollama HTTP {exc.code}", status=exc.code) from exc
    except (URLError, OSError) as exc:
        reason = exc.reason if isinstance(exc, URLError) else exc
        kind = "timeout" if isinstance(reason, TimeoutError) else "connection_error"
        errno = getattr(reason, "errno", None)
        raise WriterRequestError(kind, f"Local Ollama {kind} ({type(reason).__name__}, errno={errno})",
                                 errno=errno) from exc
    except ValueError as exc:
        raise WriterRequestError("invalid_json", "Local Ollama returned invalid JSON") from exc
    if not isinstance(result, dict) or result.get("error"):
        raise WriterRequestError("provider_reply_error", "Local Ollama returned an error")
    return result


def model_name(model):
    channel, _, name = model.partition("/")
    if channel != "ollama" or not name.strip():
        raise ValueError("Novel-prose rewriting requires ollama/<local-model>")
    return name


def model_names(pool):
    names = [model_name(model.strip()) for model in pool.split(",")]
    if len(set(names)) != len(names):
        raise ValueError("Ollama rewrite model pool contains duplicates")
    return names


def select_model(pool, scene_id):
    """Randomized but stable per scene across candidates, retries and judging comparisons."""
    names = model_names(pool)
    seed = hashlib.sha256((pool + "\0" + scene_id).encode()).digest()
    return "ollama/" + random.Random(seed).choice(names)


def check_model(pool):
    names = model_names(pool)
    models = _request("/api/tags", timeout=10).get("models", [])
    available = {str(item.get(key, "")).casefold() for item in models for key in ("name", "model")}
    missing = [name for name in names if name.casefold() not in available]
    if missing:
        raise ProposerError(f"Ollama models unavailable locally: {', '.join(missing)}")
    return {name: next((item.get("digest") for item in models
                        if name.casefold() in {str(item.get(k, "")).casefold() for k in ("model", "name")}),
                       None) for name in names}


def model_digests(pool):
    """Resolve installed model artifacts for a reproducible run identity."""
    digests = check_model(pool)
    missing = [name for name, digest in digests.items()
               if not isinstance(digest, str)
               or not re.fullmatch(r"(?:sha256:)?[a-fA-F0-9]{64}", digest)]
    if missing:
        raise ProposerError(f"Ollama model digest unavailable: {', '.join(missing)}")
    return {"ollama/" + name: digest.removeprefix("sha256:").lower() for name, digest in digests.items()}


def _structured_blocks(answer, targets, *, truncated):
    """Recover only complete, uniquely keyed strings. Never infer IDs from position."""
    decoder = json.JSONDecoder()
    data = answer.lstrip()
    if not data.startswith("{"):
        return []
    data = data[1:].lstrip()
    pairs = []
    seen = Counter()
    while data and not data.startswith("}"):
        try:
            key, end = decoder.raw_decode(data)
            if not isinstance(key, str):
                return []
            seen[key] += 1
            data = data[end:].lstrip()
            if not data.startswith(":"):
                return []
            data = data[1:].lstrip()
            value, end = decoder.raw_decode(data)
            data = data[end:].lstrip()
        except ValueError:
            if not truncated:
                return []
            break
        if key in targets and isinstance(value, str) and value.strip() and not re.search(r"[\[\]]", value):
            pairs.append((key, value.strip()))
        if data.startswith(","):
            data = data[1:].lstrip()
        else:
            break
    if not truncated and data.strip() != "}":
        return []
    return [(key, value) for key, value in pairs if seen[key] == 1]


def generation_limits(name, prompt, system, *, draft_words=None, target_words=None):
    """Reserve enough output for a complete editable unit within a bounded context.

    Token estimates are conservative approximations. Actual usage and finish reason
    are measured by Ollama. A caller can reduce the target before issuing a request.
    """
    for count in (draft_words, target_words):
        if count is not None and (type(count) is not int or not 1 <= count <= 10_000):
            raise ValueError("Invalid bounded rewrite word count")
    tagged_targets = re.findall(r"\[(P\d+)\](.*?)\[/\1\]", prompt, re.S)
    estimate = sum(len(body.split()) for _, body in tagged_targets) if tagged_targets else (draft_words or len(prompt.split()))
    estimate = target_words or estimate
    if not estimate:
        raise ValueError("An editable unit must be nonempty")
    output = min(6144, max(256, math.ceil(min(2500, estimate * 1.30) * 1.9 + 128)))
    input_tokens = math.ceil((len(prompt) + len(system)) / 3.0) + 256
    max_context = 8192 if name.casefold().startswith(("gemma4:", "qwen3:30b-a3b")) else 16384
    for context in (4096, 8192, 16384):
        if context <= max_context and context >= input_tokens + output:
            # A bounded request can still need extra tokens for unusual diction,
            # dialogue and the transport terminator. Use spare capacity in the
            # selected context rather than requiring another writer call.
            headroom = min(6144, max(512, math.ceil(output * 1.30)))
            return context, min(context - input_tokens, headroom)
    raise WriterTransportError("context_overflow", "Requested rewrite exceeds bounded model context",
                               provider_invoked=False)


MAX_STRUCTURED_TARGETS = 16


def validate_request(prompt, *, response_format=None, tagged=False, structured=False):
    """Validate target IDs without invoking a writer."""
    if response_format not in (None, "plain", "tagged", "structured"):
        raise ValueError("Unknown writer response format")
    if response_format is not None:
        tagged = response_format in ("tagged", "structured")
        structured = response_format == "structured"
    targets = {key: key for key in re.findall(r"\[(P\d+)\]", prompt)} if tagged else {}
    if structured and len(targets) > MAX_STRUCTURED_TARGETS:
        raise ValueError("Too many tagged passages for a bounded rewrite (maximum 16); group beats or use plain response")
    if response_format in ("tagged", "structured") and not targets:
        raise ValueError("Tagged response requires explicit source IDs")
    return tagged, structured, targets


def validate_temperature(temperature):
    if type(temperature) not in (float, int) or not 0 <= temperature <= 1.5:
        raise ValueError("Invalid writer temperature")
    return temperature


def complete(model, prompt, *, system="", audit: Path, timeout=900, seed=None, num_predict=4096,
             stop=(), tagged=False, structured=False, response_format=None, draft_words=None,
             target_words=None, model_digest=None, capture_text=False, temperature=.4, before_send=None, json_schema=None):
    name = model_name(model)
    if capture_text and (not audit.parent.is_dir() or audit.parent.stat().st_mode & 0o077):
        raise WriterTransportError("audit_directory", "Raw writer trace requires a private audit directory",
                                   provider_invoked=False)
    tagged, structured, targets = validate_request(prompt, response_format=response_format,
                                                   tagged=tagged, structured=structured)
    schema = {"format":json_schema} if json_schema else {}
    if structured and targets:
        schema["format"] = {"type": "object", "properties": {k: {"type": "string"} for k in targets},
                            "required": list(targets), "additionalProperties": False}
        prompt += ("\nTransport format: return one JSON object with keys " + ", ".join(targets) +
                   ". Each value is the complete corresponding passage, without tags or explanation. "
                   "Use the original passage if abstaining. The host adds the tags.")
    if response_format == "plain":
        # An explicit terminator gives open-ended storytelling checkpoints a
        # stopping condition beyond the next EOS token. It is never prose.
        if target_words is not None:
            prompt += (f"\nThe requested answer should be approximately {target_words} words. "
                       "Respect the task's length and completeness requirements.")
        prompt += ("\nReturn the complete requested answer, without a preamble or continuation. "
                   f"Immediately after the last part write {PLAIN_END} on its own line.")
        stop = [*stop, PLAIN_END]
    messages = ([{"role": "system", "content": system}] if system else []) + [
        {"role": "user", "content": prompt},
    ]
    if num_predict is None:
        try:
            context, num_predict = generation_limits(name, prompt, system, draft_words=draft_words,
                                                      target_words=target_words)
        except WriterTransportError as exc:
            _save_audit(audit, {"channel": "ollama", "model": name, "model_digest": model_digest,
                                "failure_kind": exc.kind, "provider_invoked": False,
                                "prompt_chars": len(prompt) + len(system), "target_words": target_words},
                        capture_text=capture_text)
            raise
    else:
        context = 8192 if name.startswith("gemma4:") or name == "qwen3:30b-a3b-instruct-2507-q4_K_M" else 16384
    if type(num_predict) is not int or not 1 <= num_predict <= context:
        raise ValueError("Invalid writer output limit")
    options = {"num_ctx": context, "num_predict": num_predict, "temperature": validate_temperature(temperature)}
    if seed is not None:
        options["seed"] = seed
    if stop:
        options["stop"] = list(stop)
    if name.casefold().startswith("r4c3r/mistral-7b-instruct-v0.3-heretic:"):
        # This registry build declares a ChatML template but omits stop parameters.
        options["stop"] = [*options.get("stop", []), "<|im_start|>", "<|im_end|>", "[INST]", "[/INST]", "</s>"]
    started = time.monotonic()
    if before_send is not None:
        before_send()
    try:
        result = _request("/api/chat", {"model": name, "messages": messages, "stream": False, **schema,
                                       "keep_alive": "5m", "options": options,
                                       **({"think": False} if name.casefold().startswith(("qwen3.5:", "gemma4:")) else {})}, timeout=timeout)
    except ProposerError as exc:
        _save_audit(audit, {"channel": "ollama", "model": name, "model_digest": model_digest,
                            "failure_kind": "provider_error", "provider_invoked": True,
                            "generation_options": options, "error_detail": str(exc) if isinstance(exc, WriterRequestError) else "Local writer request failed",
                            "error_kind": getattr(exc, "kind", "unknown"), "http_status": getattr(exc, "status", None),
                            "errno": getattr(exc, "errno", None), "elapsed_seconds": time.monotonic() - started},
                    capture_text=capture_text)
        raise WriterTransportError("provider_error", str(exc) if isinstance(exc, WriterRequestError) else "Local writer request failed",
                                   provider_invoked=True) from exc
    if before_send is not None:
        error = None
        if result.get("model") != name:
            error = "model_mismatch"
        elif result.get("done") is not True or result.get("done_reason") not in ("stop", "length"):
            error = "invalid_completion"
        elif not isinstance(result.get("message"), dict):
            error = "invalid_message"
        elif result["message"].get("thinking") or re.search(
                r"</?think>", str(result["message"].get("content", "")), re.I):
            error = "unexpected_reasoning"
        if error:
            _save_audit(audit, dict(channel="ollama", model=name, model_digest=model_digest,
                                    failure_kind=error, provider_invoked=True, generation_options=options))
            raise WriterTransportError(error, "Invalid local completion", provider_invoked=True)
    message = result.get("message") or {}
    answer = message.get("content")
    diagnostics = {"response_format": "structured" if schema else "tagged" if tagged else "plain",
                   "prompt_sha256": hashlib.sha256((system + "\0" + prompt).encode()).hexdigest(),
                   "generation_options": options,
                   "response_sha256": hashlib.sha256(answer.encode()).hexdigest() if isinstance(answer, str) else None,
                   "truncated": result.get("done_reason") == "length"}
    parsed_response = answer
    # Ollama normally removes the matched stop sequence. Strip only an exact
    # terminal marker if a provider returns it verbatim.
    if response_format == "plain" and isinstance(answer, str) and answer.rstrip().endswith(PLAIN_END):
        parsed_response = answer.rstrip()[:-len(PLAIN_END)].rstrip()
    if tagged and isinstance(answer, str):
        from sandbox.edit_policy import tagged_blocks
        complete_blocks = (_structured_blocks(answer, targets, truncated=result.get("done_reason") == "length")
                           if schema else list(tagged_blocks(answer, targets)))
        diagnostics.update(requested_blocks=len(targets), valid_blocks=len(complete_blocks),
                           block_digests=[{"id": key, "sha256": hashlib.sha256(body.encode()).hexdigest()}
                                          for key, body in complete_blocks])
        parsed_response = "\n".join(f"[{key}]{body}[/{key}]" for key, body in complete_blocks)
    diagnostics["parsed_sha256"] = (hashlib.sha256(parsed_response.encode()).hexdigest()
                                    if isinstance(parsed_response, str) else None)
    # Store timings and token counts without the prompt, reasoning transcript or response text.
    record = {"channel": "ollama", "model": name, "model_digest": model_digest, **diagnostics, **{
        key: result.get(key) for key in ("total_duration", "load_duration", "prompt_eval_count",
                                        "prompt_eval_duration", "eval_count", "eval_duration", "done_reason")
    }}
    record["provider_invoked"] = True
    if not isinstance(parsed_response, str) or not parsed_response.strip():
        record["failure_kind"] = "empty_response" if not tagged else "no_valid_blocks"
    if result.get("done_reason") == "length":
        record["failure_kind"] = "truncated_response" if not tagged else "truncated_blocks"
    if capture_text:
        # Only a private pilot directory may retain bounded raw output. Ordinary
        # shared run audits must not acquire extra manuscript text.
        if isinstance(answer, str) and len(answer) <= 64_000:
            record["raw_response"] = answer
        if isinstance(parsed_response, str) and len(parsed_response) <= 64_000:
            record["parsed_response"] = parsed_response
    _save_audit(audit, record, capture_text=capture_text)
    if tagged and isinstance(answer, str):
        # Keep only fully closed blocks. Reject ambiguous IDs even on truncation.
        return parsed_response
    if not isinstance(parsed_response, str) or not parsed_response.strip() or result.get("done_reason") == "length":
        raise WriterTransportError(record["failure_kind"], "Ollama returned an empty or truncated rewrite",
                                   provider_invoked=True)
    return parsed_response
