"""Shared paths and data handling for novel-prose research."""
from __future__ import annotations

import json
import os
import re
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REFERENCES = ROOT / "references"
DATA = ROOT / "benchmark_data"
RUNS = ROOT / "runs"
SANDBOX = ROOT / "sandbox"
WORD = re.compile(r"[^\W_]+(?:[’'-][^\W_]+)*", re.UNICODE)


class InvalidModelReply(RuntimeError):
    """A subscription CLI returned an answer that failed its requested schema."""


def words(text: str) -> list[str]:
    return WORD.findall(text)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     prefix=".tmp-", delete=False) as handle:
        tmp = Path(handle.name)
        try:
            handle.write(text)
            handle.close()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def write_json(path: Path, value) -> None:
    write_atomic(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def json_reply(text: str) -> dict:
    text = re.sub(r"\A```(?:json)?\s*|\s*```\Z", "", text.strip())
    value = json.loads(text)
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    return value


def ask_json(proposer, prompt, label, validate):
    for attempt in range(1, 4):
        raw = proposer.call(prompt, None, f"{label}-json-{attempt}").text
        try:
            return validate(json_reply(raw))
        except (KeyError, TypeError, ValueError) as exc:
            problem = str(exc)
            prompt += "\nReturn only JSON conforming to the requested fields. Validation: " + problem
    raise InvalidModelReply(f"{label}: three replies failed their schema ({problem})")


def reference_path(relative: str) -> Path:
    result = (REFERENCES / relative).resolve()
    if not result.is_relative_to(REFERENCES.resolve()):
        raise ValueError(f"Reference path escapes the corpus: {relative!r}")
    return result


def proposer_for(model: str, *, audit: Path | None = None):
    from harness2.core.proposer import Proposer
    from harness2.core.spec import resolve_channel_model

    channel, sep, model_id = model.partition("/")
    if not sep or channel not in {"agy_cli", "codex_cli"}:
        raise ValueError("Use agy_cli/<model> or codex_cli/<model> (default selects the CLI default)")
    return Proposer(resolve_channel_model(channel, model_id), audit_dir=audit, attempts=1)
