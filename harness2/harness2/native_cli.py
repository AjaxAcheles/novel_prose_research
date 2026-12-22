# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0

"""Subprocess handling for the official subscription CLIs."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from datetime import datetime, timedelta
from pathlib import Path

_QUOTA = re.compile(
    r"usage[ _-]limit|rate[ _-]limit|too many requests|resource[_ ]exhausted|"
    r"(?:quota|5[ -]hour).{0,60}(?:exceed|reach|exhaust|limit)|"
    r"(?:exceed|reach|exhaust).{0,60}quota|\b(?:HTTP|status(?: code)?)\s*[:=]?\s*429\b",
    re.I,
)
_RESET = re.compile(
    r"(?:resets?(?:_at| time|\s+(?:at|on))?|(?:try again|retry) (?:at|on|after))"
    r"[\s\"':=]*(\d{4}-\d\d-\d\d[T ]\d\d:\d\d(?::\d\d(?:\.\d+)?)?"
    r"(?:Z|[+-]\d\d:?\d\d)?|\d{10}(?:\d{3})?\b|\d{1,2}:\d\d\s*[AP]M)",
    re.I,
)
_RETRY_SECONDS = re.compile(r"retry[-_ ]after[\s\"':=]+(\d+)\s*(?:seconds?\b|s\b|$)", re.I)
_RESET_DURATION = re.compile(
    r"(?:resets?(?:\s+(?:in|after))|(?:try again|retry) in)\s+"
    r"(?:(\d+)\s*h(?:ours?)?\s*)?(?:(\d+)\s*m(?:in(?:utes?)?)?\s*)?(?:(\d+)\s*s(?:ec(?:onds?)?)?)?",
    re.I,
)


def json_records(stdout: str):
    """Yield JSON objects from a JSON or JSONL CLI response."""
    try:
        payload = json.loads(stdout)
    except json.JSONDecodeError:
        pass
    else:
        if isinstance(payload, dict):
            yield payload
        return
    for line in stdout.splitlines():
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            yield payload


def cli_errors(result: subprocess.CompletedProcess) -> str:
    """Use error events and stderr, leaving assistant prose and tool output out."""
    records = list(json_records(result.stdout or ""))
    errors = [result.stderr or ""]
    for event in records:
        if event.get("type") in ("error", "turn.failed") or event.get("error"):
            errors.append(json.dumps(event, ensure_ascii=False))
        elif event.get("is_error") or str(event.get("status", "")).upper() not in ("", "SUCCESS"):
            errors.append(json.dumps(event, ensure_ascii=False))
    if not records:
        errors.append(result.stdout or "")
    return "\n".join(errors).strip()


def quota_delay(message: str, *, now: datetime, fallback: int) -> float | None:
    """Seconds until a reported reset, or a polling interval for an undated limit."""
    if not _QUOTA.search(message):
        return None
    for match in _RESET.finditer(message):
        value = match[1]
        try:
            if value.isdigit():
                epoch = int(value) / (1000 if len(value) == 13 else 1)
                wait = epoch - now.timestamp()
            elif len(value) < 10:
                clock = datetime.strptime(value.upper().replace(" ", ""), "%I:%M%p")
                reset = now.replace(hour=clock.hour, minute=clock.minute, second=0, microsecond=0)
                if reset < now:
                    reset += timedelta(days=1)
                wait = (reset - now).total_seconds()
            else:
                reset = datetime.fromisoformat(value.upper())
                wait = reset.timestamp() - now.timestamp()
        except (ValueError, OverflowError, OSError):
            continue
        if wait >= 0:
            return max(5, wait + 2)
    if retry := _RETRY_SECONDS.search(message):
        return max(5, int(retry[1]) + 2)
    if duration := _RESET_DURATION.search(message):
        hours, minutes, seconds = (int(value or 0) for value in duration.groups())
        if hours or minutes or seconds:
            return max(5, hours * 3600 + minutes * 60 + seconds + 2)
    return fallback


def with_quota_retry(run, *, cli: str, reset=None, successful=None):
    """Retry a quota failure after the reset, with capped polling when it is unknown."""
    interval = 60
    while True:
        result = run()
        if successful is not None and successful(result):
            return result
        delay = quota_delay(cli_errors(result), now=datetime.now().astimezone(), fallback=interval)
        if delay is None:
            return result
        print(f"[{cli}] Subscription quota reached. Retrying in {delay:.0f}s.", flush=True)
        time.sleep(delay)
        if reset is not None:
            reset()
        interval = min(interval * 2, 900)


def codex_subscription_args(model: str, *, reasoning_effort: str = "") -> list[str]:
    """Use the official provider and the cached ChatGPT login in the host Codex home."""
    args = [
        "--ignore-user-config", "--skip-git-repo-check", "--ephemeral", "--json",
        "--sandbox", "workspace-write", "-c", 'forced_login_method="chatgpt"',
        "-c", 'model_provider="openai"', "-c", 'approval_policy="never"',
    ]
    if model and model != "default":
        args += ["--model", model]
    reasoning_effort = os.environ.get("HARNESS2_CODEX_REASONING_EFFORT") or reasoning_effort
    if reasoning_effort:
        args += ["-c", f"model_reasoning_effort={json.dumps(reasoning_effort)}"]
    return args


def run_codex_rollout(cmd, *, cwd, env, timeout, stdout, stderr) -> int:
    """Give each quota retry a clean copy of the rollout workspace and its own timeout."""
    def run():
        try:
            return subprocess.run(
                cmd, cwd=cwd, env=env, stdin=subprocess.DEVNULL, timeout=timeout,
                capture_output=True, text=True, errors="replace",
            )
        except subprocess.TimeoutExpired as exc:
            output = (exc.stdout or b"").decode(errors="replace")
            errors = (exc.stderr or b"").decode(errors="replace")
            return subprocess.CompletedProcess(cmd, 124, output, errors)

    with tempfile.TemporaryDirectory(prefix="harness2-cx-seed-") as directory:
        seed = Path(directory) / "workspace"
        shutil.copytree(cwd, seed, symlinks=True)

        def reset():
            shutil.rmtree(cwd)
            shutil.copytree(seed, cwd, symlinks=True)

        result = with_quota_retry(
            run, cli="codex", reset=reset, successful=lambda result: result.returncode in (0, 124),
        )
    stdout.write(result.stdout)
    stderr.write(result.stderr)
    return result.returncode
