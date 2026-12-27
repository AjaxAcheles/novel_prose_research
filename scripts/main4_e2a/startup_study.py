"""Unauthenticated offline startup timing. No role, prompt, provider or turn is permitted."""

import re
import select
import time
from unittest.mock import patch

from scripts.main4_e2a import route as r
from scripts.main4_e2a.common import HERE, require, sha, write

OPERATIONS = ("initialize", "initialized", "config/read", "thread/start", "thread/read")


def indicator(payload):
    """No login, workspace or request text is mounted. Keep diagnostics about public options only."""
    text = payload.get("message") or payload.get("summary") or ""
    known = [
        word
        for word in (
            "multi_agent",
            "deprecated",
            "ignored",
            "isolated",
            "memory",
            "feature",
            "config",
            "shell",
            "tools",
            "workspace",
            "experimental",
            "missing",
            "unknown",
            "metadata",
            "access",
            "model",
            "quota",
            "account",
            "capability",
            "unavailable",
            "instructions",
            "unsafe",
            "permissions",
            "approval",
            "mode",
            "network",
            "directory",
            "git",
            "reasoning",
            "sandbox",
        )
        if word in text.lower()
    ]
    # Limited text of offline, unauthenticated setup notices is useful for attribution.
    excerpt = re.sub(r"(?<!\w)/[^\s]+", "[local path]", text[:350])
    if r.iso.redact(excerpt) != excerpt or "@" in excerpt:
        excerpt = None
    return {"keywords": known, "digest": sha(text), "local_diagnostic": excerpt}


def run(label, remove=()):
    require((HERE / "STOP").is_file(), "Only after live close")
    flags = tuple(k for k in r.DISABLE if k not in remove)
    with patch.object(r, "DISABLE", flags):
        dry = r.command(connected=False)
        require(
            "--share-net" not in dry
            and "--unshare-all" in dry
            and not any("auth.json" in a for a in dry),
            "Expected no network or login",
        )
        with r.startup(connected=False, seconds=15) as s:
            sent = []
            events = []
            phase = "startup"
            reference = time.monotonic()
            transport = s.send

            def approved(obj):
                require(
                    obj.get("method") in OPERATIONS and "input" not in obj.get("params", {}),
                    "No research messages",
                )
                sent.append(obj["method"])
                transport(obj)

            s.send = approved

            def trace(m, p):
                require(not m.startswith(("turn/", "item/")), "Unexpected model event")
                entry = {
                    "type": m,
                    "phase": phase,
                    "ms": round((time.monotonic() - reference) * 1000, 3),
                }
                if m in ("warning", "configWarning", "guardianWarning"):
                    entry.update(indicator(p))
                events.append(entry)

            s.on_event = trace
            require(s.initialize(), "Different version")
            s.ask("config/read", {"cwd": r.CWD, "excludeOrigins": True})
            data = s.ask("thread/start", r.start_options())
            r.validate_start(data)
            reference = time.monotonic()
            phase = "post_response"
            # Synchronize locally before awaiting any new work. In the live run,
            # the first operation after the start response was a role dispatch.
            s.ask("config/read", {"cwd": r.CWD, "excludeOrigins": True})
            phase = "after_barrier"
            end = time.monotonic() + 1.25
            while time.monotonic() < end and (
                b"\n" in s.buffer
                or select.select([s.proc.stdout], [], [], max(0, end - time.monotonic()))[0]
            ):
                s.event(s.receive())
            return {
                "condition": label,
                "removed": list(remove),
                "sent": sent,
                "events": events,
                "no_turn": True,
                "network": False,
                "login": False,
                "tools_disabled_by_isolation": data["isolatedDynamicTools"],
            }


def collect():
    rows = []
    for label, omit in (
        ("frozen", ()),
        ("without_deprecated", ("multi_agent",)),
        ("frozen_repeat", ()),
    ):
        row = run(label, omit)
        rows.append(row)
        print(row, flush=True)
    write("checks/startup-diagnostic.json", rows)


if __name__ == "__main__":
    collect()
