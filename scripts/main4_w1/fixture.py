"""Genuine CLI framing exercise inside an empty network namespace. No remote path."""

import contextlib
import json
import os
import signal
import subprocess
import time
from pathlib import Path

from scripts.main4_e2a import route, writing
from scripts.main4_e2a.common import require
from scripts.main4_e2a.transport import user_turn


@contextlib.contextmanager
def client(extra=()):
    launch = route.command(connected=False)
    i = launch.index(route.BINARY, launch.index("--chdir"))
    child = Path(__file__).with_name("local_frames.py")
    cmd = launch[:i] + [
        "--ro-bind",
        str(child),
        "/opt/frames.py",
        "/usr/bin/python3",
        "-I",
        "-B",
        "/opt/frames.py",
        *launch[i:],
        *extra,
    ]
    require(
        "--unshare-all" in cmd
        and "--share-net" not in cmd
        and not any("auth.json" in c for c in cmd),
        "Network or login in local fixture",
    )
    proc = subprocess.Popen(
        cmd,
        cwd="/tmp",
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=route.ENV,
        start_new_session=True,
        bufsize=0,
    )
    out = []
    try:
        yield route.Session(proc, time.monotonic() + 16), out
    finally:
        with contextlib.suppress(OSError):
            proc.stdin.close()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=3)
        for line in proc.stderr.read().decode().splitlines():
            if line.startswith("{"):
                out.append(json.loads(line))
        for f in (proc.stdout, proc.stderr):
            f.close()


def examine(extra=()):
    events = []
    with client(extra) as (s, local):

        def on_event(m, p):
            rec = {"event": m}
            if m in ("warning", "error", "configWarning"):
                rec["detail"] = str(
                    p.get("message") or p.get("summary") or p.get("error", {}).get("message")
                )[:320]
            if m.startswith("item/") and "item" in p:
                rec["kind"] = p["item"]["type"]
            events.append(rec)

        s.on_event = on_event
        require(s.initialize(), "Client version")
        s.ask("config/read", {"cwd": route.CWD, "excludeOrigins": True})
        tid = route.validate_start(s.ask("thread/start", route.start_options()))
        s.ask("config/read", {"cwd": route.CWD, "excludeOrigins": True})
        # A protocol token, never real source data or a writing assignment.
        dummy = {"prompt": "transport-fixture", "schema": writing.FORM}
        s.ask("turn/start", user_turn(tid, dummy))
        while not any(x["event"] in ("turn/completed", "error") for x in events):
            s.event(s.receive())
    return {"events": events, "offline": local}


if __name__ == "__main__":
    for args in (
        (),
        ("--disable", "code_mode_host"),
        ("--disable", "code_mode_host", "--disable", "shell_tool"),
    ):
        print(json.dumps({"extra": args, "trace": examine(args)}), flush=True)
