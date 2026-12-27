"""Literal response frames on private loopback. No inference, credential, host network or data mount."""

import asyncio
import hashlib
import json
import os
import socket
import subprocess
import sys
from pathlib import Path

import websockets


def wire(x):
    return json.dumps(x, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def status(**fields):
    print(wire(fields), file=sys.stderr, flush=True)


async def handler(ws):
    async for line in ws:
        x = json.loads(line)
        inputs = x.get("input", [])
        parts = [
            z.get("text", "")
            for m in inputs
            if m.get("role") == "user"
            for z in m.get("content", [])
        ]
        fmt = x.get("text", {}).get("format", {})
        status(
            loopback_only=True,
            kind=x.get("type"),
            generate=x.get("generate", True),
            model=x.get("model"),
            effort=(x.get("reasoning") or {}).get("effort"),
            tools=[v.get("type", "") for v in x.get("tools", [])],
            instructions=len(x.get("instructions") or ""),
            input_roles=[v.get("role") for v in inputs],
            prompt_digests=[digest(t) for t in parts],
            schema=digest(wire(fmt.get("schema"))),
        )
        if x.get("generate") is False:
            await ws.send(
                wire(
                    {
                        "type": "response.completed",
                        "response": {"id": "resp_warm", "status": "completed", "output": []},
                    }
                )
            )
            continue
        # Exactly one local non-generating stub answer. No safety or taste decision.
        ticket = "transport-fixture"
        if len(parts) == 1 and parts[0].startswith("Work only from this fictional exercise."):
            ticket = json.loads(parts[0].splitlines()[-1])["ticket"]
        fixed = wire({"ticket": ticket, "paragraph": "000", "text": ""})
        message = {
            "type": "message",
            "role": "assistant",
            "id": "msg_w1_unit",
            "status": "completed",
            "content": [{"type": "output_text", "text": fixed, "annotations": []}],
        }
        events = [
            {
                "type": "response.created",
                "response": {
                    "id": "resp_local_fixture",
                    "status": "in_progress",
                    "object": "response",
                },
            },
            {
                "type": "response.output_item.added",
                "output_index": 0,
                "item": message | {"status": "in_progress", "content": []},
            },
            {
                "type": "response.output_text.delta",
                "item_id": "msg_w1_unit",
                "output_index": 0,
                "content_index": 0,
                "delta": fixed,
            },
            {"type": "response.output_item.done", "output_index": 0, "item": message},
            {
                "type": "response.completed",
                "response": {
                    "id": "resp_local_fixture",
                    "status": "completed",
                    "object": "response",
                    "output": [message],
                    "usage": {
                        "input_tokens": 12,
                        "input_tokens_details": {"cached_tokens": 0},
                        "output_tokens": 16,
                        "output_tokens_details": {"reasoning_tokens": 0},
                        "total_tokens": 28,
                    },
                },
            },
        ]
        for event in events:
            await ws.send(wire(event))


async def main():
    if (
        set(name for _, name in socket.if_nameindex()) != {"lo"}
        or Path("/auth/auth.json").exists()
        or os.getenv("CODEX_HOME") != "/auth"
    ):
        raise SystemExit(3)
    if sys.argv[1:3] != ["/opt/codex-bin/codex", "app-server"]:
        raise SystemExit(4)
    async with websockets.serve(handler, "127.0.0.1", 0) as server:
        endpoint = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}/v1"
        args = [*sys.argv[1:], "-c", "openai_base_url=" + wire(endpoint)]
        status(loopback_only=True, login=False, fixture="constant_empty")
        return await asyncio.to_thread(subprocess.call, args, stderr=subprocess.DEVNULL)


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
