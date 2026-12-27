"""Exercise the real transport parser and exact packet at a static loopback test endpoint."""

import time

from scripts.main4_w1 import fixture, wire
from scripts.main4_w1 import registry as g


def trial(reg, n):
    packet = reg.fetch(n)
    t = wire.Timeline()
    proof = {}
    with fixture.client(wire.EXTRA) as (base, frames):
        session = wire.RPC(base.proc, time.monotonic() + 20, t, lambda: False)
        try:
            wire.barrier(session, online=False)
            returned = wire.transact(session, packet, proof)
        except Exception:
            print("Local test events", t.state())
            raise
    result = reg.render(n, returned["raw"])
    g.require(result["action"] == "keep" and t.ack and len(t.notices) <= 1, "Failed local fixture")
    g.require(
        frames[0] == {"loopback_only": True, "login": False, "fixture": "constant_empty"},
        "No isolation",
    )
    submitted = [f for f in frames[1:] if f.get("generate")]
    g.require(
        len(submitted) == 1
        and all(
            not f["tools"] and f["instructions"] == 0 and not f["input_roles"]
            for f in frames[1:]
            if not f["generate"]
        ),
        "Unexpected request",
    )
    sent = submitted[0]
    expected = {
        "model": "gpt-6.2-sol",
        "effort": "medium",
        "tools": [],
        "instructions": 0,
        "input_roles": ["user"],
        "prompt_digests": [g.sha(packet["prompt"])],
        "schema": g.digest(packet["schema"]),
    }
    g.require(all(sent[k] == v for k, v in expected.items()), "Model-visible content differs")
    return {
        "position": n,
        "packet": g.digest(packet),
        "settings_checks": t.filters,
        "fixture_only": True,
        "traffic": frames,
        "events": t.state(),
        "outcome": "mechanical_round_trip",
        "external_service_calls": 0,
    }


if __name__ == "__main__":
    reg = g.Registry()
    for index in [1, 8]:
        x = trial(reg, index)
        print("verified", index, x["events"]["events"], x["events"]["notices"], flush=True)
        g.store(f"checks/isolated-fixture-{index}.json", x)
