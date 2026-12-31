"""One local host replay and zero-authority prospective packet freeze."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from scripts.datasets.local_research.view import private
from scripts.main4.common import encode, require, sha
from scripts.main4_readers import benchmark, coverage, screen
from scripts.main4_readers.compile import restore
from scripts.research_split import ROOT, read_json
from scripts.research_split import sha as checksum


def freeze(folder, binding, output):
    private(folder)
    require(os.environ.get("HARNESS2_NO_DOTENV") == "1", "Disable dotenv")
    private(output)
    require(not list(output.iterdir()), "Fresh output required")
    pins = ROOT / "runs/rewrite-research/main4-general-readers-01/frozen.sha256"
    for entry in pins.read_text().splitlines():
        key, path = entry.split("  ", 1)
        require(checksum(ROOT / path) == key, "Scoring policy changed")
    index = restore(folder, binding)
    result, records = benchmark.run(index)
    host, jobs, stats = screen.proposal(index, records)
    # Freeze the scoring implementation and the zero-authority experimental decisions.
    policy = [
        Path(__file__).with_name(name) for name in ("screen.py", "evidence.py", "benchmark.py")
    ]
    host.update(
        rules={path.name: checksum(path) for path in [pins, *policy]},
        ceilings=dict(literary=48, writer=0, fidelity=0, research=0, repair=0),
    )
    stats["binding"] = sha(encode(host))
    require(
        screen.reconcile(host, [x["packet"] for x in jobs], [], stats["binding"])["decision"]
        == "incomplete",
        "No evidence cannot qualify",
    )
    # Only the single file inside each numbered directory could be supplied on a separate grant.
    # Check projected bytes on disk independently of database keys and local metadata.
    for i, j in enumerate(jobs):
        p = output / "packets" / str(i + 1)
        p.mkdir(parents=True)
        f = p / "input.json"
        f.write_text(encode(j["packet"]))
        require(
            checksum(f) == host["requests"][i] and read_json(f) == j["packet"], "Packet changed"
        )
    for name, q in [
        ("host", host),
        ("benchmark", result),
        ("screen", stats),
        ("coverage", coverage.trial(index)),
    ]:
        with (output / (name + ".json")).open("x") as f:
            f.write(encode(q) + "\n")
    require(sha(encode(read_json(output / "host.json"))) == stats["binding"], "Host binding")
    print(
        encode(
            dict(
                index=binding,
                plan=stats["binding"],
                packets=len(jobs),
                paired_legacy={k: v["n"] for k, v in result["tasks"].items() if "_old_" in k},
                effective_authority=0,
            )
        )
    )


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("binding")
    cli.add_argument("output", type=Path)
    freeze(**vars(cli.parse_args()))
