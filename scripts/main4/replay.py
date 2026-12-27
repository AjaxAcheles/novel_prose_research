"""Read-only Main 4 reconstruction under an audit hook. Run from repository root."""

import os
import sys
from pathlib import Path


def guard():
    if os.environ.get("HARNESS2_NO_DOTENV") != "1" or not sys.dont_write_bytecode:
        raise RuntimeError("Run with -B and HARNESS2_NO_DOTENV=1")
    rejected = []

    def refuse(reason):
        rejected.append(reason)
        raise RuntimeError(reason)

    def check(event, args):
        if event in (
            "subprocess.Popen",
            "socket.connect",
            "socket.bind",
            "socket.getaddrinfo",
            "urllib.Request",
            "os.system",
            "os.exec",
            "os.posix_spawn",
            "os.remove",
            "os.rename",
            "os.mkdir",
            "os.rmdir",
            "os.link",
            "os.symlink",
            "os.chmod",
            "os.truncate",
        ):
            refuse("No writes, workers or network in replay")
        if event not in (
            "open",
            "os.scandir",
            "os.listdir",
            "pathlib.Path.glob",
            "pathlib.Path.rglob",
        ) or (not args or not isinstance(args[0], (str, bytes, Path))):
            return
        p = Path(os.path.abspath(os.fsdecode(args[0])))
        if p.name.startswith(".env") or set(p.parts) & {
            "test",
            "benchmark_data",
            "eval-only",
            "audit-only",
            "evaluation-only",
            "auth.json",
            "credentials.json",
            "_daily",
            "_daily_local",
            "split_manifest.json",
            "book-pilot",
            "writer-holds.json",
            "returns",
            "calibration",
            ".aws",
            ".codex",
            "reference_pool",
        }:
            refuse("Protected location")
        if event == "open" and args[2] & (os.O_CREAT | os.O_TRUNC | os.O_WRONLY | os.O_RDWR):
            refuse("Read-only replay")

    sys.addaudithook(check)
    return rejected


def verify():
    import json

    from scripts.main4 import (
        archive,
        authority,
        ballot,
        compatibility,
        discovery,
        editorial,
        expression,
        finding,
        forms,
        illustrate,
        intake,
        measurement,
        mechanism,
        rehearsal,
        scope_challenge,
        timing,
    )
    from scripts.main4.common import AREA, ROOT, RUN, offline, require, sha
    from scripts.research_cases import digest, local

    offline()
    route = forms.route_contract()
    require(
        all(
            os.environ.get("NOVEL_PROSE_" + k + "_MODEL", "codex_cli/" + route["model"])
            == "codex_cli/" + route["model"]
            for k in ("PROPOSER", "JUDGE")
        ),
        "Ordinary override changed",
    )
    old = {}
    for run in ("sol-matched-01", "sol-calibration-01/controlled", "continuous-watch-01"):
        require(local(AREA, run + "/STOP").is_file(), "Historical STOP missing")
    for name in (
        "codex-sprint-01/state",
        "sol-matched-01/attempts",
        "sol-calibration-01/controlled/attempts",
    ):
        raw = json.loads(local(AREA, name + ".json").read_bytes())
        require(digest(raw["content"]) == raw["receipt"], "Old receipt mismatch")
        old[name] = raw["content"]
    require(old["codex-sprint-01/state"]["stop"] == "operator", "Historical state")
    require(
        len(old["sol-matched-01/attempts"]["calls"]) == 12
        and len(old["sol-calibration-01/controlled/attempts"]["calls"]) == 87,
        "Historical totals",
    )
    status = json.loads(local(AREA, "rd-v3/inventory.json").read_bytes())
    require(
        status["eligible_spent"] == 181 and status["eligible_fresh"] == 0,
        "Confirmation status changed",
    )
    for manifest in (
        "measurement",
        "measurement-code",
        "measurement-negative",
        "initial",
        "B-VE",
        "B0",
        "B1",
        "E0",
        "F-panel",
        "F",
        "M-cases",
        "M",
        "M2-cases",
        "M2",
        "O-panel",
        "O",
        "P",
        "VE-scoring",
        "V-order-amendment",
        "X-diagnostics",
        "X-text",
        "X",
        "first-scorer",
        "next",
        "preselection",
        "scenes",
    ):
        lines = local(RUN, "state/" + manifest + ".sha256").read_text().splitlines()
        for row in lines:
            expected, relative = row.split("  ", 1)
            require(
                len(expected) == 64 and all(c in "0123456789abcdef" for c in expected), "Bad freeze"
            )
            if relative.startswith(("scripts/main4/", "harness2/tests/test_main4")):
                path = local(RUN, "state/frozen/" + expected)
            elif relative.startswith(("runs/rewrite-research/main4-editorial-01/", "scripts/")):
                path = local(ROOT, relative)
            else:
                path = local(RUN, relative)
            require(sha(path.read_bytes()) == expected, "Frozen version mismatch " + manifest)
    print(
        "Pre-score snapshots and historic route, stops, receipts and spent counts verified.",
        flush=True,
    )
    ballot.deck()
    archive.run(True)
    # The mechanism performs a byte-equivalent replay of both B studies and the operation panel.
    mechanism.execute(True, original=True)
    mechanism.execute(True)
    scope_challenge.execute(True)
    discovery.execute(True)
    finding.execute(True)
    intake.execute(True)
    authority.execute(True)
    editorial.execute(True)
    rehearsal.execute(True, original=True)
    rehearsal.execute(True)
    print("B, C, V, E, P, O, F, M and M2 reconstructed with no live operations.", flush=True)
    expression.execute(True)
    illustrate.render(True)
    measurement.execute(True)
    compatibility.execute(True)
    data = json.loads(local(RUN, "timing/host.json").read_bytes())
    timing.validate(data)
    for r in data["cold"]:
        again = timing.request(r["sid"], r["mode"])
        require(
            all(
                again[k] == r[k]
                for k in (
                    "decision",
                    "output_hash",
                    "proposal_hash",
                    "typed",
                    "changed_return",
                    "questions",
                    "operations",
                    "response_bytes",
                )
            ),
            "Performance outcome drift",
        )
    print("X, compatibility, time summaries and all 18 deterministic outputs verified.", flush=True)


def main():
    denied = guard()
    verify()
    if denied:
        raise RuntimeError("Attempted restricted operation")
    print("PASS. Zero rejected operations. No live model, write, worker, or network.")


if __name__ == "__main__":
    main()
