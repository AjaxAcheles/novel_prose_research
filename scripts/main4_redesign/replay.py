"""Recompute every final result without network, writes, workers, or personal responses."""

import json
import os
import sys
from pathlib import Path

from scripts.main4.replay import guard as base_guard


def guard():
    rejected = base_guard()
    from scripts.main4.common import require, sha
    from scripts.research_split import DATA, LOCK

    # Only the two archived statistics tables used by research_signals.lexicon().
    raw = LOCK.read_bytes()
    require(
        sha(raw) == "9a4dbe27435c1872e53f67914dcdd4d6a54c251a89aa5ea5ff76483752fe71db",
        "Changed reference manifest",
    )
    sources = json.loads(raw)["portfolio_acquisition"]
    allowed = set()
    for key in ("antislop", "slop-forensics"):
        require(
            sources[key]["user_authorized"] and len(sources[key]["files"]) == 1,
            "No statistics grant",
        )
        allowed.add(DATA / next(iter(sources[key]["files"].values()))["path"])

    def privacy(event, args):
        if event not in (
            "open",
            "os.listdir",
            "os.scandir",
            "pathlib.Path.glob",
            "pathlib.Path.rglob",
        ):
            return
        if not args or not isinstance(args[0], (str, bytes, Path)):
            return
        candidate = Path(os.path.abspath(os.fsdecode(args[0])))
        if event == "open" and candidate in allowed:
            return
        if set(candidate.parts) & {
            "reader",
            "returns",
            "admin",
            "_daily_codex",
            "harness2-portfolio",
            "references",
            "sealed",
            "credentials",
            "auth",
        }:
            rejected.append("Excluded")
            raise RuntimeError("Excluded material")

    sys.addaudithook(privacy)
    return rejected


def fingerprints():
    from scripts.main4 import forms
    from scripts.main4_redesign.common import (
        AREA,
        PRIOR,
        ROOT,
        RUN,
        check,
        old_bytes,
        require,
        sha,
    )
    from scripts.research_cases import digest, local

    check()
    from scripts.main4.common import offline

    offline()
    # Use a pinned prior catalog, never list, open or even test existence of a private reader file.
    count = 0
    for line in local(PRIOR, "checks/package.sha256").read_text().splitlines():
        h, rel = line.split("  ", 1)
        if rel.startswith("reader/"):
            continue
        require(sha(local(PRIOR, rel).read_bytes()) == h, "Original non-personal material changed")
        count += 1
    historic = old_bytes("checks/historical.sha256").decode().splitlines()
    for line in historic:
        h, rel = line.split("  ", 1)
        require(sha(local(ROOT, rel).read_bytes()) == h, "Historic inputs changed")
    total = 0
    for manifest in sorted(local(RUN, "state").glob("*.sha256")):
        for line in manifest.read_text().splitlines():
            expected, rel = line.split("  ", 1)
            require(
                len(expected) == 64 and all(c in "0123456789abcdef" for c in expected),
                "Invalid freeze",
            )
            if rel.startswith(
                (
                    "scripts/main4_redesign/",
                    "harness2/benchmarks/",
                    "harness2/harness2/",
                    "harness2/tests/",
                )
            ):
                target = local(RUN, "state/frozen/" + expected)
            else:
                target = local(ROOT, rel)
            require(sha(target.read_bytes()) == expected, "Input changed " + manifest.name)
            total += 1
    require(count == 290 and len(historic) == 43, "Wrong preservation scope")
    route = forms.route_contract()
    require(
        all(
            os.environ.get("NOVEL_PROSE_" + k + "_MODEL", "codex_cli/" + route["model"])
            == "codex_cli/" + route["model"]
            for k in ("PROPOSER", "JUDGE")
        ),
        "Nonstandard role",
    )
    for name in ("sol-matched-01", "sol-calibration-01/controlled", "continuous-watch-01"):
        require(local(AREA, name + "/STOP").is_file(), "Historical campaign not stopped")
    for name in (
        "codex-sprint-01/state",
        "sol-matched-01/attempts",
        "sol-calibration-01/controlled/attempts",
    ):
        obj = json.loads(local(AREA, name + ".json").read_bytes())
        require(digest(obj["content"]) == obj["receipt"], "Historical receipt changed")
        if name.endswith("/state"):
            require(obj["content"]["stop"] == "operator", "Sprint stop")
    inventory = json.loads(local(AREA, "rd-v3/inventory.json").read_bytes())
    require(
        inventory["eligible_spent"] == 181 and inventory["eligible_fresh"] == 0,
        "Split register drift",
    )
    return count, len(historic), total


def reconstruct():
    from scripts.main4_redesign import (
        addresses,
        audit,
        bench,
        boundary_check,
        closure,
        context,
        counterexamples,
        cycle,
        dryrun,
        embedding,
        fixtures,
        grant,
        indexed,
        length,
        marker_audit,
        marker_context,
        opportunity,
        panel,
        permissions,
        represent,
        sensitivity,
        style_controls,
        succession,
        v_rehearsal,
        verification,
        viewer,
        wire_checks,
    )
    from scripts.main4_redesign.common import check

    count, history, versions = fingerprints()
    print(
        f"Verified {count} prior non-reader materials, {history} historical pins, {versions} freeze entries, ordinary routing, holds and 181 spent.",
        flush=True,
    )
    stages = (
        ("Peer audit and legacy falsifications", (audit,)),
        (
            "Exact representation and nomination baselines",
            (represent, indexed, opportunity, addresses),
        ),
        (
            "Permissions, J2b and full-path fixtures",
            (permissions, fixtures, context, length, embedding, viewer),
        ),
        (
            "Marker receipts, contextual tags, controls and decision counterfactuals",
            (marker_audit, marker_context, style_controls, sensitivity),
        ),
        ("Distraction, coverage, explanation and rollback", (verification, v_rehearsal, closure)),
        (
            "Data, four-way checks, 72 projections and simulated budget",
            (panel, grant, dryrun, wire_checks),
        ),
    )
    for description, modules in stages:
        for module in modules:
            module.execute(True)
        print(description + " matched.", flush=True)
    bench.execute(True)
    print(
        "All 54 timing records and 18 fixed changed previews reproduced apart from elapsed time.",
        flush=True,
    )
    cycle.execute(experimental_failure_memory=True, verify=True)
    counterexamples.execute(True)
    boundary_check.execute(True)
    succession.execute(True)
    check()
    print(
        "Opt-in M3 and operator transfer, original disabled configuration and retirement on restart matched.",
        flush=True,
    )


def main():
    denied = guard()
    reconstruct()
    if denied:
        raise RuntimeError("Forbidden operation attempted")
    print(
        "PASS. Zero writes, workers, network requests, protected-path attempts or model calls in replay."
    )


if __name__ == "__main__":
    main()
