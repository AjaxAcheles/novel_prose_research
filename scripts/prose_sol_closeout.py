#!/usr/bin/env python3
"""Offline integrity and role reconciliation for the completed, synthetic-only study."""

import argparse
from collections import Counter, defaultdict

from scripts import prose_sol_archive as history
from scripts import prose_sol_decisions as decisions
from scripts import prose_sol_probes as probes
from scripts import prose_sol_scoring as scoring
from scripts import prose_sol_transport as sol
from scripts.prose_common import read_json
from scripts.prose_reader_study import require
from scripts.research_cases import digest


def closeout():
    require((sol.ROOT / "STOP").is_file(), "Live phase not closed")
    state = sol.Ledger().verify()
    require(
        not (sol.ROOT.parent / "attempts.json").exists(),
        "Unexpected historical requests",
    )
    notice = read_json(sol.ROOT.parent / "checks/denied-before-launch.json")
    require(
        not notice["codex_started"]
        and not notice["repeated"]
        and not notice["historical_reservations"]
        and notice["conservative_attempt_charge"] == 1,
        "Unresolved excluded request",
    )
    calls = state["calls"]
    require(
        len(calls) + 1 <= sol.CAP and len(calls) <= sum(sol.ROLES.values()), "Budget"
    )
    roles = defaultdict(Counter)
    sums = Counter()
    durations = []
    rows = []
    for role in sol.ROLES:
        submitted = sol.load("packets/" + role)
        require(submitted == sol.synthetic_only(role), "Projection mismatch")
    for i, c in enumerate(calls, 1):
        proof = sol.load(f"receipts/{i:03}")
        out = proof["result"]
        req = proof["request"]
        role = req["role"]
        dt = c["finish"] - c["start"]
        require(
            req["argv"] == sol.check_options(sol.options())
            and req["model"] == sol.MODEL
            and req["reasoning_effort"] == sol.EFFORT
            and req["channel"] == "codex_cli"
            and req["isolation"] == "ephemeral-bubblewrap-read-only"
            and c["status"] == "answered"
            and proof["value"]
            and not out["tools"]
            and not out["quota"]
            and out["returncode"] == 0
            and not dt < 0
            and dt <= sol.TIMEOUT
            and c["finish"] <= state["start"] + sol.WALL,
            "Route or assignment mismatch",
        )
        diagnostics = {
            "calls": 1,
            "wall_seconds": dt,
            "reported_model": int(bool(out["reported_model"])),
            "reported_effort": int(bool(out["reported_effort"])),
            **out["usage"],
        }
        sums.update(diagnostics)
        roles[role].update(diagnostics)
        durations.append(dt)
        rows.append(
            {
                "number": i,
                "role": role,
                "packet": req["index"],
                "status": proof["status"],
                "model": req["model"],
                "effort": req["reasoning_effort"],
                "prompt": req["prompt"],
                "schema": req["form"],
                "proof": c["receipt"],
                "reported_model": out["reported_model"],
                "reported_effort": out["reported_effort"],
                "start": c["start"],
                "finish": c["finish"],
                "seconds": dt,
                **out["usage"],
            }
        )
    require(
        {k: v["calls"] for k, v in roles.items()} == sol.ROLES, "Incomplete research"
    )
    semantic, _ = scoring.analyze()
    require(semantic == sol.load("semantic-results"), "Semantic readout changed")
    edits = decisions.analyze()
    require(edits == sol.load("editorial-results"), "Editorial readout changed")
    raw = sol.load("probe-results")
    corrected = probes.evaluate()
    require(
        corrected == sol.load("probe-results-v2")
        and corrected["craft"] == raw["craft"],
        "Probe replay mismatch",
    )
    for before, after in zip(raw["context"], corrected["context"], strict=True):
        require(
            {k: v for k, v in before.items() if k not in ("cited", "supported")}
            == {k: v for k, v in after.items() if k not in ("cited", "supported")},
            "A response was changed",
        )
    require(
        history.inventory() == sol.load("offline-reference", sol.ROOT.parent),
        "Historical comparison drift",
    )
    return {
        "bias": sol.BIAS,
        "verified": len(calls),
        "denied_before_process": 1,
        "conservative_used": len(calls) + 1,
        "session_cap": sol.CAP,
        "elapsed_seconds": calls[-1]["finish"] - state["start"],
        "max_seconds": max(durations),
        "start": state["start"],
        "end": calls[-1]["finish"],
        "pending": 0,
        "external_writers": 0,
        "retries": 0,
        "attempts_digest": digest(state),
        "usage": dict(sums),
        "roles": {k: dict(d) for k, d in roles.items()},
        "archived_packets_dispatched": 0,
        "no_fresh_confirmation": True,
        "promotion": False,
    }, rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    opt = parser.parse_args()
    summary, details = closeout()
    if opt.record:
        from scripts.prose_sol_view import to_csv

        sol.save("closeout", summary)
        to_csv("RECEIPTS.csv", details)
    require(summary == sol.load("closeout"), "Closed totals changed")
    print({k: v for k, v in summary.items() if k != "roles"})
