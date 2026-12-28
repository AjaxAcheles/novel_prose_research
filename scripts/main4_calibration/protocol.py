"""Non-dispatchable, prospective calibration design. No client, charges or grant."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from scripts.main4.common import encode, require, sha
from scripts.research_stops import StopPolicy

from . import controlled, representation

CAPS = {
    "C1": {"v5": 22, "v6": 22},
    "C2": {"writer": 8, "fidelity": 8, "reader": 24},
    "C3": {"v5": 8, "v6": 8},
}
ABLATE = (1, 11, 4, 13, 3, 15, 5, 16)
VERSION = "calibration-proposal-1"


def diagnostic(cases):
    """Context sensitivity on controls whose truth conditions should not need their prefix."""
    slots = []
    for k, index in enumerate(ABLATE):
        base = cases[index - 1]
        require(bool(base["context_before"]), "Missing context ablation")
        ablated = base | {"context_before": ""}
        for version in ("v5", "v6") if k % 2 else ("v6", "v5"):
            packet = controlled.packet(ablated, version)
            slots.append(
                dict(case=index, version=version, request=sha(encode(packet)), conditional=True)
            )
    return slots


def code_pins():
    root = Path(__file__).resolve().parents[2]
    paths = [
        *Path(__file__).parent.glob("*.py"),
        Path(__file__).with_name("sheet.html"),
        *[
            root / f
            for f in (
                "scripts/main4/alignment.py",
                "scripts/main4_redesign/judgment.py",
                "scripts/main4/forms.py",
                "scripts/main4/common.py",
                "scripts/research_study.py",
                "scripts/research_stops.py",
                "scripts/research_a1_review.py",
                "scripts/research_editor.py",
                "scripts/story_contract.py",
                "scripts/provisional_seed/mechanics.py",
                "sandbox/edit_policy.py",
                "scripts/research_systems.py",
                "scripts/research_cases.py",
                "scripts/prose_common.py",
            )
        ],
    ]
    return {str(p.relative_to(root)): sha(p.read_bytes()) for p in sorted(paths)}


def design(cases, matched, *, expectation_sha256=None):
    schedule = dict(
        C1=controlled.schedule(cases), C2=representation.schedule(matched), C3=diagnostic(cases)
    )
    for block, rows in schedule.items():
        require(
            Counter(r.get("version", r.get("role")) for r in rows) == CAPS[block], "Cap mismatch"
        )
    proposal = dict(
        version=VERSION,
        model="gpt-6.2-sol",
        effort="medium",
        ceiling=sum(len(r) for r in schedule.values()),
        wall_seconds=7200,
        code=code_pins(),
        expectation_sha256=expectation_sha256,
        controls=sha(encode(cases)),
        contrasts=[sha(encode(x)) for x in matched],
        slot_limits=dict(C1=44, C2=40, C3=16),
        input_policy="private and synthetic separate, original-only prefixes",
        repeat_after_matched_core=True,
        no_transfer=True,
        authorized_attempts=0,
        dispatchable=False,
        automatic_retries=0,
        promotion=False,
        caps=CAPS,
        works=1,
        confirmation=False,
        schedule=schedule,
    )
    return dict(plan=proposal, binding=sha(encode(proposal)))


def boundary(
    block,
    *,
    fault=None,
    invalid=0,
    degenerations=0,
    c1=None,
    human=None,
    question=None,
    reviewed=False,
):
    """Advisory only. A gate decision cannot be used as authorization."""
    require(block in ("C1", "repeat", "C2", "C3"), "Invalid block")
    require(
        all(type(n) is int and n >= 0 for n in (invalid, degenerations)), "Invalid health counters"
    )
    stop = StopPolicy.DISCOVERY.decide(
        fault or "keep", invalid_measurements=invalid, degenerations=degenerations
    ).stop_campaign
    reason = stop or (c1 or {}).get("stop")
    if not reason and block == "repeat" and not (c1 and c1.get("repeat_eligible")):
        reason = "core_failed"
    if not reason and block == "C2":
        if not (c1 and c1.get("screen")):
            reason = "unvalidated_verifier"
        elif not human or human.get("assembled", {}).get("n") != 8:
            reason = "await_reader"
        else:
            controls = human["controls"]["agreement"]
            if controls["denominator"] != 2 or controls["count"] != 2:
                reason = "check_controls"
            elif human["assembled"]["consequential_drift"]["denominator"] < 6:
                reason = "too_few_resolved"
            elif human["v5"]["fn"] or not reviewed:
                reason = "source_review"
    if not reason and block == "C3":
        if not question or not reviewed or not c1 or len(c1.get("rows", [])) < 32:
            reason = "unreleased"
        else:
            disputed = {
                r["case"]
                for r in c1["rows"]
                if r["wave"] == 0
                and r["valid"]
                and r["case"] in ABLATE
                and r["expected"] == "safe"
                and not r["correct"]
            }
            if len(disputed) < 2:
                reason = "no_context_trigger"
    return dict(eligible=reason is None, reason=reason, authorized_attempts=0, dispatchable=False)
