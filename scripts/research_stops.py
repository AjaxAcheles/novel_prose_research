"""Host decisions for independent prose trials. A decision never grants calls or promotion."""

from collections import Counter
from dataclasses import dataclass
from enum import StrEnum
from math import comb

from scripts.research_cases import digest


@dataclass(frozen=True)
class Decision:
    revision_action: str
    technique_action: str = "record"
    stop_campaign: str | None = None


HARD = frozenset(
    {
        "privacy",
        "contamination",
        "projection",
        "integrity",
        "accounting",
        "delivery",
        "control_regression",
        "protected_text",
        "operator",
        "budget",
        "wall",
        "quota",
        "route",
        "judge_failure",
        "input_conflict",
    }
)
REJECT = {"new_harm", "unsafe", "invalid_writer", "degeneration", "loss", "draft_preferred"}
HOLD = {
    "ambiguous",
    "safety_unresolved",
    "inherited",
    "inherited_withheld",
    "avoided_unsafe",
    "invalid_measurement",
    "unmeasured",
    "split",
    "inconclusive",
    "weak_attribution",
}
UNCHANGED = {
    "keep",
    "no_target",
    "selector_miss",
    "filter_keep",
    "veto",
    "ineligible",
    "no_gain",
    "identical",
    "tie",
    "rejected_edit",
    "rejected_base",
    "preserved",
}


class StopPolicy(StrEnum):
    BASELINE = "baseline"
    DISCOVERY = "discovery"
    CONFIRMATION = "confirmation"
    PRODUCTION = "production"

    def decide(self, event, *, degenerations=0, invalid_measurements=0, technique="record"):
        """Counts include the current event. Unknown conditions fail closed."""
        if event in HARD:
            return Decision("withhold", "freeze", event)
        if degenerations >= 2 or invalid_measurements >= 2:
            reason = "degeneration" if degenerations >= 2 else "judge_failure"
            return Decision("withhold", "freeze", reason)
        if event == "gain":
            action = "eligible"
        elif event in REJECT:
            action = "reject"
        elif event in HOLD:
            action = "withhold"
        elif event in UNCHANGED:
            action = "keep"
        else:
            return Decision("withhold", "freeze", "integrity")
        if self == self.PRODUCTION:
            return Decision("keep" if action != "eligible" else action, "fixed")
        if self == self.CONFIRMATION:
            # The registered confirmation procedure remains the authority for that arm.
            return Decision(action, "fail_arm" if event in {"new_harm", "unsafe"} else "fixed")
        if self == self.BASELINE:
            return Decision(action, "fixed")
        return Decision(action, technique)


def _axes(judge):
    findings = judge.get("story_audit", {}).get("findings", {})
    return {finding["axis"] for finding in findings.get("introduced", [])}


def case_event(result, judge):
    """Map validated host results to local decisions before considering the campaign."""
    if result.get("control_regression") or judge.get("control_regression"):
        return "control_regression"
    if result.get("diagnostics", {}).get("degeneration"):
        return "degeneration"
    gate = judge["gate"]
    if gate == "skipped":
        outcome = result["outcome"]
        if result.get("accepted") or outcome not in (
            "invalid",
            "selector_miss",
            "keep",
            "filter_keep",
            "no_target",
            "veto",
        ):
            return "integrity"
        return "invalid_writer" if outcome == "invalid" else outcome
    if gate == "input_conflict":
        return "input_conflict"
    if gate == "fidelity":
        if _axes(judge):
            return "new_harm"
        return "inherited_withheld" if judge.get("unchanged_obligations") else "safety_unresolved"
    if gate == "fidelity_uncertain":
        return "safety_unresolved"
    if gate == "constraints" and judge.get("reason") == "changed_restraint":
        return "new_harm"
    if gate in ("constraints", "diversity"):
        return "integrity"
    edge = judge.get("comparisons", {}).get("draft") or judge.get("unresolved", {})
    votes = edge.get("votes", [])
    if (
        gate not in {"passed", "unjudged"}
        or len(votes) != 2
        or {v.get("order") for v in votes} != {0, 1}
        or len({v.get("ticket") for v in votes if v.get("ticket")}) != 2
        or not all(v.get("response") for v in votes)
        or any(v.get("reason") == "invalid_evidence" for v in votes)
    ):
        return "invalid_measurement"
    from scripts import research_a1_review as review

    if review._split(edge):
        return "split"
    if edge.get("decision") == "unknown":
        return "inconclusive"
    if gate != "passed":
        return "invalid_measurement"
    if edge.get("decision") == "candidate":
        if not (
            edge.get("material_win")
            and edge.get("shared_changes")
            and all(v.get("vote") == "candidate" and v.get("sites") for v in votes)
        ):
            return "invalid_measurement"
        if edge.get("review_quote") or any(
            v.get("quote_changed_ratio", 0) < review.QUOTE_ALERT for v in votes
        ):
            return "weak_attribution"
        return "gain"
    return {"tie": "tie", "other": "draft_preferred"}.get(edge.get("decision"), "invalid_measurement")


def observation(work, scene, base, candidate, outcome):
    """One text-free observation per distinct matched assignment, never per vote."""
    result = candidate["result"]
    stats = result.get("diagnostics", {})
    attempted = result.get("selected", 0)
    retained = result.get("accepted", 0)
    gate = candidate["judge"]["gate"]
    prior = base["judge"]["gate"]
    axes = _axes(candidate["judge"])
    shared = axes & _axes(base["judge"])
    # A split literary vote does not erase a completed source check.
    cleared = candidate["judge"].get("story_audit", {}).get("gate", gate) == "passed"
    comparable = base["judge"].get("story_audit", {}).get("gate", prior) == "passed" or (
        prior == "skipped" and base["result"]["outcome"] in ("keep", "filter_keep", "no_target")
    )
    return dict(
        work=digest(work),
        scene=digest(scene),
        outcome=outcome,
        positions=[s[0] for s in stats.get("applied_sites", [])],
        opportunity=bool(stats.get("pool_size", attempted)),
        attempted=attempted,
        retained=retained,
        invalid=result["outcome"] == "invalid" or bool(stats.get("echo_targets") and not retained),
        ambiguous=gate == "fidelity_uncertain",
        shared_axes=sorted(shared),
        # Ambiguous, unavailable and already failing comparators cannot prove differential harm.
        assessed=bool(retained and comparable and (cleared or axes)),
        differential=sorted(axes) if comparable and outcome == "unsafe" else [],
        measured=bool(
            retained and outcome in {"gain", "loss", "no_gain"} and gate == "passed" and comparable
        ),
    )


def assess_implementation(records, *, multi_work):
    """One matched implementation and comparator. Repeats cannot buy a larger denominator."""
    seen = {}
    for row in records:
        if row["opportunity"]:
            seen.setdefault(row["scene"], row)
    eligible = list(seen.values())
    attempted = [r for r in eligible if r["attempted"]]
    retained = [r for r in attempted if r["retained"]]
    assessed = [r for r in retained if r["assessed"]]
    measured = [r for r in retained if r["measured"]]
    failures = [r for r in assessed if r["differential"]]
    signatures = Counter(axis for r in failures for axis in r["differential"])
    n, k = len(assessed), len(failures)
    # Uniform-prior tail at 40%. Descriptive only, especially for one author's related beats.
    tail = sum(comb(n + 1, i) * 0.4**i * 0.6 ** (n + 1 - i) for i in range(k + 1)) if n else None
    works = 2 if multi_work else 1
    repeated = any(
        count >= 3 and len({r["work"] for r in failures if axis in r["differential"]}) >= works
        for axis, count in signatures.items()
    )
    gains = sum(r["outcome"] == "gain" for r in measured)
    invalid = sum(r["invalid"] for r in attempted)
    uncertain = sum(r["ambiguous"] for r in retained)
    action, reason = "record", "insufficient_evidence"
    if not eligible:
        action, reason = "defer", "no_opportunity"
    elif n >= 4 and repeated and 4 * k >= 3 * n:
        action, reason = "retire_implementation", "systemic_drift"
    elif len(attempted) >= 4 and 2 * invalid >= len(attempted):
        action, reason = "pause_implementation", "writer_format"
    elif len(retained) >= 5 and 5 * uncertain >= 2 * len(retained):
        action, reason = "pause_implementation", "source_ambiguity"
    elif len(measured) >= 6 and not gains and len({r["work"] for r in measured}) >= works:
        action, reason = "retire_implementation", "measured_futility"
    return dict(
        technique_action=action,
        reason=reason,
        opportunities=len(eligible),
        attempted_beats=len(attempted),
        attempted_edits=sum(r["attempted"] for r in attempted),
        retained_edits=sum(r["retained"] for r in retained),
        safety_comparisons=n,
        differential_failures=k,
        signatures=dict(signatures),
        invalid_or_echo=invalid,
        ambiguous=uncertain,
        measured=len(measured),
        gains=gains,
        failure_tail_advisory=tail,
    )
