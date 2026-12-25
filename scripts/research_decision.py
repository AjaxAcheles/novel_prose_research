"""Evidence comparison for offline rewriting research. Never grants evaluation authority."""

from scripts.research_cases import digest

VERSION = "evidence-v2"
# Only the fixture transport may add these instructions. No user-supplied text.
INSTRUCTIONS = {
    "recast": "Recast the syntax of each marked sentence. Do not return it unchanged or copy neighboring sentences. Preserve every story fact.",
    "fact-check": "Before returning each sentence, check the actor, action, possession, sequence and certainty against the supplied facts. Return only prose.",
}
# Signals identify observations. Neither a veto nor a selected failure proves a cause.
GROUPS = {
    "target": ("no_target", "coverage"),
    "copying": ("copy", "echo"),
    "validation": ("veto", "false_veto"),
    "fidelity": ("fidelity",),
    "format": ("invalid",),
}
UNITS = {
    "copy": {"span", "reply"},
    "echo": {"span", "reply"},
    "fidelity": {"selected", "case"},
    "no_target": {"case"},
    "coverage": {"case"},
    "veto": {"case", "replay"},
    "false_veto": {"verified_pair"},
    "invalid": {"legacy_reply", "reply"},
}
TESTS = {
    "target": (
        "Inspect selection before changing the writer. Missing requests cannot be repaired by a prompt.",
        "Reject if the number of untargeted assignments does not fall or useful yield fails the screen.",
    ),
    "copying": (
        "Exact echoes and neighboring copies occur after targeting. Change only the recast instruction, preserving source spans and all validators.",
        "Reject if copied or echoed assignments do not fall at equal coverage, or useful yield fails the screen.",
    ),
    "validation": (
        "A rejected edit may be unsafe. Replay matched accepted and rejected controls before considering a validator change.",
        "Reject if a supposedly safe example changes a protected fact or a harmful control passes.",
    ),
    "fidelity": (
        "Check facts before returning prose. Preserve the independent gate and compare new contradictions.",
        "Reject if fidelity failures do not fall at equal coverage or useful yield fails the screen.",
    ),
    "format": (
        "Check protocol compatibility first. Missing closing tags in the old format cannot establish failure of the current line protocol.",
        "Reject a parser change if valid replies change or malformed replies are credited.",
    ),
}


def canonical(observations):
    """One aggregate per source and reason. Never trim according to insertion order."""
    seen = {}
    for item in observations:
        reason = item["reason"]
        if reason not in UNITS:
            raise ValueError("Unknown evidence code")
        unit = item["unit"]
        n, total = item["count"], item["total"]
        if (
            unit not in UNITS[reason]
            or type(n) is not int
            or type(total) is not int
            or not 0 <= n <= total <= 1_000_000
            or not total
            or not isinstance(item["origin"], str)
            or not item["origin"]
        ):
            raise ValueError("Invalid evidence unit or denominator")
        source = digest(item["origin"])[:20]
        key = (source, reason)
        row = {"source": source, "reason": reason, "count": n, "total": total, "unit": unit}
        if unit == "span":
            replies = item["replies"]
            if type(replies) is not int or not 0 <= replies <= n or bool(replies) != bool(n):
                raise ValueError("Invalid response linkage")
            row["replies"] = replies
        if key in seen and row != seen[key]:
            raise ValueError("Conflicting aggregate for the same source")
        seen[key] = row
    if len(seen) > 128:
        raise ValueError("Evidence budget exceeded")
    for source in {s for s, _ in seen}:
        counts = [
            r
            for (s, reason), r in seen.items()
            if s == source and reason in ("echo", "copy") and r["unit"] == "span"
        ]
        if counts and (
            len({r["total"] for r in counts}) != 1 or sum(r["count"] for r in counts) > counts[0]["total"]
        ):
            raise ValueError("Inconsistent split of copied spans")
    return [row | {"citation": digest(row)[:16]} for _, row in sorted(seen.items())]


def _strength(row):
    # Direct, repeated observations outrank historical proxies. Avoid comparing
    # raw counts across spans, replays, selections or assignments.
    if not row["count"]:
        return 0
    if row["unit"] in ("legacy_reply", "selected", "replay") or row["reason"] == "veto":
        return 1
    if row.get("replies", row["count"]) < 2:
        return 1
    return 2 if row["unit"] == "span" else 3


def decide(active, observations, caps, retired=()):
    if (
        active["version"] != VERSION
        or set(caps) != {"writer", "judge", "research", "repair"}
        or any(type(n) is not int or n < 0 for n in caps.values())
    ):
        raise ValueError("Invalid policy version or budget")
    evidence = canonical(observations)
    alternatives = []
    for key, reasons in GROUPS.items():
        rows = [r for r in evidence if r["reason"] in reasons and r["count"]]
        grade = max(map(_strength, rows), default=0)
        why, refute = TESTS[key]
        treatment = {
            "copying": "recast",
            "validation": "validator-replay",
            "fidelity": "fact-check",
            "format": "protocol-replay",
            "target": "broad",
        }[key]
        if key == "target" and any(r["reason"] == "coverage" and _strength(r) == grade for r in rows):
            treatment = "low-coverage"
            why = "Remove only the minimum coverage cutoff to test observed coverage misses."
        status = (
            "absent"
            if not rows
            else "retired"
            if treatment in retired
            else "diagnostic"
            if grade < 2 or treatment.endswith("-replay")
            else "eligible"
        )
        alternatives.append(
            {
                "hypothesis": key,
                "treatment": treatment,
                "status": status,
                "evidence": [r["citation"] for r in rows],
                "strength": grade,
                "rationale": why,
                "falsifier": refute,
            }
        )
    eligible = [a for a in alternatives if a["status"] == "eligible"]
    best = max((a["strength"] for a in eligible), default=0)
    top = [a for a in eligible if a["strength"] == best]
    if len(top) != 1:
        return {
            "selection": active["selection"],
            "proposal": None,
            "alternatives": alternatives,
            "reason": "competing_evidence" if top else "insufficient_evidence",
        }
    if caps["writer"] < 2 or caps["judge"] < 10 or top[0]["treatment"] == active["selection"]:
        return {
            "selection": active["selection"],
            "proposal": None,
            "alternatives": alternatives,
            "reason": "unavailable",
        }
    winner = top[0]
    treatment = winner["treatment"]
    craft = treatment in INSTRUCTIONS
    proposal = {
        "baseline": digest(active),
        "selection": treatment,
        "component": "craft" if craft else "search",
        "dimension": "DOM" if craft else "INV",
        "prediction": winner["hypothesis"],
        "citation": digest(winner["evidence"])[:16],
        "primary": "yield",
        "gain": 2,
        "confirm": 4 if craft else 3,
        "costs": dict(caps),
        "stop": "unreachable",
        "rollback": "safety-or-two-losses",
        "successor": VERSION,
        "rationale": winner["rationale"],
        "falsifier": winner["falsifier"],
    }
    return {
        "selection": treatment,
        "proposal": proposal,
        "alternatives": alternatives,
        "reason": "unique_supported_test",
    }


def loop_observations(history):
    """Preserve the complete matched denominator, including uncertainty and abstention."""
    unique = {}
    for result in history:
        k = (result["round"], result["arm"])
        if k in unique and unique[k] != result:
            raise ValueError("Contradictory round summary")
        unique[k] = result
    return [unique[k] for k in sorted(unique)]


# Mutable research code is data. Only the networkless policy worker executes it.
DECISION_SOURCE = """def decide(view):
    rows=view['history'][-6:]
    if any(r['fidelity'] or r['uncertain'] for r in rows):
        return 'meaning'
    if any(r.get('echo_targets',0) + r.get('cross_span_copy',0) or
           r.get('malformed_or_truncated_replies') or sum(r.get('validator_vetoes',{}).values()) for r in rows):
        return 'coverage'
    if any((r.get('quality_gain') or 0)<0 or (r.get('antislop_delta') or 0)<0 or
           (r.get('style_continuity_delta') or 0)<0 or r.get('signal_disagreements') for r in rows):
        return 'quality'
    return 'efficiency' if any(r['writer'] and not r['wins'] for r in rows) else 'coverage'
"""
