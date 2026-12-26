#!/usr/bin/env python3
"""Fixed phase boundaries. These decisions are spending limits for exploratory work."""

from collections import Counter, defaultdict

from scripts.prose_proxy_results import summarize
from scripts.prose_reader_study import require


def decide_a(rows, disputes=(), operations=None):
    require(
        len(rows) == len({r["case"] for r in rows}) == 16, "Need the entire fixed panel"
    )
    require(
        sum(r["control"] for r in rows) == 8 and sum(r["fallback"] for r in rows) == 3,
        "Missing control or comparator assignments",
    )
    totals = summarize(rows)
    counts = totals["counts"]
    eligible = totals["focused_real"]
    recovery = (
        totals["recoveries"] >= 4
        and len(totals["categories"]) >= 2
        and counts["SD"]["material"]["low"] > 0
        and eligible["low"] >= 2
    )
    focused = (
        totals["recoveries"] >= 4
        and not recovery
        and counts["FD"]["material"]["low"] > 0
    )
    new_wording = totals["recoveries"] < 4 and counts["HD"]["material"]["W"] >= 6
    narrow = counts["MD"]["local"]
    operations = operations or {}
    kinds = Counter(
        operations[r["case"]]
        for r in rows
        if r["pairs"]["MD"]["local"] == "W" and operations.get(r["case"])
    )
    closed = (
        narrow["W"] >= 4 and narrow["low"] > 0 and max(kinds.values(), default=0) >= 3
    )
    # Only span-verified case IDs can support a recurrent dispute. A discrepant
    # score by itself does not establish which claim, if any, changed.
    seen = defaultdict(set)
    ids = {r["case"] for r in rows}
    for rec in disputes:
        require(
            rec["case"] in ids
            and rec["old"]
            and rec["new"]
            and rec["relation"]
            and rec["reason"],
            "Uncited calibration claim",
        )
        seen[rec["relation"]].add(rec["case"])
    repeat = {
        reason: sorted(values) for reason, values in seen.items() if len(values) >= 2
    }
    calibration = counts["RD"]["material"]["W"] >= 4 or bool(repeat)
    options = {
        "verification": calibration,
        "closed": closed,
        "recovery": recovery,
        "focused": focused,
        "edit_demonstrations": new_wording,
    }
    return {
        "routes": options,
        "choose": next((k for k, v in options.items() if v), "stop"),
        "recurrent": repeat,
        "summary": totals,
        "promotion": False,
        "human_validation": False,
    }


def decide_b(controls, natural, *, mechanism, automatic, benefit, extra_recoveries):
    classes = Counter(x["kind"] for x in controls)
    require(
        classes == dict.fromkeys(("hard", "benign", "ambiguous", "identity"), 24),
        "Expected 96 complete diagnostic controls",
    )
    require(
        len({(x["family"], x["setting"], x["kind"]) for x in controls}) == 96,
        "Repeated diagnostic control",
    )
    require(
        len({x["family"] for x in controls}) == 12
        and all(
            Counter(y["kind"] for y in controls if y["family"] == family)
            == dict.fromkeys(classes, 2)
            for family in {x["family"] for x in controls}
        ),
        "Control family balance",
    )
    require(
        all(
            x["action"] in {"block", "review", "allow"} and x["elapsed"] >= 0
            for x in controls
        ),
        "Invalid control",
    )
    require(
        all(
            len({x["setting"] for x in controls if x["family"] == family}) == 2
            for family in {x["family"] for x in controls}
        ),
        "Unequal settings",
    )
    counts = Counter(x["group"] for x in natural)
    issues = []

    def test(ok, reason):
        if not ok:
            issues.append(reason)

    hard = [x for x in controls if x["kind"] == "hard"]
    test(sum(x["localized"] for x in hard) >= 22, "Hard changes localized below 22/24")
    test(
        not any(x["action"] == "allow" for x in hard), "At least one missed hard change"
    )
    test(
        sum(x["action"] != "allow" for x in controls if x["kind"] == "benign") <= 3,
        "More than three benign rollbacks",
    )
    test(
        not any(x["action"] != "allow" for x in controls if x["kind"] == "identity"),
        "Identity incorrectly flagged",
    )
    test(
        not any(x["action"] == "allow" for x in controls if x["kind"] == "ambiguous"),
        "Silent resolution of an ambiguity",
    )
    test(max(x["elapsed"] for x in controls) < 8, "Verification time")
    test(
        len(natural) == 24
        and len(counts) == 24
        and all(r.get("independent", False) for r in natural)
        and Counter(r["stratum"] for r in natural)
        == {"pass": 8, "reject": 8, "small": 8},
        "No disjoint 24-work natural panel",
    )
    test(
        extra_recoveries is not None and extra_recoveries > 0,
        "Incremental safe recovery unproven",
    )
    test(
        mechanism in {"recovery", "closed", "focused", "edit_demonstrations"}
        and automatic
        and benefit,
        "No validated automatic editorial mechanism",
    )
    return {
        "admit_contextual_trial": not issues,
        "reasons": issues,
        "promotion": False,
        "natural_groups": len(counts),
        "control_cases": len(controls),
    }


def eligibility_c(phase_b, metadata):
    """Metadata-only check. No discovery of manuscript text or assumption of consent."""
    require(len(metadata) <= 72, "Intake ceiling")
    screened = Counter()
    codes = Counter()
    bands = Counter()
    seen = set()
    for row in metadata:
        try:
            length = row["draft_words"]
            band = (
                0
                if 500 <= length < 750
                else 1
                if 750 <= length < 1100
                else 2
                if 1100 <= length <= 1500
                else None
            )
            if band is not None:
                screened[band] += 1
                require(screened[band] <= 24, "Band ceiling")
            if band is None or not 900 <= row["prefix_words"] <= 1100:
                codes["length"] += 1
                continue
            if any(
                row[k] is not True
                for k in (
                    "consent",
                    "real_prefix",
                    "held_apart",
                    "lineage_checked",
                    "ai_assisted",
                    "protected_site",
                    "opportunity",
                )
            ):
                codes["missing_evidence"] += 1
                continue
            if (
                row["split"] != "new_development"
                or not row["component"]
                or row["component"] in seen
            ):
                codes["overlap"] += 1
                continue
            seen.add(row["component"])
            bands[band] += 1
        except (KeyError, TypeError):
            codes["incomplete"] += 1
    ok = phase_b.get("admit_contextual_trial") is True and all(
        bands[b] >= 8 for b in range(3)
    )
    return {
        "phase_b_pass": phase_b.get("admit_contextual_trial") is True,
        "counts": [bands[i] for i in range(3)],
        "missing": [max(8 - bands[i], 0) for i in range(3)],
        "exclusions": dict(codes),
        "eligible_to_preflight": ok,
        "calls": 0,
        "promotion": False,
    }
