"""Predeclared R2 descriptive analysis. Never modifies an assessment or releases a passage."""

from __future__ import annotations

import re
from collections import Counter

from scripts.main4.common import require
from scripts.main4_readers import benchmark
from scripts.main4_readers import screen_v2 as screen

# Literal references in free explanations are descriptive, not semantic labels.
CUES = {
    "rhythm": r"\b(?:rhythm\w*|cadence|beat[s]?|pace|pacing|tempo)\b",
    "specificity": r"\b(?:concrete|specific\w*|precis\w*|detail\w*|vivid\w*|image\w*|sensory)\b",
    "voice": r"\b(?:voice\w*|narrat\w*|character\w*|perspective|point of view)\b",
    "implication": r"\b(?:subtext|impli\w*|infer\w*|overexplai\w*|expla\w*|spell\w*|trust\w*)\b",
    "restraint": r"\b(?:tight\w*|concise\w*|compressed|short\w*|lean\w*|econom\w*|redundan\w*|repeat\w*|repetit\w*)\b",
    "stock": r"\b(?:stock|generic|clich\w*|familiar|formulaic|stale|conventional)\b",
}
DIRECTIONS = ("candidate", "other")


def summary(rows, method):
    if not rows:
        return None
    results = Counter()
    for r in rows:
        answer = (
            r[method]
            if method in ("raw", "net")
            else {1: "candidate", -1: "other", 0: "tie"}[r["scores"][method]]
        )
        true = "good" if r["yes"] else "bad"
        results[true] += 1
        results[true + "_" + answer] += 1
        results[answer] += 1
    total = len(rows)
    decisive = results["candidate"] + results["other"]
    hits = results["good_candidate"] + results["bad_other"]
    rates = {}
    if results["good"] and results["bad"]:
        g = results["good_candidate"] / results["good"]
        b = results["bad_candidate"] / results["bad"]
        d = results["bad_other"] / results["bad"]
        rates = dict(
            good_recall=g,
            bad_recall=d,
            balanced=(g + d) / 2,
            natural_net=148 * g - 49 * b,
            natural_strict=(148 * g + 49 * d) / 197,
        )
    return dict(
        n=total,
        hits=hits,
        strict=hits / total,
        half=(hits + 0.5 * (results["tie"] + results["equal"])) / total,
        decisive=decisive,
        coverage=decisive / total,
        conditional=hits / decisive if decisive else None,
        good_rejected=results["good_other"],
        good_not_accepted=results["good"] - results["good_candidate"],
        false_approvals=results["bad_candidate"],
        net_accepted=results["good_candidate"] - results["bad_candidate"],
        cells=dict(results),
        **rates,
    )


def describe(cohort, assessment, effects=()):
    diag = assessment["diagnostics"]
    votes = assessment["sessions"]
    require(len(cohort) == 20 and len(votes) // 2 == len(diag), "Denominator")
    rows = []
    support = Counter()
    costs = Counter()
    dims = Counter()
    orders = Counter()
    reasons = Counter()
    for i, d in enumerate(diag):
        c = cohort[i]
        require(d["yes"] == c["yes"], "Different key")
        pair = votes[2 * i : 2 * i + 2]
        invalid = any(f in screen.INVALID_FAULTS for f in d["faults"])
        flags = dict(invalid=invalid, loop=bool(d["loops"]))
        require(not (invalid or d["loops"]) or d["net"] == "withhold", "Invalid preference")
        row = c | d | flags
        rows.append(row)
        ordered = sorted(pair, key=lambda x: x["order"])
        orders["first_edit_" + ordered[0]["raw"]] += 1
        orders["first_draft_" + ordered[1]["raw"]] += 1
        orders["display_" + "".join(v["display"] or "?" for v in pair)] += 1
        if d["raw"] == "split":
            orders["conflicting_choices"] += set(d["orders"]) == set(DIRECTIONS)
        if d["raw"] not in DIRECTIONS:
            continue
        correct = c["yes"] == (d["raw"] == "candidate")
        category = "align" if correct else "diverge"
        if invalid:
            category = "invalid"
        if d["loops"]:
            category = "loop"
        support[category] += 1
        if d["net"] != d["raw"]:
            costs["lost_match" if correct else "lost_miss"] += 1
            faults = set(d["faults"])
            if invalid or d["loops"]:
                cause = "health"
            elif faults.intersection(("disqualifying", "material_or_uncertain")):
                cause = "tradeoff"
            elif "uncertain" in faults:
                cause = "uncertain"
            elif "weak_attribution" in faults:
                cause = "weak"
            else:
                require(not d["shared"], "Unexpected qualification failure")
                cause = "different_sites"
            costs[cause] += 1
        if invalid or d["loops"]:
            continue
        for name in pair[0]["dimensions"]:
            if all(v["dimensions"][name] == d["raw"] for v in pair):
                dims[category + "_" + name] += 1
        if effects:
            # Count at most once per comparison, ignoring quotations, tradeoffs and field names.
            prose = " ".join(effects[2 * i : 2 * i + 2])
            for cue, pattern in CUES.items():
                if re.search(pattern, prose, re.I):
                    reasons[category + "_" + cue] += 1
    cuts = {
        "edit_won": lambda r: r["yes"],
        "draft_won": lambda r: not r["yes"],
        "unanimous": lambda r: r["consensus"] == "unanimous",
        "two_one": lambda r: r["consensus"] == "split",
        "shortened": lambda r: r["size"] == "shortened",
        "expanded": lambda r: r["size"] == "expanded",
    }
    slices = {}
    for label, test in cuts.items():
        block = [r for r in rows if test(r)]
        slices[label] = dict(
            assigned=sum(test(r) for r in cohort),
            n=len(block),
            raw=summary(block, "raw"),
            net=summary(block, "net"),
            invalid=sum(r["invalid"] for r in block),
        )
    methods = {m: summary(rows, m) for m in ("raw", "net", *screen.SHORTCUTS)}
    for m in screen.SHORTCUTS:
        if rows:
            require(benchmark.tally(rows, m)["correct"] == methods[m]["hits"], "Shortcut mismatch")
    if len(rows) == 20:
        # Matched dyads are the unit of deletion.
        for m, val in methods.items():
            rates = [summary(rows[:i] + rows[i + 2 :], m)["balanced"] for i in range(0, 20, 2)]
            val["omit_dyad_range"] = [min(rates), max(rates)]
    counts = assessment["counts"]
    for metric in ("raw", "net"):
        field = "raw" if metric == "raw" else "qualified"
        require(
            (methods[metric] or {}).get("hits", 0)
            == sum(counts.get(k + "_" + field, 0) for k in DIRECTIONS),
            "Score mismatch",
        )
    return dict(
        assigned=20,
        compared=len(rows),
        complete_dyads=len(rows) // 2,
        orders=orders,
        aligned=support,
        dimensional_support=dims,
        effect_mentions=reasons,
        attrition=costs,
        confidence=Counter(str(v["confidence"]) for v in votes),
        severity=Counter(str(v["severity"]) for v in votes),
        faults=Counter(str(v["problem"]) for v in votes),
        invalid_pairs=sum(r["invalid"] for r in rows),
        methods=methods,
        slices=slices,
        evidence_counts=Counter(str(v["evidence_count"]) for v in votes),
        low_confidence_pairs=sum(
            any(v["confidence"] == "low" for v in votes[i : i + 2])
            for i in range(0, len(rows) * 2, 2)
        ),
        assessed_scope=Counter(r["scope"] for r in rows),
    )
