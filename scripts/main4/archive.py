"""B0. Descriptive checks from pinned, text-free predictions and local tables."""

import csv
import io
import json
from collections import Counter
from statistics import mean

from scripts.main4.common import freeze, offline, pinned, require
from scripts.prose_reader_study import PINS as SPRINT
from scripts.prose_relation_audit import FAMILIES
from scripts.research_cases import digest

PRIOR = "reader-study-01/verification-01/"
PINS = {
    "allocation": "aaaa86737fb8a47a48addc1bf4a82051a310bdded8835a4d7f153b103781390f",
    "source-audit": "b7c627022da698ef61e19cb24c54d10025a320c1bb76d321fca2042a77706553",
    "predictions": "69fa2df02572fb9a229451ae34ec10768babbf7700e2b5c116851e43e24119ce",
    "natural": "87fa92d823d1c9adf6e90c087747c1f61ae647e3154907892e4d19f2a29fce45",
    "comparison": "43effd2f09a5adaf450ae9829990029d6f1bc44ca0cf3ead87687d0a5732a2a8",
    "semantics": "83f494d2af599c15387bf0f9887fead000e57d0e2615d872ec51fc61544d25ca",
    "sprint": SPRINT["ALL_ROWS.csv"],
}


def prior(name):
    obj = json.loads(pinned(f"{PRIOR}stages/{name}.json", PINS[name]))
    require(obj["receipt"] == digest(obj["content"]), "Unverified local inputs")
    return obj["content"]


def table(name):
    paths = {
        "natural": PRIOR + "NATURAL.csv",
        "comparison": "sol-matched-01/COMPARISON.csv",
        "semantics": "sol-calibration-01/controlled/SEMANTICS.csv",
        "sprint": "codex-sprint-01/ALL_ROWS.csv",
    }
    return list(csv.DictReader(io.StringIO(pinned(paths[name], PINS[name]).decode(), newline="")))


def offset(e):
    return tuple(e["source"] + e["revision"])


def concordance(rows, key, within=False):
    pairs = [
        (x[key], y[key])
        for x in rows
        for y in rows
        if x["tier"] == "reject"
        and y["tier"] == "pass"
        and (not within or x["group"] == y["group"])
    ]
    return {
        "pairs": len(pairs),
        "auc": mean((x > y) + 0.5 * (x == y) for x, y in pairs) if pairs else None,
    }


def coverage():
    allocation = prior("allocation")["cases"]
    predictions = prior("predictions")["items"]
    natural = table("natural")
    match = {int(r["reference_id"]): r for r in table("comparison")}
    require(len(match) == 12 and len(allocation) == 24, "Wrong sample size")
    cases = []
    for i, (c, p, r) in enumerate(zip(allocation, predictions, natural, strict=True), 1):
        require(
            c["id"] == p["id"]
            and c["source"] == p["source"]
            and c["output"] == p["revision"]
            and int(r["n"]) == i
            and r["prior"] == c["receipt"]
            and c["stratum"] == r["stratum"]
            and c["group"] == r["group"],
            "Incorrect historical join",
        )
        if i in match:
            ref = match[i]
            require(
                all(r[k] == ref[k] for k in ("story", "round", "arm", "stratum", "focus"))
                and (r["source_phrase"], r["new_phrase"]) == (ref["original"], ref["revision"]),
                "Mismatched reference ID",
            )
        edits = p["output"]["edits"]
        alerts = p["output"]["typed"]["alerts"]
        all_spans = set(map(offset, edits))
        touched = set(map(offset, alerts))
        require(
            touched <= all_spans
            and len(all_spans) == len(edits)
            and len(alerts) == int(r["alerts"]),
            "Wrong accounting unit",
        )
        families = {k.strip() for k in r["typed_here"].split(",") if k.strip()}
        cases.append(
            {
                "n": i,
                "group": c["group"][-10:],
                "tier": c["stratum"],
                "matched": i in match,
                "raw": len(alerts),
                "edits": len(edits),
                "covered": len(touched),
                "density": len(touched) / len(edits),
                "size": c["edit"],
                "known_focus": r["focus"] != "none",
                "supported": r["focus"] in FAMILIES,
                "exact": r["focus"] in families,
            }
        )
    totals = {}
    for k in ("reject", "pass", "small", "all"):
        rows = [c for c in cases if c["tier"] == k or k == "all"]
        total = {
            name: sum(c[name] for c in rows)
            for name in ("covered", "edits", "raw", "exact", "known_focus", "supported")
        }
        total.update(
            n=len(rows),
            any_warning=sum(c["raw"] > 0 for c in rows),
            rate=total["covered"] / total["edits"],
        )
        totals[k] = total
    exact = [
        sum(c["exact"] for c in cases if c["tier"] == "reject" and c["matched"] == b)
        for b in (True, False)
    ]
    require(
        [(t["covered"], t["edits"]) for t in totals.values()]
        == [(145, 230), (63, 105), (13, 23), (221, 358)]
        and totals["all"]["raw"] == 404
        and exact == [3, 1],
        "Different coverage",
    )
    group_ids = sorted({c["group"] for c in cases})
    require(len(group_ids) == 6, "Wrong cluster count")
    power = {
        k: {
            "overall": concordance(cases, k),
            "within": concordance(cases, k, True),
            "drop_group": {
                g: concordance([c for c in cases if c["group"] != g], k) for g in group_ids
            },
        }
        for k in ("raw", "covered", "density", "size")
    }
    return {
        "totals": totals,
        "exact_matched_and_other_rejects": exact,
        "sol_reject_overlap": sum(
            r["Sol_overlap"] == "True" for r in match.values() if r["stratum"] == "reject"
        ),
        "unsupported": dict(Counter(r["focus"] for r in natural if r["focus"] not in FAMILIES)),
        "descriptive_v5_only": power,
        "by_case": cases,
    }


def historical():
    rows = table("semantics")
    contrasts = Counter()
    for r in rows:
        old, new = [r[k].splitlines() for k in ("source", "revision")]
        require(len(old) == len(new) == 3, "Expected three lines")
        contrasts[(r["kind"], sum(a != b for a, b in zip(old, new)))] += 1
    require(
        contrasts == {("hard", 1): 24, ("benign", 1): 24, ("unknown", 1): 24, ("identity", 0): 24},
        "Control structure drift",
    )
    sprint = table("sprint")
    passes = [r for r in sprint if r["gate"] == "passed"]
    rejects = [r for r in sprint if r["gate"] == "fidelity"]
    require(
        len(sprint) == 388 and len(passes) == 85 and len(rejects) == 103, "Historical flow mismatch"
    )
    return {
        "sprint": {
            "n": len(sprint),
            "groups": len({r["task"] for r in sprint}),
            "gates": dict(Counter(r["gate"] for r in sprint)),
            "nonpositive_craft_in_Q_wins": sum(
                r["quality_win"] == "True" and float(r["craft_delta"]) <= 0 for r in passes
            ),
            "craft_ties": sum(abs(float(r["craft_delta"])) <= 0.35 for r in passes),
            "numerical_hits": sum(r["numerical_hit"] == "True" for r in passes),
            "positive_wqrm_on_rejects": sum(float(r["wqrm_delta"]) > 0 for r in rejects),
        },
        "old_sol": {
            "line_changes": {f"{k}_{n}": v for (k, n), v in contrasts.items()},
            "hard": {
                k: sum(r[k] == "True" and r["kind"] == "hard" for r in rows)
                for k in (
                    "at_target",
                    "typed_localized",
                    "target_localized",
                    "extract_localized",
                    "broad_localized",
                )
            },
        },
    }


def run(verify=False):
    offline()
    data = {**historical(), **coverage()}
    freeze("verification/coverage.json", data, verify=verify)
    return data


if __name__ == "__main__":
    results = run()
    print({k: v for k, v in results.items() if k not in ("by_case", "descriptive_v5_only")})
    for key, val in results["descriptive_v5_only"].items():
        scores = [x["auc"] for x in val["drop_group"].values()]
        print(key, val["overall"], val["within"], min(scores), max(scores))
