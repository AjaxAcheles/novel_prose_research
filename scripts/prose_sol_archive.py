#!/usr/bin/env python3
"""Offline historical inventory only. Never a model input or live command."""

from collections import Counter

from scripts import prose_reader_study as originals
from scripts import prose_sol_transport as calls
from scripts import prose_verify_study as natural
from scripts.prose_reader_study import require
from scripts.research_cases import digest


def matched():
    manifest, _, _ = natural.prepare()
    selected = []
    for tier in ("pass", "reject", "small"):
        choices = [x for x in manifest["cases"] if x["stratum"] == tier]
        bygroup = {r["group"] for r in choices}
        for g in sorted(bygroup, key=lambda k: digest(["sol-01", tier, k]))[:4]:
            selected.append(
                min(
                    (r for r in choices if r["group"] == g),
                    key=lambda r: digest(["sol-01", r["id"]]),
                )
            )
    require(
        Counter(r["stratum"] for r in selected) == {"pass": 4, "reject": 4, "small": 4},
        "Wrong strata",
    )
    selected.sort(key=lambda r: digest(["order-01", r["id"]]))
    return selected


def demonstrations():
    groups, subset = originals.archive_rows(originals.AREA / originals.ARCHIVE)
    eligible = []
    for old in subset:
        group = old["source"]
        previous = originals.choose(old, groups[group])
        options = [
            r
            for r in groups[group]
            if r["edit"] >= 0.03 and r["gate"] == "passed" and not r["veto"]
        ]
        if not options:
            continue

        def order(x):
            return -float(x["craft_delta"]), -float(x["quality_gain"]), x["n"], x["arm"]

        best = min(options, key=order)
        rows = {"D": previous["D"], "R": previous["R"], "H": best}
        require(len({x["output"] for x in rows.values()}) == 3, "Old comparison alias")
        eligible.append(
            {
                "group": group,
                "name": best["story"],
                "count": len(options),
                "id": digest(["sol-demo-01", group])[:16],
                "edits": {k: v["receipt"] for k, v in rows.items()},
                "texts": {k: v["text"] for k, v in rows.items()},
                "archived": {
                    "craft": best["craft_delta"],
                    "quality": best["quality_gain"],
                    "round": best["n"],
                    "method": best["method"],
                },
            }
        )
    eligible.sort(key=lambda x: x["id"])
    require(len(eligible) == 13, "Changed demonstration eligibility")
    return eligible[:8]


def compare_local():
    # The historical allocation is closed and kept on the host. No dispatch.
    root = originals.AREA / "sol-calibration-01"
    selected = matched()
    demos = demonstrations()
    frozen = calls.load("archive", root)
    require(
        selected == frozen["matches"] and demos == frozen["demonstrations"],
        "Local selection drift",
    )
    require(not (root / "attempts.json").exists(), "Unexpected archive attempt")
    return frozen


def all_spans(text, quote):
    """All exact locations, with typographic quote normalization only."""

    def norm(s):
        return s.translate(str.maketrans("‘’“”\u00a0", "''\"\" "))

    require(quote.strip(), "Unanchored observation")
    content, key = map(norm, (text, quote))
    out = []
    start = 0
    while (pos := content.find(key, start)) >= 0:
        out.append([pos, pos + len(key)])
        start = pos + 1
    require(out, "No supporting quotation")
    return out


def undo(source, rejected, findings):
    """Hindsight-only measurement. Undo every aligned unit at either citation."""
    from scripts.prose_proxy_edits import align
    from scripts.prose_verification_results import overlaps

    groups = align(source, rejected)
    removed = set()
    rows = []
    for issue in findings:
        d, r = (
            all_spans(source, issue["source_quote"]),
            all_spans(rejected, issue["revision_quote"]),
        )
        affected = {
            u["id"]
            for u in groups
            if any(overlaps(u["D"], x) for x in d)
            or any(overlaps(u["R"], x) for x in r)
        }
        require(affected, "Audit citation outside assigned units")
        removed.update(affected)
        rows.append(
            {
                "axis": issue["axis"],
                "before": d,
                "after": r,
                "restore": sorted(affected),
            }
        )
    text = "".join(
        source[slice(*u["D"])] if u["id"] in removed else rejected[slice(*u["R"])]
        for u in groups
    )
    kept = [
        u["id"]
        for u in groups
        if u["id"] not in removed and source[slice(*u["D"])] != rejected[slice(*u["R"])]
    ]
    return {
        "units": groups,
        "citations": rows,
        "kept": kept,
        "removed": sorted(removed),
        "text": text,
    }


def inventory():
    from scripts import prose_proxy_study as prior
    from scripts.prose_common import read_json
    from scripts.prose_proxy_results import locations
    from scripts.prose_proxy_review import texts
    from scripts.prose_sol_decisions import diagnostics
    from scripts.research_cases import local

    frozen = compare_local()
    inputs = prior.source_cases()
    sub = prior.completed(prior.ROOT, "salvage")
    controls = prior.completed(prior.ROOT, "control")
    cur = prior.completed(prior.ROOT, "curate")
    earlier = prior.completed(natural.ROOT, "natural")
    counts = Counter(earlier[r["id"]]["status"] for r in frozen["matches"])
    rows = []
    for d in frozen["demonstrations"]:
        key = next(k for k, row in inputs.items() if row["task"] == d["group"])
        v = texts(inputs[key], key, sub, controls)
        require(
            (v["D"], v["R"]) == (d["texts"]["D"], d["texts"]["R"]),
            "Wrong archive group",
        )
        proof = read_json(local(originals.AREA / originals.ARCHIVE, d["edits"]["R"]))
        require(proof.pop("receipt") == digest(proof), "Invalid source record")
        result = undo(
            v["D"], v["R"], proof["judge"]["story_audit"]["findings"]["introduced"]
        )
        t = result["text"]
        rows.append(
            {
                "name": d["name"],
                "task": d["group"],
                "addresses": d["edits"],
                "original_gate": proof["judge"]["gate"],
                "existing": d["archived"],
                "old_selection": v["S"] is not None,
                "premarked": len(locations(cur[key], v["D"])),
                "existing_seen_as": sorted(
                    k for k, val in v.items() if val == d["texts"]["H"]
                ),
                "restoration": result,
                "diagnostics": diagnostics(v["D"], t),
                "new_fidelity": None,
                "new_reader_vote": None,
                "promotion": False,
            }
        )
    return {
        "previous_matched_status": dict(counts),
        "cases": rows,
        "new_calls": 0,
        "purpose": "Host-only hindsight feasibility. Archived findings are available only here. No new validation, model input, training or promotion.",
        "bias": calls.BIAS,
    }


if __name__ == "__main__":
    data = inventory()
    calls.save("offline-reference", data, originals.AREA / "sol-calibration-01")
    for row in data["cases"]:
        print(
            row["name"],
            len(row["restoration"]["citations"]),
            len(row["restoration"]["kept"]),
            round(100 * row["diagnostics"]["edit"], 2),
            row["diagnostics"]["marker"]["count"],
            row["diagnostics"]["veto"],
            row["old_selection"],
            row["existing_seen_as"],
        )
