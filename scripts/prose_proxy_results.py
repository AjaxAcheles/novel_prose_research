#!/usr/bin/env python3
"""Offline reconciliation and conservative paired decisions. No model execution."""

from collections import Counter
from difflib import SequenceMatcher

from scripts import prose_proxy_study as study
from scripts.prose_proxy_edits import align, choose_groups
from scripts.prose_proxy_local import LocalStudy
from scripts.prose_proxy_review import agreements, direction, texts
from scripts.prose_reader_study import require
from scripts.research_cases import digest

SAFE = {"identity", "clean", "nuance", "inherited"}


def hashpair(left, right):
    return digest(sorted([digest(left), digest(right)]))


def locations(curator, source):
    if not curator or curator.get("category") == "insufficient":
        return []
    sites = []
    for i in [1, 2]:
        q = curator[f"anchor{i}"]
        if not q.strip() or source.count(q) != 1 or not curator[f"problem{i}"].strip():
            continue
        pos = source.index(q)
        sites.append((pos, pos + len(q)))
    if len(sites) < 2 or max(p[0] for p in sites) < min(p[1] for p in sites):
        return []
    return sites


def two_sites(record, ids, source, versions, curator):
    """Trace changed region IDs back to the two locked source anchors."""
    sites = locations(curator, source)
    if not sites or len(set(ids)) != 2:
        return False
    reference = digest(source)
    index = (
        record["output_ids"].index(reference)
        if reference in record["output_ids"]
        else 0
    )
    column = ("D", "R")[index]
    text = next(
        t
        for t in versions.values()
        if t is not None and digest(t) == record["output_ids"][index]
    )
    bounds = [s[column] for s in record["spans"] if s["id"] in ids]
    if source != text:
        # S/R or S/F has no original in the display. Map back through the
        # frozen sentence alignment, and refuse two sites in one block.
        mapping = align(source, text)
        mapped = []
        for lo, hi in bounds:
            matches = [v["D"] for v in mapping if lo < v["R"][1] and hi > v["R"][0]]
            if not matches:
                return False
            mapped.append((matches[0][0], matches[-1][1]))
        bounds = mapped
    return (
        len(bounds) == 2
        and bounds[0][1] <= bounds[1][0]
        and all(
            lo < end and hi > start
            for (lo, hi), (start, end) in zip(bounds, sorted(sites), strict=True)
        )
    )


def grounded(record, winner, versions, curator):
    note = record.get("note")
    if not note or note["prefer"] not in record["names"]:
        return "unknown"
    winner_id = record["output_ids"][record["names"].index(note["prefer"])]
    if (
        winner_id != digest(versions[winner])
        or note["offsetting_loss"] != "no"
        or note["scope"] == "neither"
    ):
        return "unknown"
    indices = [note["id1"], note["id2"]]
    if indices[0] not in record["changed"] or not note["effect1"].strip():
        return "unknown"
    if (
        note["scope"] == "scene"
        and indices[1] in record["changed"]
        and note["effect2"].strip()
        and two_sites(record, indices, versions["D"], versions, curator)
    ):
        return "material"
    if note["scope"] == "scene" and not locations(curator, versions["D"]):
        return "unmapped"
    return "local"


def assess(contrast, versions, reads, facts, traces, curator):
    a, b = contrast
    left, right = versions[a], versions[b]
    votes = [direction(ballot, contrast) for ballot in reads]

    def status(t):
        if t is None:
            return "missing"
        return "identity" if t == versions["D"] else facts[digest(t)]["status"]

    x, y = status(left), status(right)
    result = {"first": votes, "safety": [x, y], "grounding": []}

    def outcome(kind, local, material):
        return {**result, "reason": kind, "local": local, "material": material}

    if left is None or right is None:
        return outcome("missing", "U", "U")
    if left == right:
        code = "A" if b == "D" else "I"
        return outcome("same text", code, code)
    if votes[0] == votes[1] and votes[0] in ("left", "right"):
        winner = a if votes[0] == "left" else b
        result["grounding"] = [
            grounded(t[hashpair(left, right)], winner, versions, curator)
            for t in traces
        ]
    if x == "hard" and y in SAFE:
        return outcome("introduced harm", "L", "L")
    if x not in SAFE or y not in SAFE:
        return outcome("unresolved or unsafe comparator", "U", "U")
    if votes == ["tie", "tie"]:
        return outcome("tie", "T", "T")
    if not result["grounding"]:
        return outcome("split or missing vote", "U", "U")
    if "unknown" in result["grounding"]:
        return outcome("unsupported", "U", "U")
    code = "W" if votes[0] == "left" else "L"
    if result["grounding"] == ["material", "material"]:
        return outcome("material", code, code)
    if "unmapped" in result["grounding"]:
        return outcome("missing source map", code, "U")
    return outcome("local only", code, "T")


def tally(rows, pair, level="material", *, actual=False):
    c = Counter(
        r["pairs"][pair][level]
        for r in rows
        if pair in r["pairs"] and not (actual and r["fallback"])
    )
    n = c.total()
    return {
        "n": n,
        **{k: c[k] for k in "WLTAIU"},
        "low": c["W"] - c["L"] - c["U"],
        "high": c["W"] - c["L"] + c["U"],
    }


def summarize(rows):
    wins = [x for x in rows if x["recovery"]]
    return {
        "recoveries": len(wins),
        "categories": sorted({x["category"] for x in wins}),
        "counts": {
            k: {level: tally(rows, k, level) for level in ("material", "local")}
            for k in study.CONFIG["reader_pairs"]
        },
        "focused_real": tally(rows, "SF", actual=True),
    }


def validate(root):
    require(study.completed(root, "protocol") == study.CONFIG, "Protocol drift")
    stages = {n: study.completed(root, n) for n in study.ROLES}
    cases = study.source_cases()
    ledger = LocalStudy(root, study.CONFIG)
    entries = ledger.verify()
    require(
        {f.stem for f in (root / "receipts").glob("*.json")} == set(entries),
        "Orphan receipt",
    )
    require(len(entries) <= study.CONFIG["max_calls"], "Exceeded limit")
    for role in study.ROLES:
        expected = {k for k, v in cases.items() if role != "control" or v["control"]}
        require(set(stages[role]) == expected, "Study omission")
    used = set()

    class Replay:
        def __init__(self):
            self.root = root

        def call(self, route, role, unit, *args, **kwargs):
            slot = digest([role, unit])
            require(
                slot in entries and slot not in used, "Unknown or duplicated request"
            )
            used.add(slot)
            return ledger.call(route, role, unit, *args, **kwargs)

    replay = Replay()
    for name, (tag, _) in study.ROLES.items():
        route = {"tag": tag, "digest": study.PINS[tag]}
        if name in ("curate", "salvage", "control"):
            data = study.generation(replay, route, name, cases)
        else:
            data = study.review_stage(replay, route, name, cases)
        require(data == stages[name], "Nonreproducible assessment")
    require(used == set(entries), "Unaccounted calls")
    return stages, cases, entries


def analysis(root):
    stages, cases, entries = validate(root)
    rows = []
    strict = []
    for key, case in cases.items():
        versions = texts(case, key, stages["salvage"], stages["control"])
        chosen = stages["salvage"][key]
        if chosen.get("decision"):
            require(
                choose_groups(
                    versions["D"], versions["R"], chosen["spans"], chosen["decision"]
                )
                == chosen,
                "Reconstruction failed",
            )
        reads = [stages[r][key] for r in ("read1", "read2")]
        require(reads[0]["display"] == reads[1]["display"][::-1], "Orders not reversed")
        traces = [stages[r][key] for r in ("trace1", "trace2")]
        for rec in traces:
            require(
                set(rec) == set(agreements(versions, *reads)), "Unexpected attribution"
            )
        facts = stages["fidelity"][key]
        curator = stages["curate"][key]
        pairs = {
            c: assess(c, versions, reads, facts, traces, curator)
            for c in study.CONFIG["reader_pairs"]
            if c[0] in versions
        }
        proper = chosen["proper"]
        recovery = (
            proper
            and pairs["SD"]["material"] == "W"
            and (pairs["RD"]["safety"][0] == "hard" or pairs["SR"]["local"] == "W")
        )
        changes = {}
        for k, v in versions.items():
            if v is None:
                continue
            norm = lambda text: " ".join(text.split())
            changes[k] = round(
                100
                * (
                    1
                    - SequenceMatcher(
                        None, norm(versions["D"]), norm(v), autojunk=False
                    ).ratio()
                ),
                5,
            )
        rows.append(
            {
                "case": key,
                "task": case["task"],
                "category": curator["category"] if curator else "missing",
                "sites": len(locations(curator, versions["D"])),
                "fallback": case["fallback"],
                "control": case["control"],
                "proper": proper,
                "recovery": recovery,
                "pairs": pairs,
                "edits": changes,
            }
        )
        strict_reads = [r if r["strict"] else {**r, "ballot": None} for r in reads]
        strict_pairs = {
            c: assess(c, versions, strict_reads, facts, traces, curator) for c in pairs
        }
        strict.append(
            {
                **rows[-1],
                "pairs": strict_pairs,
                "recovery": bool(
                    proper
                    and strict_pairs["SD"]["material"] == "W"
                    and (
                        strict_pairs["RD"]["safety"][0] == "hard"
                        or strict_pairs["SR"]["local"] == "W"
                    )
                ),
            }
        )
    usage = Counter(v["request"]["role"] for v in entries.values())
    result = {
        "status": "exploratory",
        "bias": study.BIAS,
        "promotion": False,
        "confirmed": False,
        "call_counts": dict(usage),
        "pending": 0,
        "summary": summarize(rows),
        "strict_complete_ballots": summarize(strict),
        "rows": rows,
        "drop_one": {z["case"]: summarize([r for r in rows if r != z]) for z in rows},
    }
    return result


if __name__ == "__main__":
    results = analysis(study.ROOT)
    study.snapshot(study.ROOT, "results", results)
    print(results["call_counts"], results["summary"])
