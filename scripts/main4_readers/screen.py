"""R1 sampling and closed decision rule. Generated projections have zero dispatch authority."""

from __future__ import annotations

from collections import Counter
from statistics import mean

import numpy as np
from scipy.optimize import linear_sum_assignment

from scripts.datasets.local_research.view import token
from scripts.main4.common import encode, require, sha
from scripts.main4_calibration import reading
from scripts.main4_readers.benchmark import summary
from scripts.main4_readers.evidence import judgment_loop
from scripts.research_split import BASE, LOCK, asset, norm, read_json
from scripts.sealed_exclusion import Exclusion

VERSION = "R1-paired-development-1"
SHORTCUTS = ("longer", "shorter", "marker", "style", "wqrm", "accept", "keep")


def assignment(candidates, n):
    """Minimum cost matching of exactly n disjoint real edges, using dummy rows/columns."""
    pos, neg = ([k for k in sorted(candidates) if candidates[k]["yes"] == y] for y in (True, False))
    m, t = len(pos), len(neg)
    require(min(m, t) >= n > 0, "Insufficient support")
    cost = np.zeros((m + t - n, m + t - n))
    cost[m:, t:] = np.inf
    for i, a in enumerate(pos):
        for j, b in enumerate(neg):
            p, q = candidates[a], candidates[b]
            cost[i, j] = (
                abs(p["ratio"] - q["ratio"])
                + abs(p["extent"] - q["extent"])
                + 0.2 * (p["consensus"] != q["consensus"])
                + 1e-10 * int(token((a, b))[:5], 16) / 16**5
            )
    pairs = [(pos[i], neg[j]) for i, j in zip(*linear_sum_assignment(cost)) if i < m and j < t]
    require(len(pairs) == n, "Matching failed")
    return pairs


def proposal(index, records):
    m = read_json(LOCK)["portfolio_acquisition"]
    examples = read_json(asset(m, "lamp", "Writing_Alignment/prompts/examples_to_use.json"))
    deny = {norm(x["paragraph"]) for items in examples.values() for x in items}
    previous = {r["key"] for r in read_json(BASE.parent / "rd-v2/bias-audit/results.json")["rows"]}
    blocked = {e.group for r, h, e in records.values() if r.locator in previous}
    require(len(blocked) == 24, "Old sample drift")
    check = Exclusion()
    used = set()
    pool = {"short": {}, "long": {}}
    counts = Counter()
    for key, (r, h, e) in sorted(records.items()):
        counts["all"] += 1
        if e.partition != "calibration" or not r.truth["fiction"] or not r.truth["byte_pair"]:
            continue
        counts["linked_fiction"] += 1
        if e.group in blocked or e.group in used or any(norm(t) in deny for t in r.texts):
            counts["seen"] += 1
            continue
        try:
            check.check(r.texts[:2])
        except ValueError:
            counts["source_screen"] += 1
            continue
        if h["ratio"] == 1:
            counts["same_length"] += 1
            continue
        index.check(r, "calibrate")
        used.add(e.group)
        stratum = "short" if h["ratio"] < 1 else "long"
        pool[stratum][key] = h
        counts[stratum + ("_preferred" if h["yes"] else "_worse")] += 1
    longer = min(3, counts["long_preferred"], counts["long_worse"])
    require(longer >= 2, "Insufficient expansion counterexamples")
    pairs = assignment(pool["short"], 12 - longer) + assignment(pool["long"], longer)
    keys = []
    for i, pair in enumerate(sorted(pairs, key=token)):
        keys.extend(pair[::-1] if int(token([VERSION, pair])[-1], 16) % 2 else pair)
    chosen = [records[k][1] for k in keys]
    base = summary(chosen)
    require(base["positives"] == 12 and base["groups"] == 24, "Mismatched strata")
    leader = max(base["methods"][k]["correct"] for k in SHORTCUTS)
    jobs = []
    # Keep IDs and answers only in host records. Separate file per projection.
    secret = []
    for i, k in enumerate(keys):
        r, h, e = records[k]
        d, a = r.texts[:2]
        first = (i // 2 + int(h["yes"])) % 2
        packets = reading.pair("", a, d)
        for order in (first, 1 - first):
            p = packets[order]
            require(
                set(p) == {"prompt", "schema"} and sha(encode(p)) not in {j["sha"] for j in jobs},
                "Ambiguous reading",
            )
            jobs.append(dict(sha=sha(encode(p)), packet=p))
        secret.append(dict(key=k, first=first, yes=h["yes"], group=e.group))
    require(
        Counter((x["first"], x["yes"]) for x in secret)
        == Counter({(o, y): 6 for o in (0, 1) for y in (True, False)}),
        "Position imbalance",
    )
    match = dict(
        agree_consensus=sum(
            records[a][1]["consensus"] == records[b][1]["consensus"] for a, b in pairs
        )
    )
    for name in ("ratio", "extent"):
        match[name] = mean(abs(records[a][1][name] - records[b][1][name]) for a, b in pairs)
    host = dict(
        version=VERSION,
        index=index.digest,
        reader=reading.VERSION,
        reference=leader,
        keys=secret,
        requests=[j["sha"] for j in jobs],
        authorized=0,
        model="gpt-6.2-sol",
        effort="medium",
        cap=48,
        wall_seconds=2400,
        repairs=0,
    )
    return (
        host,
        jobs,
        dict(binding=token(host), eligible=counts, match=match, rows=base, baseline=leader),
    )


def classify(a, b, items):
    """Items canonicalized back to candidate first, candidate second before scoring."""
    r = reading.reconcile("", a, b, items)
    failures = [v["problem"] for v in r["votes"] if v["problem"]]
    loops = sum(judgment_loop(i["response"], reading.VERSION) for i in items)
    return dict(
        raw=r["raw"],
        net="withhold" if loops else r["net"],
        orders=[v["raw"] for v in r["votes"]],
        faults=failures,
        shared=bool(r["shared"]),
        costs=[v["severity"] for v in r["votes"]],
        loops=loops,
    )


def decide(rows, baseline):
    require(0 <= baseline <= 24 and len(rows) <= 24, "Unknown budget")
    totals = Counter()
    for r in rows:
        q = "candidate" if r["yes"] else "other"
        totals[q] += 1
        totals[q + "_raw"] += r["raw"] == q
        totals[q + "_qualified"] += r["net"] == q
        totals["false"] += q == "other" and r["net"] == "candidate"
        totals["loops"] += r["loops"]
        totals["invalid"] += bool(
            set(r["faults"]) & {"unexpected_evidence", "cost_evidence", "invalid_evidence"}
        )
        totals["split"] += r["raw"] == "split"
        totals["withheld"] += r["net"] == "withhold"
    require(max(totals["candidate"], totals["other"]) <= 12, "Unknown strata")
    possible = 0
    reason = None
    for q in ("candidate", "other"):
        left = 12 - totals[q]
        possible += totals[q + "_qualified"] + left
        if totals[q + "_raw"] + left < 9 or totals[q + "_qualified"] + left < 7:
            reason = "direction"
    if possible <= baseline:
        reason = "baseline"
    if totals["candidate_qualified"] + (12 - totals["candidate"]) - totals["false"] < 6:
        reason = "net"
    if totals["false"] > 1:
        reason = "false_approval"
    if totals["invalid"] or totals["loops"] >= 2:
        reason = "measurement"
    totals["net_acceptance"] = totals["candidate_qualified"] - totals["false"]
    return dict(
        counts=dict(totals),
        unseen=24 - len(rows),
        stop=reason,
        decision="hold" if reason else "supervised_only" if len(rows) == 24 else "incomplete",
        promotion=False,
    )


def reconcile(host, packets, receipts, expected):
    """Score a contiguous prefix of complete pairs with no resubmissions. No transport."""
    from scripts.main4.forms import projected

    require(
        token(host) == expected
        and host["version"] == VERSION
        and host["reader"] == reading.VERSION
        and host["authorized"] == 0
        and len(host["requests"]) == len(packets) == 48
        and len(host["keys"]) == len({r["group"] for r in host["keys"]}) == 24
        and len(receipts) <= 48
        and len(receipts) % 2 == 0,
        "Invalid host plan or partial delivery",
    )
    require(len({x["session"] for x in receipts}) == len(receipts), "Cross-session contamination")
    rows = []
    table = Counter()
    for i in range(len(receipts) // 2):
        control = host["keys"][i]
        first = control["first"]
        require(type(first) is int and first in (0, 1), "Invalid order")
        pair = packets[2 * i : 2 * i + 2]
        items = receipts[2 * i : 2 * i + 2]
        for j, (packet, item) in enumerate(zip(pair, items)):
            require(
                sha(encode(packet)) == item["request"] == host["requests"][2 * i + j],
                "Receipt mismatch",
            )
        p = projected(pair[first])
        require(
            not p["preceding"] and pair[:: 1 - 2 * first] == reading.pair("", p["A"], p["B"]),
            "Order leak",
        )
        row = classify(p["A"], p["B"], items[:: 1 - 2 * first]) | {"yes": control["yes"]}
        rows.append(row)
        table[("edit_" if row["yes"] else "draft_") + row["net"]] += 1
        decision = decide(rows, host["reference"])
        require(not decision["stop"] or 2 * i + 2 == len(receipts), "Receipt after stop")
    return dict(decide(rows, host["reference"]), table=dict(table), diagnostics=rows)
