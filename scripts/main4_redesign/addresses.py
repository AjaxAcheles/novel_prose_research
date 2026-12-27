"""Matched-unit lower bounds, and the difference between valid syntax and intended text."""

from collections import Counter
from dataclasses import replace

import numpy as np

from scripts.main4 import alignment, expression, scenes
from scripts.main4_redesign import codec as c
from scripts.main4_redesign.common import check, controls, data, freeze, require, size


def payloads(src, dst, k=3):
    """Maximum weight of copied target symbols, with at most k interrupted runs.

    The closed state ends on a matching symbol (or the empty source and target).
    The open state consumes a source or a target unit at zero reward. A match
    then closes it. A prefix maximum over target positions absorbs arbitrary
    insertions, and rows keep the last deletion position. No syntax costs.
    """
    require(
        type(k) is int and 1 <= k <= 6 and len(src) * len(dst) < 100_000_000, "Unexpected cost grid"
    )
    a = {w: i for i, w in enumerate(dict.fromkeys(src + dst))}
    codes = np.array([a[w] for w in dst], dtype=np.int32)
    weight = np.array(list(map(size, dst)), dtype=np.int32)
    m = len(dst)
    total = int(weight.sum())
    require(total < c.INF, "Too much material")
    inf = -c.INF
    # best[b,j] = copied weight using at most b replacements.
    best = np.full((k + 1, m + 1), inf, dtype=np.int32)
    best[:, 0] = 0
    best[1:] = 0
    opened = np.full((k, m + 1), inf, dtype=np.int32)
    opened[:, 1:] = 0
    free = np.zeros(m + 1, dtype=np.int32)
    for t in src:
        equal = codes == a[t]
        # Longest weighted common subsequence for unlimited copying.
        np.maximum.accumulate(np.where(equal, free[:-1] + weight, free[1:]), out=free[1:])
        # A deletion here, then arbitrary insertions. A newly opened
        # insertion after a matching symbol is handled by the second pass.
        np.maximum(opened, best[:-1], out=opened)
        match = np.where(equal, best[:, :-1] + weight, inf)
        best[0, 0] = inf
        best[0, 1:] = match[0]
        for b in range(k):
            np.maximum(opened[b, 1:], best[b, :-1], out=opened[b, 1:])
            np.maximum.accumulate(opened[b], out=opened[b])
            np.maximum(match[b + 1], opened[b, 1:], out=best[b + 1, 1:])
    return {"capped": total - int(best[-1, -1]), "unlimited": total - int(free[-1])}


def shoulders(src, op):
    return [
        src[op.start - 1] if op.start else None,
        src[op.start + op.count] if op.start + op.count < len(src) else None,
    ]


def perturb(sc, target, ops):
    src = c.units(sc["draft"])
    require(c.assemble(src, ops) == target, "Bad baseline plan")
    expected = expression.QUOTES.findall(sc["draft"])
    known = alignment.risks(sc["draft"])
    witnesses = [shoulders(src, o) for o in ops]
    stats = Counter()
    stats["records"] = len(ops)
    stats["framed"] = size({"text": c.serialize(ops)})
    stats["with_witnesses"] = size({"text": c.serialize(ops), "context": witnesses})
    for n, op in enumerate(ops):
        for field in ("start", "count"):
            for change in (-1, 1):
                stats["attempted_mutations"] += 1
                new = replace(op, **{field: getattr(op, field) + change})
                output = ops[:n] + [new] + ops[n + 1 :]
                try:
                    shifted = c.assemble(src, output)
                except ValueError:
                    stats["invalid"] += 1
                    continue
                if shifted == target:
                    stats["equivalent"] += 1
                    continue
                stats["wrong"] += 1
                same = shoulders(src, new) == witnesses[n]
                stats["wrong_with_witness_match"] += same
                if not scenes.locks_ok(sc, shifted) or expected != expression.QUOTES.findall(
                    shifted
                ):
                    continue
                stats["wrong_intact_locks_quotes"] += 1
                if alignment.risks(shifted) - known:
                    continue
                stats["wrong_also_pass_surface"] += 1
                stats["wrong_even_with_witnesses"] += same
    require(
        stats["wrong"] + stats["equivalent"] + stats["invalid"] == 4 * len(ops), "Missing fault"
    )
    return dict(stats)


def execute(verify=False):
    check()
    results = []
    for sid, sc, compact, broad, _ in controls():
        old = data(f"representation/case-{sid}.json")["variants"]
        for version, target in (("broad", broad), ("compact", compact)):
            src = sc["draft"]
            record = old[version]
            attached = record["methods"]["attached"]
            bounds = {}
            for key, method in (("unicode", list), ("attached", c.units)):
                bounds[key] = payloads(method(src), method(target))
            require(bounds["attached"]["unlimited"] == attached["copy_floor"], "Surface mismatch")
            if version == "broad":
                require(
                    bounds["unicode"]["capped"] == record["relaxed_three"], "Code-point mismatch"
                )
            plans = c.bounded(c.units(src), c.units(target), limits=(3,))
            tests = {}
            for cap, (amount, ops) in plans.items():
                require(amount == attached["costs"][cap]["raw_wire"], "Different optimum")
                tests[cap] = perturb(sc, target, ops)
            results.append({"id": sid, "variant": version, "minima": bounds, "faults": tests})
    totals = {}
    for version in ("broad", "compact"):
        subset = [r for r in results if r["variant"] == version]
        totals[version] = {}
        for area in ("minima", "faults"):
            totals[version][area] = {}
            for metric in subset[0][area]:
                counts = Counter()
                for r in subset:
                    counts.update(r[area][metric])
                totals[version][area][metric] = dict(counts)
    freeze(
        "representation/address-challenge.json",
        {"totals": totals, "cases": results, "error_rate_estimate": None},
        verify,
    )
    return totals


if __name__ == "__main__":
    print(execute())
