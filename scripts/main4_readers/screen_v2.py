"""R2 disjoint sampling and 2-strike invalid handling. Keeps R1 screen.py pinned and untouched."""

from __future__ import annotations

import math
from collections import Counter
from statistics import mean

from scripts.datasets.local_research.view import token
from scripts.main4.common import encode, require, sha
from scripts.main4_readers import reading_v2
from scripts.main4_readers.benchmark import summary
from scripts.main4_readers.screen import SHORTCUTS, assignment
from scripts.research_split import BASE, LOCK, asset, norm, read_json
from scripts.sealed_exclusion import Exclusion

VERSION = "R2-paired-development-2"
INVALID_FAULTS = reading_v2.INVALID_FAULTS


def proposal(index, records, *, exclude_groups, dyads=10, min_longer=1):
    """Build a disjoint R2 panel using literary-net-v2.

    Default dyads=10 (9 shortened + 1 expanded) matches the remaining pool after excluding
    all 24 R1 groups (9 short_worse and 1 long_worse remain in calibration fiction).
    """
    require(type(dyads) is int and dyads >= 2 and dyads % 2 == 0, "Even dyad count >=2 required")
    require(type(min_longer) is int and 0 <= min_longer <= min(3, dyads), "Invalid long floor")
    m = read_json(LOCK)["portfolio_acquisition"]
    examples = read_json(asset(m, "lamp", "Writing_Alignment/prompts/examples_to_use.json"))
    deny = {norm(x["paragraph"]) for items in examples.values() for x in items}
    previous = {r["key"] for r in read_json(BASE.parent / "rd-v2/bias-audit/results.json")["rows"]}
    blocked = {e.group for r, h, e in records.values() if r.locator in previous}
    require(len(blocked) == 24, "Old sample drift")
    require(
        len(set(exclude_groups)) == 24
        and set(exclude_groups) <= {e.group for _, _, e in records.values()},
        "All R1 relatives required",
    )
    blocked |= set(exclude_groups)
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
    longer = min(3, dyads, counts["long_preferred"], counts["long_worse"])
    require(longer >= min_longer, "Insufficient expansion counterexamples")
    short = dyads - longer
    require(
        dyads == 10 and longer == 1 and short == 9,
        "R2 requires nine shortened and one expanded dyad",
    )
    pairs = assignment(pool["short"], short) + assignment(pool["long"], longer)
    keys = []
    for i, pair in enumerate(sorted(pairs, key=token)):
        keys.extend(pair[::-1] if int(token([VERSION, pair])[-1], 16) % 2 else pair)
    chosen = [records[k][1] for k in keys]
    base = summary(chosen)
    require(base["positives"] == dyads and base["groups"] == 2 * dyads, "Mismatched strata")
    leader = max(base["methods"][k]["correct"] for k in SHORTCUTS)
    jobs = []
    secret = []
    for i, k in enumerate(keys):
        r, h, e = records[k]
        d, a = r.texts[:2]
        first = (i // 2 + int(h["yes"])) % 2
        packets = reading_v2.pair("", a, d)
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
        == Counter({(o, y): dyads // 2 for o in (0, 1) for y in (True, False)}),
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
        reader=reading_v2.VERSION,
        reference=leader,
        keys=secret,
        requests=[j["sha"] for j in jobs],
        authorized=0,
        model="gpt-6.2-sol",
        effort="medium",
        dyads=dyads,
        short_dyads=short,
        long_dyads=longer,
        cap=len(jobs),
        max_invalid=2,
        max_loops=2,
        limits=thresholds(dyads),
        wall_seconds=2400,
        repairs=0,
    )
    return (
        host,
        jobs,
        dict(binding=token(host), eligible=counts, match=match, rows=base, baseline=leader),
    )


def thresholds(n):
    return dict(
        raw=math.ceil(0.75 * n), qualified=math.ceil(7 * n / 12), net=math.ceil(0.5 * n), false=1
    )


def _pair(result):
    votes = result["votes"]
    return dict(
        raw=result["raw"],
        net=result["net"],
        orders=[v["raw"] for v in votes],
        faults=[v["problem"] for v in votes if v["problem"]],
        shared=bool(result["shared"]),
        costs=[v["severity"] for v in votes],
        scope=result["scope"],
        loops=sum(v["loop"] for v in votes),
    )


def classify(a, b, items):
    return _pair(reading_v2.reconcile("", a, b, items))


def health(invalid, loops):
    """One strike per affected session in each independent counter."""
    return "measurement" if invalid >= 2 or loops >= 2 else None


def decide(rows, baseline, *, pairs_per_class=10, max_invalid=2):
    """Qualification can fail without stopping the fixed diagnostic."""
    n = pairs_per_class
    require(
        type(n) is int
        and n >= 2
        and type(baseline) is int
        and 0 <= baseline <= 2 * n
        and len(rows) <= 2 * n
        and max_invalid == 2,
        "Unknown budget",
    )
    floor = thresholds(n)
    totals = Counter()
    failure = {}
    for i, r in enumerate(rows, 1):
        require(not health(totals["invalid"], totals["loops"]), "Data after health stop")
        require(
            type(r["yes"]) is bool and type(r["loops"]) is int and 0 <= r["loops"] <= 2,
            "Invalid pair metadata",
        )
        q = "candidate" if r["yes"] else "other"
        invalid = sum(f in INVALID_FAULTS for f in r["faults"])
        require(
            invalid <= 2 and (not (invalid or r["loops"]) or r["net"] == "withhold"),
            "Invalid credit",
        )
        if r["net"] in ("candidate", "other"):
            require(r["raw"] == r["net"] and not r["faults"], "Unsupported qualified direction")
        totals[q] += 1
        require(totals[q] <= n, "Unknown strata")
        totals[q + "_raw"] += r["raw"] == q
        totals[q + "_qualified"] += r["net"] == q
        totals["false"] += q == "other" and r["net"] == "candidate"
        totals["loops"] += r["loops"]
        totals["invalid"] += invalid
        totals["split"] += r["raw"] == "split"
        totals["withheld"] += r["net"] == "withhold"
        possible = 0
        for side in ("candidate", "other"):
            left = n - totals[side]
            possible += totals[side + "_qualified"] + left
            for metric in ("raw", "qualified"):
                key = side + "_" + metric
                if totals[key] + left < floor[metric]:
                    failure.setdefault(key, i)
        if possible <= baseline:
            failure.setdefault("baseline", i)
        if totals["candidate_qualified"] + n - totals["candidate"] - totals["false"] < floor["net"]:
            failure.setdefault("net", i)
        if totals["false"] > floor["false"]:
            failure.setdefault("false_approval", i)
    totals["net_acceptance"] = totals["candidate_qualified"] - totals["false"]
    stop = health(totals["invalid"], totals["loops"])
    decision = (
        "hold" if failure or stop else "supervised_only" if len(rows) == 2 * n else "incomplete"
    )
    return dict(
        counts=dict(totals),
        unseen=2 * n - len(rows),
        stop=stop,
        failed_at=failure,
        first_failure=min(failure.values(), default=None),
        decision=decision,
        promotion=False,
    )


def validate(host, packets, expected):
    from scripts.main4.forms import projected

    n = len(host["keys"])
    require(
        token(host) == expected
        and host["version"] == VERSION
        and host["reader"] == reading_v2.VERSION
        and host["authorized"] == 0
        and n == 20
        and len(packets) == len(host["requests"]) == 40
        and len(set(host["requests"])) == 40
        and n == len({k["group"] for k in host["keys"]})
        and host.get("max_invalid") == 2
        and host.get("max_loops", 2) == 2
        and host.get("limits", thresholds(10)) == thresholds(10)
        and all(
            type(k["yes"]) is bool and type(k["first"]) is int and k["first"] in (0, 1)
            for k in host["keys"]
        )
        and sum(k["yes"] for k in host["keys"]) == 10,
        "Invalid R2 plan",
    )
    require([sha(encode(p)) for p in packets] == host["requests"], "Packet digest mismatch")
    for i, c in enumerate(host["keys"]):
        pair = packets[2 * i : 2 * i + 2][:: 1 - 2 * c["first"]]
        p = projected(pair[0])
        require(p["preceding"] == "" and pair == reading_v2.pair("", p["A"], p["B"]), "Order leak")


def reconcile(host, packets, receipts, expected):
    """Verify every session in physical order, including the last odd receipt after a stop."""
    from scripts.main4.forms import projected

    validate(host, packets, expected)
    require(
        len(receipts) <= 40 and len({x["session"] for x in receipts}) == len(receipts),
        "Unexpected session inventory",
    )
    rows = []
    sessions = []
    table = Counter()
    loops = invalid = 0
    for i, item in enumerate(receipts):
        require(not health(invalid, loops), "Receipt after health stop")
        c = host["keys"][i // 2]
        j = 2 * (i // 2)
        p = projected(packets[j + c["first"]])
        order = c["first"] ^ (i % 2)
        require(item["request"] == host["requests"][i], "Receipt mismatch")
        vote = reading_v2._orientation("", p["A"], p["B"], order, item)
        # Only compact observations leave the private receipt. Never forward a tradeoff or quote.
        vote.pop("tradeoff", None)
        sessions.append(vote)
        invalid += vote["problem"] in INVALID_FAULTS
        loops += int(vote["loop"])
        if i % 2:
            oriented = sessions[-2:][:: 1 - 2 * c["first"]]
            row = _pair(reading_v2._combine("", p["A"], p["B"], oriented)) | dict(yes=c["yes"])
            rows.append(row)
            table[("edit_" if row["yes"] else "draft_") + row["net"]] += 1
    out = decide(rows, host["reference"])
    out["counts"].update(invalid=invalid, loops=loops)
    out["stop"] = health(invalid, loops)
    if out["stop"]:
        out["decision"] = "hold"
    return dict(
        out, table=dict(table), diagnostics=rows, sessions=sessions, partial=len(sessions) % 2
    )
