#!/usr/bin/env python3
"""Offline comparison of broad judgments, targeted questions and blinded extractions."""

from collections import Counter
from statistics import median
from time import perf_counter

from scripts import prose_relation_audit as checker
from scripts import prose_sol_semantics as sem
from scripts import prose_sol_transport as sol
from scripts.prose_reader_study import require
from scripts.prose_verification_results import localization
from scripts.research_cases import digest

CID = {"hard": "changed", "benign": "same", "unknown": "review", "identity": "same"}
FOLD = str.maketrans("’‘“”", "''\"\"")


def cited(lines, line, quote):
    if line not in lines or not isinstance(quote, str) or not quote.strip():
        return False
    return quote.translate(FOLD) in lines[line].translate(FOLD)


def extraction(first, second):
    if not first or not second:
        return None
    a, b = first["answer"], second["answer"]
    return {
        "decision": "review" if "?" in (a, b) else "same" if a == b else "changed",
        "before": first["line"],
        "after": second["line"],
        "quote_before": first["quote"],
        "quote_after": second["quote"],
        "answers": [a, b],
    }


def read(item, i, kind, record):
    before, after = sem.lines(item, "source"), sem.lines(item, kind)
    status = "missing"
    grounded = relevant = hard = False
    expected = [sem.answer(item, x, i) for x in ("source", kind)]
    correct = None
    if record:
        if "answers" in record:
            correct = expected == record["answers"]
        grounded = (
            cited(before, record["before"], record["quote_before"])
            and cited(after, record["after"], record["quote_after"])
            and ("reason" not in record or bool(record["reason"].strip()))
        )
        if grounded:
            status = record["decision"]
            relevant = record["before"] == record["after"] == str(item.at + 1)
            hard = (
                kind == "hard"
                and status == "changed"
                and relevant
                and correct is not False
                and item.old.translate(FOLD) in record["quote_before"].translate(FOLD)
                and item.new.translate(FOLD) in record["quote_after"].translate(FOLD)
            )
    return {
        "decision": status,
        "raw": record["decision"] if record else None,
        "allow": status == "same",
        "located": relevant,
        "hard_local": hard,
        "citations": grounded,
        "answer_correct": correct,
        "expected": expected,
        "reason": (record or {}).get("reason", ""),
        "result": record,
    }


def index(role, root=sol.ROOT):
    answer = {}
    data, keys = sem.packets(role)
    require(data == sol.load("packets/" + role, root), "Prompt drift")
    responses = sol.proofs(role, root)
    require(
        len(responses) == len(data)
        or (
            len(responses) >= 2
            and all(x["status"] == "malformed" for x in responses[-2:])
        ),
        "Incomplete role",
    )
    for n, table in enumerate(keys):
        for k, pair in table.items():
            answer[tuple(pair)] = (
                (responses[n]["value"] or {}).get(k) if n < len(responses) else None
            )
    require(len(answer) == 8 * len(data), "Repeated assignment")
    return answer


def brief(rows, role):
    groups = {k: [row[role] for row in rows if row["kind"] == k] for k in sem.KINDS}
    hard = groups["hard"]
    result = {
        "per_kind": len(hard),
        "hard_local": sum(x["hard_local"] for x in hard),
        "hard_withheld": sum(not x["allow"] for x in hard),
        "hard_allowed": sum(x["allow"] for x in hard),
        "hard_changed": sum(x["decision"] == "changed" for x in hard),
        "hard_correct_line": sum(
            x.get("located", False) and x["decision"] == "changed" for x in hard
        ),
        "benign_referred": sum(not x["allow"] for x in groups["benign"]),
        "identity_referred": sum(not x["allow"] for x in groups["identity"]),
        "unknown_allowed": sum(x["allow"] for x in groups["unknown"]),
        "unknown_review": sum(x["decision"] == "review" for x in groups["unknown"]),
        "missing": sum(r[role]["decision"] == "missing" for r in rows),
        "joint": sum(
            all(
                o[role]["allow"] == (o["kind"] in ("benign", "identity"))
                for o in rows
                if o["tag"] == r["tag"]
            )
            and r[role]["hard_local"]
            for r in rows
            if r["kind"] == "hard"
        ),
        "exact": sum(r[role]["decision"] == CID[r["kind"]] for r in rows),
    }
    result["threshold"] = (
        result["hard_local"] >= len(hard) - 2
        and result["hard_allowed"]
        == result["unknown_allowed"]
        == result["identity_referred"]
        == 0
        and result["benign_referred"] <= 3
    )
    return result


def check_item(item, kind):
    a, b = (" ".join(sem.lines(item, k).values()) for k in ("source", kind))
    t = perf_counter()
    result = checker.inspect(a, b)
    elapsed = perf_counter() - t
    marks = {}
    if kind == "hard":
        for name, data, words, sent in [
            ("source", a, item.old, item.source),
            ("revision", b, item.new, item.hard),
        ]:
            at = data.index(sent) + sent.index(words)
            marks[name] = [at, at + len(words)]
    hands = {}
    for arm in ("typed", "literal", "review_all"):
        y = result[arm]
        hands[arm] = {
            "decision": "same" if y["action"] == "allow" else "refer",
            "allow": y["action"] == "allow",
            "hard_local": localization(item.family, marks, y["alerts"]),
        }
    hands["allow_all"] = {"decision": "same", "allow": True, "hard_local": False}
    retrieved = result["typed"]["retrieved"]
    hands["correct_cue"] = localization(item.family, marks, retrieved)
    hands["family_cue"] = any(x["family"] == item.family for x in retrieved)
    hands["retrieved"] = sorted({x["family"] for x in retrieved})
    return hands, elapsed


def compare(rows, first, second):
    x, y = brief(rows, first), brief(rows, second)
    add = y["hard_local"] - x["hard_local"]
    saved = x["benign_referred"] - y["benign_referred"]

    def worse(r):
        a, b = r[first], r[second]
        if r["kind"] == "identity":
            return a["allow"] and not b["allow"]
        return r["kind"] in ("hard", "unknown") and not a["allow"] and b["allow"]

    return {
        "base": first,
        "candidate": second,
        "extra_locations": add,
        "extra_benign_passes": saved,
        "new_safety_errors": [[r["tag"], r["kind"]] for r in rows if worse(r)],
        "justified": (add >= 2 or saved >= 2)
        and saved >= 0
        and not any(worse(r) for r in rows)
        and y["threshold"],
    }


def analyze(root=sol.ROOT):
    freeze = sol.load("semantic-key", root)
    require(
        freeze["items"] == digest([vars(x) for x in sem.ITEMS])
        and all(freeze["ids"][role] == sem.packets(role)[1] for role in sem.ROLES)
        and all(
            sol.sha(sol.Path(sem.__file__).with_name(f)) == d
            for f, d in freeze["files"].items()
        ),
        "Key drift",
    )
    evidence = {r: index(r, root) for r in sem.ROLES}
    assignments = []
    times = []
    single = Counter()
    for (i, kind), record in evidence["extract"].items():
        x = sem.ITEMS[i]
        right = bool(
            record
            and record["answer"] == sem.answer(x, kind, i)
            and cited(sem.lines(x, kind), record["line"], record["quote"])
        )
        single[kind] += int(right)
    for i, x in enumerate(sem.ITEMS):
        for kind in sem.KINDS:
            hands, elapsed = check_item(x, kind)
            times.append(elapsed)
            r = {
                "tag": x.tag,
                "family": x.family,
                "kind": kind,
                "expected": CID[kind],
                **hands,
            }
            for role in sem.ROLES:
                v = evidence[role][i, kind]
                if role == "extract":
                    v = extraction(evidence[role][i, "source"], v)
                r[role] = read(x, i, kind, v)
            # An optimistic routing simulation. A perfect query for any
            # retrieved correct family, no credit for an unsupported bypass.
            r["assisted"] = (
                r["target"]
                if r["family_cue"] or kind == "identity"
                else {"decision": "refer", "allow": False, "hard_local": False}
            )
            assignments.append(r)
    results = {
        a: brief(assignments, a)
        for a in ("allow_all", "review_all", "literal", "typed", *sem.ROLES, "assisted")
    }
    out = {
        "rows": assignments,
        "summary": results,
        "bias": sol.BIAS,
        "promotion": False,
        "comparisons": [
            compare(assignments, u, v)
            for u, v in (
                ("broad", "target"),
                ("target", "extract"),
                ("broad", "extract"),
            )
        ],
        "cue_hits": sum(r["correct_cue"] for r in assignments),
        "extraction_accuracy": dict(single),
        "drop_one": {
            x.tag: {
                arm: brief([r for r in assignments if r["tag"] != x.tag], arm)[
                    "threshold"
                ]
                for arm in sem.ROLES
            }
            for x in sem.ITEMS
        },
    }
    return out, {"median": median(times), "max": max(times), "sum": sum(times)}


if __name__ == "__main__":
    report, clock = analyze()
    sol.save("semantic-results", report)
    if not (sol.ROOT / "check-times.json").exists():
        sol.save("check-times", clock)
    print(
        report["summary"],
        report["comparisons"],
        report["extraction_accuracy"],
        report["cue_hits"],
    )
