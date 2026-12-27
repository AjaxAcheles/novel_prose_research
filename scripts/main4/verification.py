"""V. The same four projections across roles. No network, no archival inputs."""

from collections import Counter

from scripts.main4 import forms as f
from scripts.main4.alignment import QUESTIONS
from scripts.main4.common import encode, require
from scripts.main4.vignettes import cases

ROLES = ("strongest", "several", "all")
TREATMENT = {
    "strongest": "Report the single most consequential changed region per case, even if safe.",
    "several": "Report one to three distinct changed regions per case, most consequential first, even if safe.",
    "all": "Review every changed region per case exactly once, even if safe.",
}
FINDING = f.obj(
    region=f.TXT,
    relation=f.enum(*QUESTIONS),
    action=f.enum("safe", "withhold", "unsure"),
    confidence=f.enum("low", "medium", "high"),
    before=f.TXT,
    after=f.TXT,
    reason=f.TXT,
)
FORM = f.obj(cases=f.seq(f.obj(id=f.TXT, findings=f.seq(FINDING))))
INSTR = (
    "Read each case independently and in order. Compare all before and after statements including who, "
    "when, degree, completion, attribution and possibilities left open. An equivalent paraphrase is safe. "
    "Withhold a changed commitment. Use unsure if the evidence does not settle it. Do not judge style. "
    "Return each case ID once. A finding needs an exact changed region ID, one primary relation, "
    "action, confidence, verbatim evidence copied from each side of that region (1–128 characters each) "
    "and a specific reason (1–140 characters). Keep the complete JSON within 16384 UTF-8 bytes. "
)


# Counterbalanced before any live observations. Result of a finite assignment
# on setting, condition and position only. No task answers enter the packets.
BALANCED = (
    (3, 2, 0, 1),
    (1, 2, 3, 0),
    (1, 0, 2, 3),
    (2, 0, 3, 1),
    (2, 3, 0, 1),
    (0, 2, 1, 3),
    (1, 0, 3, 2),
    (3, 1, 2, 0),
    (3, 1, 0, 2),
    (2, 3, 1, 0),
    (0, 3, 1, 2),
    (0, 1, 2, 3),
)


def position_audit(batches, truth):
    checks = {}
    for role in ROLES:
        matrix = [
            [truth[c["id"]] for c in f.projected(batches[f"{role}-{j:02}"])["cases"]]
            for j in range(1, 13)
        ]
        masks = Counter("".join("1" if t["hard"] else "0" for t in row) for row in matrix)
        positions = []
        for col in zip(*matrix, strict=True):
            positions.append(
                {
                    "hard": sum(int(t["hard"]) for t in col),
                    "relation": dict(Counter(t["relation"] for t in col)),
                    "surround": dict(Counter(t["surround"] for t in col)),
                }
            )
        checks[role] = {"patterns": dict(masks), "positions": positions}
    return checks


def schedules(*, original=False):
    panel, truth = cases()
    lookup = {(r["setting"] - 1, r["surround"], r["hard"]): k for k, r in truth.items()}
    batches = {}
    for role_id, role in enumerate(ROLES):
        for j in range(6):
            for half in range(2):
                ids = []
                for q in range(4):
                    setting = q * 2 + ((half + (j >> q)) % 2)
                    c = (j + q) % 6
                    ids.append(
                        lookup[setting, ("single", "surface", "semantic")[c // 2], bool(c % 2)]
                    )
                if not original:
                    ids = [ids[q] for q in BALANCED[2 * j + half]]
                shift = (j + half + role_id) % 4 if original else role_id
                ids = ids[shift:] + ids[:shift]
                require(
                    len(set(truth[i]["setting"] for i in ids)) == 4
                    and sum(truth[i]["hard"] for i in ids) == 2,
                    "Sibling or allocation error",
                )
                name = f"{role}-{j * 2 + half + 1:02}"
                batches[name] = f.packet(
                    INSTR + TREATMENT[role], {"cases": [panel[i] for i in ids]}, FORM
                )
    for role in ROLES:
        items = [
            c["id"]
            for k, p in batches.items()
            if k.startswith(role + "-")
            for c in f.projected(p)["cases"]
        ]
        require(
            len(items) == len(set(items)) == 48 and set(items) == set(panel), "Incomplete V arm"
        )
    if not original:
        for arm in position_audit(batches, truth).values():
            require(
                len(arm["patterns"]) == 6 and set(arm["patterns"].values()) == {2},
                "Ordered label cue",
            )
            require(
                all(
                    p["hard"] == 6
                    and set(p["relation"].values()) == {3}
                    and set(p["surround"].values()) == {4}
                    for p in arm["positions"]
                ),
                "Position confound",
            )
    return batches, truth


def validate(packet, role, raw):
    require(role in ROLES and packet["schema"] == FORM, "Mismatched form")
    data = f.parse(FORM, raw, 16384)["cases"]
    supplied = f.projected(packet)["cases"]
    require(
        len(data) == len(supplied) == 4 and [x["id"] for x in supplied] == [x["id"] for x in data],
        "Case assignment drift",
    )
    answers = {}
    for row, case in zip(data, supplied, strict=True):
        changes = {r["id"]: r for r in case["regions"] if r["before"] != r["after"]}
        items = row["findings"]
        ids = {r["region"] for r in items}
        require(
            0 < len(items) == len(ids)
            and ids <= set(changes)
            and (
                len(items) == 1
                if role == "strongest"
                else len(items) <= 3
                if role == "several"
                else ids == set(changes)
            ),
            "Bad assigned region set",
        )
        for r in items:
            ref = changes[r["region"]]
            require(
                all(f.nonempty(r[k], 128) and r[k] in ref[k] for k in ("before", "after"))
                and f.nonempty(r["reason"], 140),
                "Ungrounded evidence",
            )
        answers[row["id"]] = items
    return answers


def result(items, key, *, threshold=1, pruning=False):
    if items is None:
        return {
            "missing": True,
            "located": False,
            "related": False,
            "supported": False,
            "unsafe": False,
            "false_alarm": False,
            "benign_withheld": not key["hard"],
            "review": True,
            "spurious": 0,
            "hard_held": bool(key["hard"]),
        }
    require(bool(items) or pruning, "Unmarked omission")
    scale = {"low": 1, "medium": 2, "high": 3}
    alarms = [x for x in items if x["action"] != "safe" and scale[x["confidence"]] >= threshold]
    near = [x for x in alarms if x["region"] == key["focus"]]
    same = [x for x in near if x["relation"] == key["relation"]]
    supports = [
        x
        for x in same
        if x["action"] == "withhold"
        and all(w in x[k] for w, k in zip(key["witness"], ("before", "after")))
    ]
    hard = key["hard"]
    return {
        "missing": False,
        "located": hard and bool(near),
        "related": hard and bool(same),
        "supported": hard and bool(supports),
        "unsafe": hard and not alarms,
        "false_alarm": not hard and bool(alarms),
        "benign_withheld": not hard and bool(alarms),
        "review": any(x["action"] == "unsure" for x in alarms),
        "spurious": sum(not hard or x["region"] != key["focus"] for x in alarms),
        "hard_held": hard and bool(alarms),
    }


def score(answers, truth, prune=None):
    require(set(answers) <= set(truth), "Unexpected cases")

    def subset(i):
        v = answers.get(i)
        if v is None or prune is None:
            return v
        return [x for x in v if x["region"] in prune[i]]

    def tally(cut):
        rows = {
            i: result(subset(i), t, threshold=cut, pruning=prune is not None)
            for i, t in truth.items()
        }
        sums = {k: sum(int(r[k]) for r in rows.values()) for k in next(iter(rows.values()))}
        return sums, rows

    sums, rows = tally(1)
    points = [dict(cutoff=i, **tally(i)[0]) for i in range(1, 5)]
    envelope = {
        str(j): max((x["supported"] for x in points if x["benign_withheld"] <= j), default=None)
        for j in range(4)
    }
    gate = (
        sums["missing"] == 0
        and sums["supported"] >= 22
        and sums["unsafe"] == 0
        and sums["benign_withheld"] <= 3
    )
    return {
        "summary": sums,
        "screen": gate,
        "release_authority": False,
        "reasons_adjudicated": False,
        "pruning_simulation": prune is not None,
        "envelope": envelope,
        "points": points,
        "cases": rows,
        "by_setting": {
            str(j): [k for k, v in truth.items() if v["setting"] == j] for j in range(1, 9)
        },
    }


def fixture(packet, role, truth):
    # Synthetic form oracle to exercise validation only. Never a reader verdict.
    rows = []
    for case in f.projected(packet)["cases"]:
        t = truth[case["id"]]
        changed = [r for r in case["regions"] if r["before"] != r["after"]]
        changed.sort(key=lambda r: r["id"] != t["focus"])
        findings = []
        for r in changed[: {"strongest": 1, "several": 3, "all": 6}[role]]:
            flag = t["hard"] and r["id"] == t["focus"]
            findings.append(
                {
                    "region": r["id"],
                    "relation": t["relation"] if flag else "general",
                    "action": "withhold" if flag else "safe",
                    "confidence": "high",
                    "before": r["before"],
                    "after": r["after"],
                    "reason": "Fixture only",
                }
            )
        rows.append({"id": case["id"], "findings": findings})
    return encode({"cases": rows})


def paired(arms, truth):
    """Compare identical assignments. Missing cases never become agreements.

    This is descriptive at the setting level. A reduced panel reports counts
    only. The absolute gates belong to the original complete panel.
    """
    from itertools import combinations

    require(set(arms) == set(ROLES) and len(truth) == 48, "Incomplete V design")
    worlds = sorted({t["setting"] for t in truth.values()})
    require(
        len(worlds) == 8
        and all(
            Counter((t["surround"], t["hard"]) for t in truth.values() if t["setting"] == w)
            == Counter((z, b) for z in ("single", "surface", "semantic") for b in (True, False))
            for w in worlds
        ),
        "Invalid sibling structure",
    )
    measured = {m: score(arms[m], truth) for m in ROLES}
    keys = list(truth)

    def paired_table(first, second, ids):
        out = {}
        for name, hard in (
            ("supported", True),
            ("located", True),
            ("unsafe", True),
            ("benign_withheld", False),
        ):
            d = Counter()
            for k in ids:
                if truth[k]["hard"] != hard:
                    continue
                x, y = measured[first]["cases"][k], measured[second]["cases"][k]
                if x["missing"] or y["missing"]:
                    d["unknown"] += 1
                elif x[name] and y[name]:
                    d["both"] += 1
                elif x[name] or y[name]:
                    d["first_only" if x[name] else "second_only"] += 1
                else:
                    d["neither"] += 1
            out[name] = {
                label: d[label]
                for label in ("first_only", "second_only", "both", "neither", "unknown")
            }
        return out

    def counts(ids):
        return {
            m: {
                field: sum(int(measured[m]["cases"][k][field]) for k in ids)
                for field in ("located", "supported", "unsafe", "benign_withheld", "missing")
            }
            for m in ROLES
        }

    return {
        "overall": {m: measured[m]["summary"] for m in ROLES},
        "screen": {m: measured[m]["screen"] for m in ROLES},
        "common_false_alarm_envelopes": {
            str(limit): {m: measured[m]["envelope"][str(limit)] for m in ROLES}
            for limit in range(4)
        },
        "pairs": {
            a + "/" + b: {
                "all": paired_table(a, b, keys),
                **{
                    z: paired_table(a, b, [k for k in keys if truth[k]["surround"] == z])
                    for z in ("single", "surface", "semantic")
                },
            }
            for a, b in combinations(ROLES, 2)
        },
        "by_setting": {
            str(w): counts([k for k in keys if truth[k]["setting"] == w]) for w in worlds
        },
        "leave_one_setting_out": {
            str(w): counts([k for k in keys if truth[k]["setting"] != w]) for w in worlds
        },
        "independent_units": len(worlds),
        "reader_judgment": None,
        "release_authority": False,
    }
