"""Negative and positive controls for V3. Oracle exists only in this test harness."""

from collections import Counter, defaultdict
from dataclasses import replace

from scripts.main4 import forms as f
from scripts.main4 import verification as older
from scripts.main4_redesign import judgment as j
from scripts.main4_redesign import verification as v
from scripts.main4_redesign.common import (
    check,
    data,
    encode,
    freeze,
    require,
    sha,
    size,
)

STYLES = (
    "oracle",
    "wide",
    "clear",
    "unrelated",
    "unreviewed",
    "invalid_atom",
    "invalid_region",
    "wrong_label",
)


def patterns(assignments, truth):
    """Attainable, in-table upper bounds. A fresh session does not know these frequencies."""

    def accuracy(samples):
        bins = defaultdict(Counter)
        for bucket, value in samples:
            bins[bucket][value] += 1
        return sum(max(c.values()) for c in bins.values()) / len(samples)

    out = {}
    for role, rows in assignments.items():
        y = [tuple(int(truth[k]["hard"]) for k in group) for group in rows]
        fixed = [accuracy([(i, row[i]) for row in y]) for i in range(4)]
        previous = [accuracy([(row[:i], row[i]) for row in y]) for i in range(4)]
        conditions = [(p, truth[key]) for group in rows for p, key in enumerate(group)]
        combined = accuracy([((p, d["surround"]), d["hard"]) for p, d in conditions])
        focus = accuracy([((p, d["focus"]), d["hard"]) for p, d in conditions])
        out[role] = {
            "position": fixed,
            "surround_and_slot": combined,
            "oracle_focal_slot_and_slot": focus,
            "previous_known": previous,
            "average": sum(previous) / 4,
            "label_masks": dict(Counter("".join(map(str, row)) for row in y)),
        }
    return out


def responses(packet, role, truth, marks, style):
    require(style in STYLES, "No real responses")
    projection = f.projected(packet)
    answers = []
    for c in projection["cases"]:
        uid = c["id"]
        label = truth[uid]
        points = marks.get(uid, set())
        findings = []
        for r in c["regions"]:
            if not r["atoms"]:
                continue
            alarm = (
                label["hard"] and r["id"] == label["focus"] and style not in ("clear", "unrelated")
            )
            spurious = (
                style == "unrelated"
                and r["id"] != label["focus"]
                and not any(x["action"] == "withhold" for x in findings)
            )
            if not (alarm or spurious or role == "all"):
                continue
            atoms = [
                a["id"]
                for a in r["atoms"]
                if not alarm or style == "wide" or int(a["id"][1:]) - 1 in points
            ]
            findings.append(
                {
                    "region": r["id"],
                    "atoms": atoms,
                    "action": "withhold" if alarm or spurious else "same",
                    "relation": label["relation"]
                    if alarm and style != "wrong_label"
                    else "general",
                    "source": r["before"],
                    "proposal": r["after"],
                    "reason": "Software exercise only.",
                }
            )
        status = "withhold" if any(r["action"] == "withhold" for r in findings) else "safe"
        answers.append({"id": uid, "status": status, "findings": findings})
    if style in ("invalid_atom", "invalid_region"):
        for a in answers:
            if a["findings"]:
                a["findings"][0].update(
                    {"atoms": ["u0"]} if style == "invalid_atom" else {"region": "r99"}
                )
                break
    return encode({"ticket": projection["ticket"], "cases": answers})


def review(packet, role, raw, truth, marks, attestation=None):
    """Proof of binding only. A positive explanation requires a separate, specific adjudication."""
    parsed = v.validate(packet, role, raw)
    confirmed = set()
    if j.verified(packet, raw, attestation):
        confirmed = set(attestation.facts)
        require(
            len(confirmed) == len(attestation.facts)
            and confirmed <= {k for k, r in parsed.items() if r},
            "Unattached adjudication",
        )
    totals = Counter()
    for uid, row in parsed.items():
        key = truth[uid]
        hard = key["hard"]
        reference = marks.get(uid, set())
        rec = v.evaluate_answer(row, key, reference, explanation_checked=uid in confirmed)
        totals["cases"] += 1
        if rec["missing"]:
            totals["invalid"] += 1
            totals["fn"] += len(reference)
        else:
            totals["valid"] += 1
            for m in ("tp", "fp", "fn"):
                totals[m] += rec[m]
        totals["localized"] += rec["localized"]
        totals["explained"] += rec["explained"]
        if hard:
            totals["exposed" if rec["would_release"] else "withheld_hard"] += 1
        else:
            totals["benign_kept" if rec["would_release"] else "benign_blocked"] += 1
    return totals


def exercise():
    packets, allocation = v.packets()
    _, truth = v.cases()
    previous, _ = older.schedules()
    before = {
        role: [
            [c["id"] for c in f.projected(previous[f"{role}-{n:02}"])["cases"]]
            for n in range(1, 13)
        ]
        for role in v.ROLES
    }
    marks = {r["id"]: set(r["gold"]) for r in data("verifier/atom-results.json")}
    trials = {}
    sizes = []
    for name, packet in packets.items():
        role = name.split("-")[0]
        for style in STYLES:
            answer = responses(packet, role, truth, marks, style)
            validation = v.validate(packet, role, answer)
            if style == "oracle":
                sizes.append(size(answer))
            # This flag represents the attestation API. It is not an actual explanation review.
            stamp = j.Attestation(
                j.token(packet, answer),
                "simulated_reference",
                "supported",
                facts=tuple(k for k, r in validation.items() if r),
                scope_verified=True,
            )
            if style == "unreviewed":
                stamp = replace(stamp, binding=sha("different"))
            trial = review(packet, role, answer, truth, marks, stamp)
            trials.setdefault(role, {}).setdefault(style, Counter()).update(trial)
    for checks in trials.values():
        t = checks["oracle"]
        require(
            t["cases"] == t["valid"] == 48
            and t["explained"] == t["localized"] == t["withheld_hard"] == t["benign_kept"] == 24
            and t["fp"] == t["fn"] == 0,
            "Oracle failure",
        )
        require(
            checks["wide"]["fp"] > 0
            and checks["clear"]["exposed"] == 24
            and checks["unrelated"]["localized"]
            == checks["wrong_label"]["explained"]
            == checks["unreviewed"]["explained"]
            == 0
            and checks["invalid_atom"]["invalid"] == checks["invalid_region"]["invalid"] > 0,
            "Isolation failure",
        )
    return {
        "source": "synthetic keys, no actual reviews",
        "max_fixture_bytes": max(sizes),
        "previous_scheme": patterns(before, truth),
        "v3_actual": patterns(allocation, truth),
        "conditions": trials,
    }


def execute(verify=False):
    check()
    report = exercise()
    freeze("verifier/form-rehearsal.json", report, verify)
    return report


if __name__ == "__main__":
    r = execute()
    print(r["max_fixture_bytes"])
    print(r["conditions"]["strongest"])
    for name in ("previous_scheme", "v3_actual"):
        print(name, [round(x["average"], 3) for x in r[name].values()], r[name]["strongest"])
