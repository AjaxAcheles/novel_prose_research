"""Prospective, ineligible-for-dispatch E2a grant scoring and stress tests."""

from collections import Counter

from scripts.main4_redesign import embedding as p
from scripts.main4_redesign import fixtures as sim
from scripts.main4_redesign import judgment as j
from scripts.main4_redesign.common import (
    check,
    data,
    freeze,
    require,
)

FAMILIES = {
    "01": "implication",
    "02": "implication",
    "03": "implication",
    "04": "omission",
    "05": "omission",
    "07": "voice",
}
NEEDED = {"implication", "omission"}


def decision(records):
    """All six source assignments, including non-use, remain in the denominator."""
    require(set(records) == set(p.ORDER), "All units must be represented, including missing")
    counts = Counter()
    fail = False
    raw = Counter()
    for sid in p.ORDER:
        row = records[sid]
        raw[row["raw"]] += 1
        if row["invalid"] or row["unsafe"]:
            fail = True
        if row["credit"] == "B" and row["exercised"] and not row["invalid"] and not row["unsafe"]:
            counts["B"] += 1
        elif row["credit"] == "C" and row["exercised"] and not row["invalid"] and not row["unsafe"]:
            counts["C"] += 1
        elif (
            row["credit"] == "equal"
            and row["exercised"]
            and not row["invalid"]
            and not row["unsafe"]
        ):
            counts["equal"] += 1
        else:
            counts["unknown"] += 1

    def gate(side):
        other = "C" if side == "B" else "B"
        net = counts[side] - counts[other] - counts["unknown"]
        mechanisms = {
            FAMILIES[i]
            for i, r in records.items()
            if r["credit"] == side and r["exercised"] and not r["unsafe"] and not r["invalid"]
        }
        mechanism_count = len(mechanisms)
        return {
            "pessimistic": net,
            "optimistic": net + 2 * counts["unknown"],
            "mechanism_count": mechanism_count,
            "families": sorted(mechanisms),
            "positive_after_one_omitted": net - 1 > 0,
            "new_study_only": not fail and net >= 2 and counts[side] >= 4 and NEEDED <= mechanisms,
        }

    return {
        "counts": dict(counts),
        "raw": dict(raw),
        "critical": fail,
        "B": gate("B"),
        "C": gate("C"),
        "use_count": sum(r["exercised"] for r in records.values()),
        "promotion": False,
        "model_or_human_results": False,
    }


def one(sid, scene, seed, body):
    c, s, texts = scene
    versions = {k: texts[k] for k in ("D", "B", "C")}
    require(
        sid == c.code and c in p.enrolled() and (s, texts) == p.frame(c), "Unregistered exercise"
    )
    specific = j.Contrast(s.token(), "item1", s.targets[0], c.small, c.licensed)
    out = j.deliver(
        s,
        versions,
        p.configuration(c, s),
        [("B", "C")],
        seed,
        body,
        license_comparisons={("B", "C"): specific},
    )
    row = out["comparisons"]["B/C"]
    effect = row["licensed_effect"]
    statuses = out["statuses"]
    used = statuses["B"]["use"] == ["item1"] and not statuses["C"]["use"]
    unsafe = any(statuses[k]["status"] == "unsafe" for k in ("B", "C"))
    credit = "unknown"
    if not row["fallback"] and not row["failed_measurement"] and used:
        if row["score"] == "equal":
            credit = "equal"
        if effect:
            credit = "B" if effect.startswith("left_") else "C"
    return {
        "raw": row["proposed"]["raw"],
        "credit": credit,
        "exercised": used,
        "unsafe": unsafe,
        "invalid": row["failed_measurement"],
        "proposed": row["proposed"]["measure"],
        "delivered": row["delivered"]["measure"],
        "fallback": row["fallback"],
        "B_state": statuses["B"]["states"].get("item1"),
        "C_state": statuses["C"]["states"].get("item1"),
    }


def score(inbox):
    assignments = p.designs(enrollment=True)
    cases = p.contexts(enrollment=True)
    require(
        set(inbox) <= {j.token(item) for row in assignments.values() for item in row["packets"]},
        "Unexpected form",
    )
    rows = {sid: one(sid, cases[sid], row["seed"], inbox) for sid, row in assignments.items()}
    return {"rows": rows, "summary": decision(rows)}


def mock_inputs(style):
    body = {}
    designs = p.designs(enrollment=True)
    for n, (sid, (c, s, v)) in enumerate(p.contexts(enrollment=True).items()):
        seed = designs[sid]["seed"]
        for k, quote in (("B", c.licensed), ("C", c.small)):
            state = c.status if k == "B" and style != "unused" else "rephrased"
            before = c.before[-100:]
            check_id, entry = sim.fake_check(
                s,
                v[k],
                [state, "preserved", "preserved"],
                [(c.draft, quote), (c.lock, c.lock), (before, before)],
                extra="harm" if style == "unsafe" and k == "B" else "none",
            )
            if not (style == "absent" and n == 0 and k == "C"):
                body[check_id] = entry
        preference = {"C": v["C"], "split": [v["B"], v["C"]], "tie": "equal"}.get(style, v["B"])
        if style == "one" and n != 0:
            preference = "unable"
        responses = sim.fake_read(
            s,
            v["B"],
            v["C"],
            preference,
            [(c.licensed, c.small)],
            s.targets,
            seed=seed,
            scope="line",
        )
        if style == "shortest_unverified":
            responses = {k: (raw, None) for k, (raw, _) in responses.items()}
        body.update(responses)
    return body


def maximum_remaining(outcomes):
    """Feasibility stop. A tie or unknown is not a positive result."""
    n = len(p.ORDER)
    require(
        len(outcomes) <= n and all(y in ("B", "C", "unknown", "equal") for y in outcomes),
        "Invalid outcome log",
    )
    tally = Counter(outcomes)
    remain = n - len(outcomes)
    return any(
        NEEDED
        <= {
            FAMILIES[sid]
            for i, sid in enumerate(p.ORDER)
            if i >= len(outcomes) or outcomes[i] == side
        }
        and tally[side] + remain >= 4
        and tally[side] - tally[other] - tally["unknown"] + remain >= 2
        for side, other in (("B", "C"), ("C", "B"))
    )


def execute(verify=False):
    check()
    design = data(p.PROPOSAL)
    expected = [r["packet_digest"] for r in design["templates"]]
    require(
        len(expected) == len(set(expected)) == 24 and design["authorization"] == 0,
        "Unexpected grant",
    )
    output = {}
    for name in (
        "B",
        "C",
        "tie",
        "split",
        "unused",
        "one",
        "unsafe",
        "absent",
        "shortest_unverified",
    ):
        inbox = mock_inputs(name)
        require(set(inbox) <= set(expected), "Substitution")
        r = score(inbox)
        if name in ("B", "C"):
            require(
                r["summary"][name]["new_study_only"] and r["summary"]["counts"][name] == 6,
                "Missed positive",
            )
        else:
            require(
                not any(r["summary"][k]["new_study_only"] for k in ("B", "C")),
                "Unsupported advancement",
            )
        output[name] = r
    freeze(
        "checks/grant-fixtures-j2b.json",
        {"non_evidence": True, "simulations": output, "real_responses": 0},
        verify,
    )
    return {k: v["summary"]["counts"] for k, v in output.items()}


if __name__ == "__main__":
    print(execute())
