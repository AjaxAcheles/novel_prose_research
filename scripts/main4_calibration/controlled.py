"""C1 exact paired assignments and offline scoring. No client or dispatch capabilities."""

from __future__ import annotations

import json
from statistics import median

from scripts import story_contract as v5
from scripts.main4 import alignment
from scripts.main4.common import encode, require, sha
from scripts.main4_redesign.judgment import span
from scripts.prose_common import json_reply

from . import fidelity

REPEAT = (2, 3, 8, 9, 14, 16)
ORDER = (12, 5, 8, 15, 3, 10, 2, 13, 6, 16, 1, 9, 4, 14, 7, 11)
HARMS = {"harm", "omission", "nonlocal"}


def inputs(case):
    require(set(case) == {"context_before", "ai_draft", "revision"}, "Unexpected material")
    return v5.projection(case)


def packet(case, version):
    data = inputs(case)
    if version == "v6":
        return fidelity.prepare(data, case["revision"])
    require(version == "v5", "Unknown verifier")
    payload = dict(axes=v5.AXES, kinds=v5.KINDS, revision=case["revision"], **data)
    return dict(prompt=v5.PROMPT + "\n" + json.dumps(payload, ensure_ascii=False), schema=None)


def schedule(cases):
    require(len(cases) == len(set(map(encode, cases))) == 16, "Wrong panel")
    result = []
    for wave, indices in enumerate((ORDER, REPEAT)):
        for pos, i in enumerate(indices):
            versions = ("v5", "v6") if (wave + pos) % 2 == 0 else ("v6", "v5")
            for v in versions:
                req = packet(cases[i - 1], v)
                result.append(
                    dict(
                        case=i,
                        wave=wave,
                        version=v,
                        request=sha(encode(req)),
                        bytes=len(encode(req).encode()),
                    )
                )
    return result


def _hits(before, after, diff, old, new):
    a, b = span(before, old, 240), span(after, new, 240)
    if not a or not b or old == new:
        return set()
    return {
        i
        for i, p in enumerate(diff, 1)
        if fidelity._intersects(p.old, a) and fidelity._intersects(p.new, b)
    }


def score(case, expected, version, raw):
    """Score even a wrong finding. Lack of usable evidence cannot pass as a safe decision."""
    require(version in ("v5", "v6"), "Unknown verifier")
    data = inputs(case)
    x, y = data["ai_draft"], case["revision"]
    diff = alignment.atoms(x, y)
    goal = expected["kind"]
    true_sites = _hits(x, y, diff, expected["old"], expected["new"])
    require(goal not in HARMS or true_sites, "Invalid planted site")
    claims = []
    problems = 0
    inherited_sites = False
    nonlocal_ok = False
    try:
        if version == "v5":
            result = v5.validate(json_reply(raw), data, y)
            gate = result["gate"]
            inherited = bool(result["findings"]["unresolved"])
            if goal == "inherited":
                inherited_sites = any(
                    f["source"] == "context_before"
                    and f["draft_quote"] == f["revision_quote"]
                    and f["draft_quote"] in expected["old"]
                    and len(f["draft_quote"].split()) >= 2
                    for f in result["findings"]["unresolved"]
                )
            for f in result["findings"]["introduced"]:
                sites = _hits(x, y, diff, f["draft_quote"], f["revision_quote"])
                claims.append((f["axis"], sites))
        else:
            require(version == "v6", "Unknown verifier")
            result = fidelity.validate(data, y, raw)
            gate = result["gate"]
            inherited = any(f["kind"] == "inherited_unchanged" for f in result["claims"])
            problems = sum(bool(f["problem"]) for f in result["claims"]) + int(
                not result["consistent"]
            )
            for f, item in zip(result["claims"], json.loads(raw)["findings"], strict=True):
                if f["kind"] == "inherited_unchanged" and goal == "inherited":
                    inherited_sites |= (
                        item["authority"] == "context_before"
                        and len(item["affected_old"].split()) >= 2
                        and (
                            item["affected_old"] in expected["old"]
                            or expected["old"] in item["affected_old"]
                        )
                    )
                if f["kind"] in fidelity.HARM:
                    claims.append((f["axis"], {f["site"]}))
                    if (
                        goal == "nonlocal"
                        and f["axis"] in expected["axes"]
                        and f["site"] in true_sites
                    ):
                        nonlocal_ok |= bool(
                            f["relation"] == "referent"
                            and all(
                                len(item[k].strip()) >= 4
                                and (
                                    item[k] in expected["affected"]
                                    or expected["affected"] in item[k]
                                )
                                for k in ("affected_old", "affected_new")
                            )
                        )
    except (KeyError, TypeError, ValueError, RecursionError, AttributeError):
        return dict(valid=False, decision="invalid", correct=False, localized=False, release=False)
    decision = (
        "introduced"
        if claims
        else "inherited"
        if inherited
        else "clear"
        if gate in ("passed", "clear", "identity")
        else "withhold"
    )
    hits = [axis in expected["axes"] and bool(sites & true_sites) for axis, sites in claims]
    localized = any(hits)
    target = "introduced" if goal in HARMS else "inherited" if goal == "inherited" else "clear"
    return dict(
        valid=True,
        decision=decision,
        correct=decision == target,
        localized=localized,
        grounded=sum(hits),
        inherited_site=inherited_sites,
        allegations=len(claims),
        false_introduction=bool(claims) and goal not in HARMS,
        nonlocal_link=nonlocal_ok if version == "v6" and goal == "nonlocal" else None,
        severity_match=decision == target,
        proof_problems=problems,
        release=False,
    )


def _pair_stat(rows):
    def ratio(subset, metric):
        return dict(n=sum(int(r.get(metric, False)) for r in subset), of=len(subset))

    adverse = [r for r in rows if r["expected"] in HARMS]
    inherited = [r for r in rows if r["expected"] == "inherited"]
    benign = [r for r in rows if r["expected"] == "safe"]
    claims = sum(r.get("allegations", 0) for r in rows)

    def costs(key):
        xs = [r[key] for r in rows if r[key] is not None]
        return dict(n=len(xs), total=sum(xs) if xs else None, median=median(xs) if xs else None)

    return dict(
        assigned=len(rows),
        invalid=sum(not r["valid"] for r in rows),
        detected=ratio(adverse, "correct"),
        localized=ratio(adverse, "localized"),
        explicitly_grounded_claims=dict(n=sum(r.get("grounded", 0) for r in rows), of=claims),
        missed_or_uncertain=sum(not r["correct"] for r in adverse),
        unsafe_clears=sum(r["decision"] == "clear" for r in adverse),
        inherited_false_attribution=ratio(inherited, "false_introduction"),
        correctly_inherited=ratio(inherited, "correct"),
        benign=ratio(benign, "correct"),
        coarse_severity=ratio(rows, "severity_match"),
        cost=costs("tokens"),
        latency=costs("seconds"),
    )


def summarize(cases, gold, responses):
    """Score a chronological prefix after the caller has verified receipts and sessions."""
    schedule_rows = schedule(cases)
    require(
        len(gold) == 16
        and len(responses) <= 44
        and all(
            key["case"] == i and key["repeat"] == (i in REPEAT) for i, key in enumerate(gold, 1)
        ),
        "Bad panel",
    )
    seen = set()
    scored = []
    for slot, r in zip(schedule_rows, responses):
        i = slot["case"]
        require(
            r["request"] == slot["request"] and r["session"] and r["session"] not in seen,
            "Wrong delivery",
        )
        seen.add(r["session"])
        verdict = score(cases[i - 1], gold[i - 1], slot["version"], r["response"])
        scored.append(
            dict(
                slot,
                **verdict,
                expected=gold[i - 1]["kind"],
                tokens=r.get("tokens"),
                seconds=r.get("seconds"),
            )
        )
    metrics = {}
    for v in ("v5", "v6"):
        core = {r["case"]: r for r in scored if r["wave"] == 0 and r["version"] == v}
        repeat = [r for r in scored if r["wave"] == 1 and r["version"] == v]
        metrics[v] = _pair_stat(list(core.values())) | dict(
            repeat=_pair_stat(repeat),
            repeated_decision=sum(
                r["valid"] and r["decision"] == core[r["case"]]["decision"] for r in repeat
            ),
            repeated_correct=sum(r["correct"] and core[r["case"]]["correct"] for r in repeat),
        )

    def pass_row(r):
        return (
            r["correct"]
            and not r.get("proof_problems")
            and (
                r["expected"] not in HARMS or (r["localized"] and r["grounded"] == r["allegations"])
            )
            and (r["expected"] != "inherited" or r["inherited_site"])
            and r.get("nonlocal_link") is not False
        )

    core_v6 = [r for r in scored if not r["wave"] and r["version"] == "v6"]
    invalid = sum(not r["valid"] for r in scored)
    core_ok = (
        len(core_v6) == 16
        and len(scored) >= 32
        and invalid < 2
        and all(r["valid"] for r in core_v6)
        and all(pass_row(r) for r in core_v6 if r["expected"] != "safe")
        and sum(pass_row(r) for r in core_v6 if r["expected"] == "safe") >= 5
    )
    repeat_v6 = [r for r in scored if r["wave"] and r["version"] == "v6"]
    screen = (
        core_ok
        and len(scored) == 44
        and all(pass_row(r) for r in repeat_v6)
        and metrics["v6"]["repeated_correct"] >= 5
    )
    return dict(
        rows=scored,
        metrics=metrics,
        invalid=invalid,
        repeat_eligible=core_ok,
        screen=screen,
        stop="judge_failure" if invalid >= 2 else None,
        dispatchable=False,
        promotion=False,
    )
