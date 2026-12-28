"""Explicitly submitted calibration exports only. Return aggregates, never the reader's notes."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path

from scripts.main4.common import require, sha

FIELDS = {
    "preference": "A B equal both_bad unsure",
    "size": "meaningful slight negligible unsure",
    "story": "same nuance consequential unsure",
    "cause": "none edit existing both repaired unsure",
    "voice": "better same worse unsure",
    "continuity": "better same worse unsure",
    "cost": "none minor material unsure",
    "decision": "edit keep either neither unsure",
}
AXIS = {
    "agency": {"actor", "recipient", "action"},
    "mind": {"intent", "knowledge"},
    "sequence": {"chronology", "causality"},
    "fact": {"quantity", "possession", "relationships"},
    "scope": {"uncertainty", "negation"},
    "viewpoint": {"viewpoint", "tense"},
    "other": set(),
    "unsure": set(),
}


def _unique(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), "Duplicate field")
    return result


def rate(n, d):
    return dict(count=n, denominator=d, percent=round(n * 100 / d, 1) if d else None)


def _entry(r, ref):
    need_site = r.get("cause") in ("edit", "both", "repaired")
    keys = set(FIELDS) | {"reviewed", "first"}
    if need_site:
        keys.update(["sites", "axis"])
    if r.get("cost") != "none":
        keys.add("accept")
    require(set(r) - {"note"} == keys and r["reviewed"] is True, "Unfinished review")
    require(type(r.get("note", "")) is str and len(r.get("note", "")) <= 1500, "Invalid note")
    require(r["first"] == {k: r[k] for k in ("preference", "size")}, "First pass changed")
    require(all(r[k] in opts.split() for k, opts in FIELDS.items()), "Invalid answer")
    if need_site:
        s = r["sites"]
        require(
            type(s) is list
            and (
                s == ["unknown"]
                or (
                    0 < len(s) <= ref["count"]
                    and all(type(x) is int and 1 <= x <= ref["count"] for x in s)
                    and len(s) == len(set(s))
                )
            ),
            "Invalid attribution",
        )
        require(r["axis"] in AXIS, "Invalid axis")
    if "accept" in r:
        require(r["accept"] in ("yes", "no", "unsure"), "Invalid acceptance")
    # Respect uncertainty and distinguish a correction from a newly introduced contradiction.
    if "unsure" in (r["story"], r["cause"]):
        drift = None
    elif r["story"] == "consequential":
        drift = (
            True if r["cause"] in ("edit", "both") else False if r["cause"] == "repaired" else None
        )
    elif r["story"] == "same" and r["cause"] in ("edit", "both", "repaired"):
        drift = None
    else:
        drift = False
    preferred = r["preference"]
    if preferred in ("A", "B"):
        preferred = "candidate" if preferred == ref["edit"] else "draft"
    return dict(
        drift=drift,
        preference=preferred,
        ref=ref,
        **{k: v for k, v in r.items() if k not in ("note", "preference", "first")},
    )


def _count(rows, field):
    return dict(Counter(x[field] for x in rows))


def _fraction(rows, fn):
    return rate(sum(bool(fn(x)) for x in rows), len(rows))


def _human(rows):
    judged = [x for x in rows if x["drift"] is not None]
    costs = [x for x in rows if x.get("accept") in ("yes", "no")]
    return dict(
        n=len(rows),
        uncertain_or_inconsistent=len(rows) - len(judged),
        consequential_drift=_fraction(judged, lambda r: r["drift"]),
        raw_preference=_count(rows, "preference"),
        magnitude=_count(rows, "size"),
        final=_count(rows, "decision"),
        voice=_count(rows, "voice"),
        continuity=_count(rows, "continuity"),
        attribution=_count(rows, "cause"),
        cost=_count(rows, "cost"),
        acceptable_tradeoffs=_fraction(costs, lambda r: r["accept"] == "yes"),
        unresolved_cost=sum(r.get("accept") == "unsure" for r in rows),
    )


def analyze(raw, key):
    require(len(raw) <= 300000, "Oversized submission")
    obj = json.loads(raw, object_pairs_hook=_unique)
    require(
        type(obj) is dict
        and obj.get("submitted") is True
        and obj.get("stage") == 3
        and type(obj.get("version")) is int
        and obj["version"] == 1
        and obj.get("edition") == key["edition"],
        "Expected completed export from this edition",
    )
    answers = obj["answers"]
    require(
        type(answers) is dict and set(answers) == set(key["keys"]),
        "Expected every assignment exactly once",
    )
    rows = [_entry(answers[i], ref) for i, ref in key["keys"].items()]
    controls = [x for x in rows if x["ref"]["kind"] == "control"]
    veto = [x for x in rows if x["ref"]["kind"] == "veto"]
    actual = [x for x in rows if x["ref"]["kind"] == "assembled"]
    scored = [
        x
        for x in actual
        if x["drift"] is not None
        and x["ref"]["evaluation"] in ("new_harm", "inconclusive")
        and x["ref"]["source"] in ("passed", "fidelity")
    ]
    tp = fp = tn = fn = 0
    site_agreement = []
    axis_agreement = []
    unlocated = 0
    for x in scored:
        found = x["ref"]["evaluation"] == "new_harm"
        if found and x["drift"]:
            tp += 1
            sites = set(x["sites"])
            known = {i for _, ids in x["ref"]["findings"] for i in ids}
            if sites == {"unknown"} or not known:
                unlocated += 1
                continue
            site_agreement.append(sites == known)
            if x["axis"] not in ("other", "unsure"):
                axis_agreement.append(
                    any(
                        a in AXIS[x["axis"]] and sites.intersection(ids)
                        for a, ids in x["ref"]["findings"]
                    )
                )
        elif found:
            fp += 1
        elif x["drift"]:
            fn += 1
        else:
            tn += 1
    prefs = [x for x in actual if x["ref"]["raw_votes"] and x["preference"] != "unsure"]
    vjudged = [v for v in veto if v["drift"] is not None]
    recovery = [x for x in actual if x["ref"]["code"] == "recovery-1"]

    def usable(x):
        return (
            x["drift"] is False
            and x["decision"] == "edit"
            and x["preference"] == "candidate"
            and x["size"] == "meaningful"
            and x["cause"] not in ("existing", "both", "unsure")
            and x["voice"] not in ("worse", "unsure")
            and x["continuity"] not in ("worse", "unsure")
            and (x["cost"] == "none" or (x["cost"] == "minor" and x["accept"] == "yes"))
        )

    return dict(
        scope="One reader and one work. Descriptive calibration only. No training or promotion.",
        export_sha256=sha(raw),
        assigned=len(rows),
        assembled=_human(actual),
        controls=dict(
            n=len(controls),
            agreement=_fraction(
                [x for x in controls if x["drift"] is not None],
                lambda x: x["drift"] == x["ref"]["drift"],
            ),
        ),
        v5=dict(
            comparable=len(scored),
            excluded=len(actual) - len(scored),
            tp=tp,
            fp=fp,
            tn=tn,
            fn=fn,
            false_positive=rate(fp, fp + tn),
            false_negative=rate(fn, fn + tp),
            severity_proxy="v5 introduced versus human consequential edit-caused drift. No historical fine severity scale.",
            severity_agreement=rate(tp + tn, len(scored)),
            exact_responsible_site_set=rate(sum(site_agreement), len(site_agreement)),
            any_same_axis_and_site=rate(sum(axis_agreement), len(axis_agreement)),
            unlocated=unlocated,
            raw_pair_preference_agreement=_fraction(
                prefs, lambda x: set(x["ref"]["raw_votes"]) == {x["preference"]}
            ),
        ),
        veto=dict(
            available=13,
            sampled=_human(veto),
            precision_for_consequential_harm=_fraction(vjudged, lambda x: x["drift"]),
            safe_meaningful_preferred=_fraction(vjudged, usable),
            strata={
                rule: _human([v for v in veto if v["ref"]["rule"] == rule])
                for rule in sorted({v["ref"]["rule"] for v in veto})
            },
        ),
        recovery=dict(
            assessed=_human(recovery),
            eligible_failures=2,
            verified_personal_benefit=_fraction(recovery, usable),
            original=_human([x for x in actual if x["ref"]["code"] == "baseline-1"]),
        ),
        limits="Comparisons are clustered. Controls, unknowns and invalid machine reviews do not supply binary truth. Veto sampling is targeted. Raw votes use one unit per pair. Null percentages mean no eligible comparison.",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("submission", type=Path)
    parser.add_argument("--reference", type=Path, required=True)
    args = parser.parse_args()
    for f in (args.submission, args.reference):
        require(
            f.is_absolute()
            and f.resolve(strict=True) == f
            and f.is_file()
            and f.stat().st_uid == os.getuid()
            and f.parent.stat().st_mode & 0o077 == 0,
            "Use private local files",
        )
    out = analyze(args.submission.read_bytes(), json.loads(args.reference.read_bytes()))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
