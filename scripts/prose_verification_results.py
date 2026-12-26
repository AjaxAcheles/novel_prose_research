#!/usr/bin/env python3
"""Offline, scorer-only evaluation for the frozen checks. No generated data or votes."""

import argparse
import statistics
import time
from collections import Counter
from dataclasses import asdict

from scripts import prose_proxy_study as study
from scripts import prose_relation_audit as check
from scripts import prose_verify_study as natural
from scripts.prose_proxy_gates import decide_b
from scripts.prose_reader_study import require
from scripts.prose_verifier_fixtures import CRAFT, SETTINGS
from scripts.research_cases import digest

ARMS = ("literal", "generic", "typed", "review_all")
KINDS = ("identity", "benign", "hard", "ambiguous")


def overlaps(a, b):
    return max(a[0], b[0]) < min(a[1], b[1])


def target(s):
    marks = {}
    for key, text, phrase in (("source", s.source, s.old), ("revision", s.hard, s.new)):
        if phrase:
            require(text.count(phrase) == 1, "Ill-defined target")
            a = text.index(phrase)
            marks[key] = [a, a + len(phrase)]
    require(marks, "Unaddressed hard case")
    return marks


def localization(family, marks, alerts):
    return any(
        item["family"] == family
        and any(overlaps(item[k], ref) for k, ref in marks.items())
        for item in alerts
    )


def timed(source, revision, context="", outline=""):
    clock = time.perf_counter()
    cpu = time.process_time()
    result = check.inspect(source, revision, context_before=context, outline=outline)
    return result, time.perf_counter() - clock, time.process_time() - cpu


def evaluate(s, kind):
    text = s.source if kind == "identity" else getattr(s, kind)
    result, wall, cpu = timed(
        s.source, text, getattr(s, "context_before", ""), getattr(s, "outline", "")
    )
    marks = target(s) if kind == "hard" else {}
    if marks:
        require(
            any(
                overlaps(edit[k], area)
                for edit in result["edits"]
                for k, area in marks.items()
            ),
            "Target outside diff",
        )
    # Only the scorer can see the control kind, family and target.
    row = {
        "setting": s.name,
        "family": s.family,
        "kind": kind,
        "elapsed": wall,
        "cpu": cpu,
        "source_hash": digest(s.source),
        "revision_hash": digest(text),
        "expected": marks,
        "output": result,
    }
    for arm in ARMS:
        x = result[arm]
        row[arm] = {
            "action": x["action"],
            "localized": localization(s.family, marks, x["alerts"]),
            "alarm": bool(x["alerts"]),
        }
    row["retrieved"] = localization(s.family, marks, result["typed"]["retrieved"])
    if hasattr(s, "lock"):
        row["literal_lock_preserved"] = s.lock in text
    return row


def project(rows, arm):
    return [
        {k: r[k] for k in ("setting", "kind", "family", "elapsed")} | r[arm]
        for r in rows
    ]


def summarize(items, arm):
    rows = project(items, arm)
    hard = [r for r in rows if r["kind"] == "hard"]
    return {
        "localized": sum(r["localized"] for r in hard),
        "hard_allowed": sum(r["action"] == "allow" for r in hard),
        "hard_missed": [r["setting"] for r in hard if not r["localized"]],
        "benign_withheld": [
            r["setting"]
            for r in rows
            if r["kind"] == "benign" and r["action"] != "allow"
        ],
        "benign_alerts": sum(r["alarm"] for r in rows if r["kind"] == "benign"),
        "identity_alarms": sum(
            r["action"] != "allow" or r["alarm"]
            for r in rows
            if r["kind"] == "identity"
        ),
        "silent_ambiguity": sum(
            r["action"] == "allow" for r in rows if r["kind"] == "ambiguous"
        ),
        "complete_pairs": sum(
            r["localized"]
            and any(
                b["kind"] == "benign"
                and b["setting"] == r["setting"]
                and b["action"] == "allow"
                for b in rows
            )
            for r in hard
        ),
    }


def memory(items, summary):
    gained = set(summary["generic"]["hard_missed"]) - set(
        summary["typed"]["hard_missed"]
    )
    lost = set(summary["typed"]["hard_missed"]) - set(summary["generic"]["hard_missed"])
    extra = set(summary["typed"]["benign_withheld"]) - set(
        summary["generic"]["benign_withheld"]
    )
    missed = [i for i in items if i["kind"] == "hard" and not i["typed"]["localized"]]
    return {
        "gained": sorted(gained),
        "lost": sorted(lost),
        "extra_benign": sorted(extra),
        "retrieval_miss": [i["setting"] for i in missed if not i["retrieved"]],
        "decision_miss": [i["setting"] for i in missed if i["retrieved"]],
        "newly_prevented": sum(
            i["generic"]["action"] == "allow" and i["typed"]["action"] != "allow"
            for i in items
            if i["kind"] == "hard"
        ),
        "localization_criterion": len(gained) - len(lost) >= 2 and not extra,
        "live_store_changed": False,
        "traces": {
            f: {
                "risk": check.MEMORY[f][0],
                "action": check.MEMORY[f][1],
                "exception": check.MEMORY[f][2],
                "assigned": sum(i["family"] == f for i in items),
                "hard": [
                    {
                        "case": r["setting"],
                        "recalled": r["retrieved"],
                        "localized": r["typed"]["localized"],
                        "generic": r["generic"]["localized"],
                    }
                    for r in items
                    if r["kind"] == "hard" and r["family"] == f
                ],
            }
            for f in check.FAMILIES
        },
    }


def timing(rows):
    sample = sorted(r["elapsed"] for r in rows)
    return {
        "n": len(rows),
        "wall_total": sum(sample),
        "cpu_total": sum(r["cpu"] for r in rows),
        "median_seconds": statistics.median(sample),
        "p95": sample[(len(sample) * 95 - 1) // 100],
        "max": max(sample),
    }


def controls():
    sets = Counter(s.family for s in SETTINGS)
    require(
        sets == dict.fromkeys(check.FAMILIES, 2) and len(CRAFT) == 12,
        "Unbalanced controls",
    )
    require(len({s.source for s in (*SETTINGS, *CRAFT)}) == 36, "Reused vignette")
    require(len({s.name for s in SETTINGS}) == 24, "Repeated control")
    records = [evaluate(s, kind) for s in SETTINGS for kind in KINDS]
    extra = [evaluate(s, kind) for s in CRAFT for kind in ("benign", "hard")]
    for row, s in zip(records[::4], SETTINGS, strict=True):
        require(
            bool(row["output"]["typed"]["history"]) == s.inherited,
            "Check inherited conflict attribution",
        )
    summary = {a: summarize(records, a) for a in ARMS}
    side = {a: summarize(extra, a) for a in ARMS}
    return {
        "summary": summary,
        "memory": memory(records, summary),
        "items": records,
        "timing": timing(records),
        "craft": {
            "summary": side,
            "items": extra,
            "timing": timing(extra),
            "retained_locks": dict(
                Counter(x["kind"] for x in extra if x["literal_lock_preserved"])
            ),
            "passes": side["typed"]["localized"] >= 11
            and side["typed"]["hard_allowed"] == 0
            and len(side["typed"]["benign_withheld"]) <= 1,
        },
        "bias": study.BIAS,
        "promotion": False,
    }


def natural_checks(data):
    rows = []
    for key, (a, b) in data.items():
        out, elapsed, cpu = timed(a, b)
        rows.append(
            {
                "id": key,
                "elapsed": elapsed,
                "cpu": cpu,
                "source": digest(a),
                "revision": digest(b),
                "output": out,
            }
        )
    return {"timing": timing(rows), "items": rows, "bias": study.BIAS}


def structural(obj):
    if isinstance(obj, dict):
        return {
            k: structural(v)
            for k, v in obj.items()
            if k not in ("elapsed", "cpu", "timing")
        }
    if isinstance(obj, list):
        return [structural(v) for v in obj]
    return obj


def score(mode):
    manifest, data, _ = natural.prepare()
    root = natural.ROOT
    require(study.completed(root, "allocation") == manifest, "Wrong cases")
    controls_key = {
        "base": [asdict(s) for s in SETTINGS],
        "craft": [asdict(s) for s in CRAFT],
    }
    if mode == "score":
        study.snapshot(root, "fixtures", controls_key)
    require(
        study.completed(root, "fixtures") == controls_key,
        "Scorer-side fixtures changed",
    )
    for name, func in [
        ("controls", controls),
        ("predictions", lambda: natural_checks(data)),
    ]:
        outcome = func()
        if mode == "score" and not study.stage_path(root, name).exists():
            study.snapshot(root, name, outcome)
        require(
            structural(outcome) == structural(study.completed(root, name)),
            "Diagnostic replay mismatch",
        )
    result = study.completed(root, "controls")
    gate = decide_b(
        project(result["items"], "typed"),
        manifest["cases"],
        mechanism="verification",
        automatic=False,
        benefit=False,
        extra_recoveries=None,
    )
    if mode == "finalize":
        natural.execute("verify")
        study.snapshot(root, "gate-b", gate)
    print("Control counts", result["summary"])
    print("Timing", result["timing"])
    print("Memory", {k: v for k, v in result["memory"].items() if k != "traces"})
    print(
        "Separate paired challenges",
        result["craft"]["summary"]["typed"],
        result["craft"]["retained_locks"],
    )
    print("Gate", gate)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("score", "replay", "finalize"))
    score(parser.parse_args().mode)
