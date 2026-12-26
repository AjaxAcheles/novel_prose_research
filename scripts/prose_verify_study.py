#!/usr/bin/env python3
"""Blind, fault-finding annotations on the already exposed six non-A sprint groups."""

import argparse
import hashlib
import signal
from collections import Counter, defaultdict
from pathlib import Path

from scripts import prose_proxy_study as study
from scripts import prose_reader_study as archive
from scripts import prose_relation_audit as checker
from scripts.prose_common import read_json
from scripts.prose_proxy_edits import align
from scripts.prose_proxy_local import (
    PINS,
    QWEN,
    Boundary,
    LocalStudy,
    exclusive,
    scope,
)
from scripts.prose_proxy_review import compact
from scripts.prose_reader_study import require
from scripts.research_cases import digest, local

ROOT = study.STUDY / "verification-01"
ORDER = "reader-study-01/natural-v1"
STRATA = {"passed": "pass", "fidelity": "reject", "skipped": "small"}
QUESTION = study.GENERAL + (
    "Check the revision against the source as an independent fiction continuity reader. "
    "Read all numbered regions in order. A region marked both is unchanged. "
    "Check what actually happens and who experiences, knows, does or receives it. "
    "Compare explicit frequency, manner, sequence, degree, state, viewpoint, purposes and uncertainty. "
    "Speech, beliefs and hopes are not established events. Avoid punishing compatible texture. "
    "Report the single most consequential difference and its region ID. "
    "Use changed for a commitment lost or newly asserted, unresolved if the change permits consequential competing readings, "
    "preserved if harmless, inherited if a prior inconsistency remains. "
    "Explain the respective claims in a few words even when preserved. No rewriting or literary ratings."
)
SCHEMA = {
    "status": study.enum("changed", "unresolved", "preserved", "inherited"),
    "source_claim": study.TXT,
    "new_claim": study.TXT,
    "reason": study.TXT,
}


def sample(pools, n=8):
    """Hash order is independent of value or severity within a stratum."""
    selected = []
    seen = set()
    for stratum in STRATA.values():
        groups = pools[stratum]
        order = sorted(groups, key=lambda g: digest([ORDER, stratum, g]))
        queues = {
            g: sorted(
                groups[g],
                key=lambda x: digest([ORDER, stratum, g, x["output"], x["receipt"]]),
            )
            for g in order
        }
        total = 0
        while total < n:
            previous = total
            for g in order:
                while queues[g] and queues[g][0]["output"] in seen:
                    queues[g].pop(0)
                if not queues[g]:
                    continue
                item = queues[g].pop(0)
                seen.add(item["output"])
                selected.append(item)
                total += 1
                if total == n:
                    break
            require(total > previous, "Insufficient distinct revisions")
    return sorted(selected, key=lambda item: digest([ORDER, "display", item["output"]]))


def cases():
    all_rows, subset = archive.archive_rows(archive.AREA / archive.ARCHIVE)
    excluded = {u["source"] for u in subset}
    remaining = set(all_rows) - excluded
    require(len(remaining) == 6 and len(excluded) == 16, "Different development groups")
    pools = defaultdict(lambda: defaultdict(list))
    data = {}
    inventory = {}
    in_a = {row["output"] for g in excluded for row in all_rows[g]}
    for g in sorted(remaining):
        rows = all_rows[g]
        d = next(r for r in rows if r["edit"] == 0 and r["outcome"] == "no_target")
        require(d["output"] not in in_a, "Duplicated A source")
        counts = Counter()
        for r in rows:
            tier = STRATA.get(r["gate"])
            if not tier or r["edit"] <= 0 or (tier == "small" and r["edit"] >= 0.03):
                continue
            require(
                r["output"] not in in_a and r["output"] != d["output"], "Text overlap"
            )
            # Match each no-target copy against the exact original writer projection.
            path = f"campaigns/sprint-{r['n']:06}/loop.json"
            watch = read_json(local(archive.AREA / archive.ARCHIVE, path))["contract"][
                "watch"
            ]
            require(
                watch["inputs"][watch["tasks"].index(g)]
                == digest({"ai_draft": d["text"]}),
                "Source drift",
            )
            key = digest([ORDER, g, r["receipt"]])[:20]
            require(key not in data, "Repeated unit")
            data[key] = (d["text"], r["text"])
            pools[tier][g].append(
                {
                    "id": key,
                    "group": g,
                    "independent": False,
                    "story": d["story"],
                    "source": d["output"],
                    "draft_receipt": d["receipt"],
                    "output": r["output"],
                    "receipt": r["receipt"],
                    "round": r["n"],
                    "arm": r["arm"],
                    "stratum": tier,
                    "edit": r["edit"],
                }
            )
            counts[tier] += 1
        inventory[g] = {"story": d["story"], "rows": dict(counts)}
    selected = sample(pools)
    require(len({r["source"] for r in selected}) == 6, "Unexpected coverage")
    allocation = {
        "bias": study.BIAS,
        "seed": ORDER,
        "inventory": inventory,
        "cases": selected,
        "eligible_unique": {
            s: len({r["output"] for q in pools[s].values() for r in q})
            for s in STRATA.values()
        },
    }
    return allocation, {r["id"]: data[r["id"]] for r in selected}


def material(source, revision):
    """Only the two passages and a mechanically assigned address can reach the reader."""
    regions = []
    ids = []
    spans = align(source, revision)
    for s in spans:
        d, r = source[slice(*s["D"])], revision[slice(*s["R"])]
        if d == r:
            regions.append({"id": s["id"], "both": d})
        else:
            ids.append(s["id"])
            regions.append({"id": s["id"], "source": d, "revision": r})
    require(ids, "Empty edit")
    return (
        compact({"regions": regions}),
        study.obj({"id": study.enum(*ids), **SCHEMA}),
        spans,
    )


def annotate(bus, route, panels):
    result = {}
    for key, (source, revision) in panels.items():
        prompt, schema, spans = material(source, revision)
        answer = bus.call(route, "natural", key, QUESTION, prompt, schema, 240)
        if not answer or not all(study.present(value) for value in answer.values()):
            result[key] = {"status": "missing", "note": answer}
            continue
        row = next(s for s in spans if s["id"] == answer["id"])
        result[key] = {"status": answer["status"], "note": answer, "region": row}
    return result


def mechanism():
    """Freeze the detector, baselines, gate, blinding, and corpus selection before controls."""
    folder = Path(__file__).resolve().parent
    files = [
        "prose_relation_audit.py",
        "prose_proxy_gates.py",
        "prose_verify_study.py",
        "prose_proxy_local.py",
        "prose_proxy_edits.py",
        "research_fact.py",
    ]
    return {
        "version": checker.VERSION,
        "bias": study.BIAS,
        "design": hashlib.sha256(
            (study.ROOT / "checks" / "verification-design.md").read_bytes()
        ).hexdigest(),
        "precommit": hashlib.sha256((ROOT / "DESIGN.md").read_bytes()).hexdigest(),
        "hashes": {
            k: hashlib.sha256((folder / k).read_bytes()).hexdigest() for k in files
        },
        "families": list(checker.FAMILIES),
        "memory": {k: list(v) for k, v in checker.MEMORY.items()},
        "a4": digest(study.completed(study.ROOT, "gate-a")),
    }


def prepare():
    # No trial, even an offline one, without the actual A4 decision.
    require(
        study.completed(study.ROOT, "gate-a")["choose"] == "verification",
        "No calibration trigger",
    )
    require(archive.freeze()["receipt"] == study.ALLOCATION, "Wrong source freeze")
    locked = study.completed(ROOT, "mechanism")
    require(locked == mechanism(), "Detector or protocol drift")
    manifest, data = cases()
    config = {
        "name": "verification-01",
        "roles": {"natural": [QWEN, 24]},
        "max_calls": 24,
        "bias": study.BIAS,
        "pin": PINS[QWEN],
        "promotion": False,
        "confirmation": False,
        "retries": 0,
        "freeze": digest(locked),
        "panel": digest(manifest),
        "question": digest([QUESTION, SCHEMA, 240]),
    }
    return manifest, data, config


def execute(mode, batch=8):
    with exclusive(ROOT):
        if mode == "freeze":
            require(
                study.completed(study.ROOT, "gate-a")["choose"] == "verification",
                "No calibration trigger",
            )
            study.snapshot(ROOT, "mechanism", mechanism())
        manifest, panels, config = prepare()
        if mode == "freeze":
            study.snapshot(ROOT, "allocation", manifest)
            study.snapshot(ROOT, "protocol", config)
            print("Frozen 24", manifest["eligible_unique"], config["panel"])
            return
        require(
            study.completed(ROOT, "allocation") == manifest
            and study.completed(ROOT, "protocol") == config,
            "Natural study drift",
        )
        bus = LocalStudy(ROOT, config)
        ledger = bus.verify()
        if mode == "verify":
            require(
                len(ledger) == len(panels) == 24
                and set(ledger)
                == {digest(["natural", k]) for k in panels}
                == {p.stem for p in (ROOT / "receipts").glob("*.json")},
                "Missing or extra receipt",
            )
            bus.batch = 0
            saved = study.completed(ROOT, "natural")
            replay = annotate(bus, {"tag": QWEN, "digest": PINS[QWEN]}, panels)
            require(replay == saved, "Nonreproducible annotations")
            print(
                "Verified",
                len(ledger),
                "pending 0",
                Counter(x["status"] for x in saved.values()),
            )
            return
        require(mode == "live" and 1 <= batch <= 12, "Unsupported study request")
        if study.stage_path(ROOT, "natural").exists():
            print("Already locked")
            return
        bus.batch = batch
        signal.signal(signal.SIGTERM, lambda *_: setattr(bus, "closing", True))
        try:
            with scope(QWEN) as route:
                result = annotate(bus, route, panels)
        except Boundary as b:
            print("Checkpoint", str(b), len(bus.verify()))
            return
        require(len(bus.verify()) == 24, "Missing attempts")
        study.snapshot(ROOT, "natural", result)
        print("Locked", len(result), "natural assessments")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "live", "verify"))
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()
    execute(args.mode, args.batch)
