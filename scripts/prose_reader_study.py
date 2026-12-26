#!/usr/bin/env python3
"""Freeze the first human study from closed, exposed sprint outputs. No model client."""

import argparse
import csv
import hashlib
import io
import json
import os
import re
import secrets
from collections import defaultdict
from datetime import UTC, datetime

from scripts.prose_common import ROOT, read_json
from scripts.research_cases import digest, local

NAME = "reader-study-01"
ARCHIVE = "codex-sprint-01"
AREA = ROOT / "runs" / "rewrite-research"
PINS = {
    "ALL_ROWS.csv": "704b5a7922b6a0539c081c1c5c3ca71efa681863525b5737673c9680dcda1758",
    "checks/proposed-subset.json": "542bb7d47dfc6b1aade4d2d45321de95ceb777c86696bcca1cde34c9f29b3a1d",
    "checks/verified-rows.json": "abe9ded77bb6ecdf1c2a6b57da6c3a42244afdda7485545eee2e26f02bd296ac",
}
PLAN = "80dfe8821ab4aec4df4df83697c1f0329785e7b2f6508c15dfa5ffc62f66a4d5"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def pinned(path, expected):
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == expected, "Study input changed")
    return raw


def archive_rows(archive):
    """Only the signed-off table and its dev/edit receipts. Never load a mixed split."""
    material = {k: pinned(local(archive, k), v) for k, v in PINS.items()}
    table = list(csv.DictReader(io.StringIO(material["ALL_ROWS.csv"].decode())))
    verified = json.loads(material["checks/verified-rows.json"])["rows"]
    require(len(table) == len(verified) == 388, "Incomplete sprint")
    groups = defaultdict(list)
    for row, proof in zip(table, verified, strict=True):
        task, arm = row["task"], row["arm"]
        n = int(row["checkpoint"])
        require(re.fullmatch(r"dev/edit-[a-f0-9]{64}", task), "Non-exploration task")
        require(re.fullmatch(r"[a-z_]+", arm), "Invalid arm")
        rel = f"campaigns/sprint-{n:06}/round-000001/{arm}/evaluations/{task}.json"
        require(rel == row["receipt"] == proof["receipt"], "Unexpected receipt address")
        data = read_json(local(archive, rel))
        require(data.pop("receipt") == digest(data), "Evaluation checksum mismatch")
        text = data["result"]["rewritten_text"]
        require(
            proof["segment"] == n
            and data["task"] == task
            and data["recipe"] == row["recipe"] == proof["recipe"]
            and data["judge"]["gate"] == row["gate"] == proof["gate"]
            and data["edit_ratio"] * 100 == float(row["retained_pct"])
            and data["markers"]["veto"] == list(filter(None, row["veto"].split(",")))
            and proof["output"] == digest(text),
            "Different recorded result",
        )
        row.update(n=n, text=text, output=proof["output"], edit=data["edit_ratio"])
        groups[task].append(row)
    return groups, json.loads(material["checks/proposed-subset.json"])["items"]


def choose(item, rows):
    # Use an unchanged archived output as D only when the original digest matches exactly.
    source = next(
        (r for r in rows if r["edit"] == 0 and r["output"] == item["draft_digest"]),
        None,
    )
    require(source is not None, "No exact source copy")
    ordered = sorted((r for r in rows if r["n"] > 1), key=lambda r: (r["n"], r["arm"]))
    rejected = next(
        (r for r in ordered if r["method"] == "two_pass" and r["gate"] == "fidelity"),
        None,
    )
    require(
        rejected is not None
        and rejected["receipt"] == item["receipt"]
        and rejected["output"] == item["rejected_digest"]
        and rejected["n"] == item["checkpoint"]
        and rejected["arm"] == item["arm"],
        "Rejected output differs from frozen choice",
    )
    focused = next(
        (
            r
            for r in ordered
            if r["method"] in {"slots", "hybrid"}
            and r["gate"] == "passed"
            and not r["veto"]
        ),
        None,
    )
    small = next((r for r in ordered if 0 < r["edit"] < 0.03), None)
    require(
        small is not None and small["gate"] == "skipped",
        "Missing subthreshold comparator",
    )
    return {"D": source, "R": rejected, "F": focused or source, "M": small}


def panel(groups, subset, seed):
    expected = {
        task
        for task, rows in groups.items()
        if any(
            r["method"] == "two_pass" and r["n"] > 1 and r["gate"] == "fidelity"
            for r in rows
        )
    }
    require(
        len(subset) == len(expected) == 16
        and {x["source"] for x in subset} == expected,
        "Changed exposure set",
    )
    choices = {x["source"]: choose(x, groups[x["source"]]) for x in subset}
    require(len({v["D"]["output"] for v in choices.values()}) == 16, "Duplicate draft")
    require(
        sum(v["F"] is v["D"] for v in choices.values()) == 3, "Changed fallback count"
    )
    size = {t: len(v["D"]["text"].split()) for t, v in choices.items()}
    order = sorted(choices, key=lambda t: (size[t], t))
    controls = set()
    for half in (order[:8], order[8:]):
        controls.update(sorted(half, key=lambda t: digest([seed, "control", t]))[:4])
    cases = []
    for task in order:
        selected = choices[task]
        cases.append(
            {
                "source": task,
                "words": size[task],
                "length_half": "short" if task in order[:8] else "long",
                "human_control": task in controls,
                "focused_fallback": selected["F"] is selected["D"],
                "versions": {
                    k: {"receipt": r["receipt"], "output": r["output"]}
                    for k, r in selected.items()
                },
            }
        )
    return cases


def curator_view(cases, groups, seed):
    """No model, history, arm IDs, allocation flags, ratings, or candidate texts."""
    view = []
    for case in cases:
        key = case["versions"]["D"]["output"]
        draft = next(r["text"] for r in groups[case["source"]] if r["output"] == key)
        view.append({"id": digest([seed, "curator", key])[:18], "draft": draft})
    return sorted(view, key=lambda x: x["id"])


def freeze(area=AREA, *, create=False):
    require(os.environ.get("HARNESS2_NO_DOTENV") == "1", "Set HARNESS2_NO_DOTENV=1")
    pinned(local(area, "next-phase-plan-01/RESEARCH_PLAN.md"), PLAN)
    groups, subset = archive_rows(local(area, ARCHIVE))
    folder = local(area, NAME + "/admin")
    path = local(folder, "allocation.json")
    if create and not path.exists():
        seed = secrets.token_hex(32)
        cases = panel(groups, subset, seed)
        record = {
            "campaign": NAME,
            "archive": ARCHIVE,
            "created": datetime.now(UTC).isoformat(),
            "protocol": PLAN,
            "sources": PINS,
            "seed": seed,
            "cases": cases,
            "purpose": "Exposed development only. No confirmation or promotion.",
            "bias": "Same-family taste bias is possible for the archived writer and judge.",
            "curator_digest": digest(curator_view(cases, groups, seed)),
        }
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        # Publish by exclusive creation. A failed or modified freeze is never silently redrawn.
        with path.open("x", encoding="utf-8") as f:
            json.dump({"content": record, "receipt": digest(record)}, f, indent=2)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
    envelope = read_json(path)
    record = envelope["content"]
    require(
        envelope["receipt"] == digest(record)
        and record["campaign"] == NAME
        and record["sources"] == PINS
        and record["protocol"] == PLAN
        and record["archive"] == ARCHIVE,
        "Changed allocation",
    )
    cases = panel(groups, subset, record["seed"])
    require(cases == record["cases"], "Different assignments")
    require(
        digest(curator_view(cases, groups, record["seed"])) == record["curator_digest"],
        "Different source-only view",
    )
    return {
        "campaign": NAME,
        "receipt": envelope["receipt"],
        "drafts": len(cases),
        "rejected": len(cases),
        "focused": sum(not c["focused_fallback"] for c in cases),
        "unchanged_fallbacks": sum(c["focused_fallback"] for c in cases),
        "small": len(cases),
        "human_control_slots": sum(c["human_control"] for c in cases),
        "status": "allocation_verified",
        "new_inference_calls": 0,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "verify"])
    args = parser.parse_args()
    print(json.dumps(freeze(create=args.action == "freeze"), indent=2))
