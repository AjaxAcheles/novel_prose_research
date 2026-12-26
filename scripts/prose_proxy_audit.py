#!/usr/bin/env python3
"""Read-only sensitivity checks on settled proxy assessments and their evidence."""

import json
from collections import Counter
from copy import deepcopy

from scripts import prose_proxy_study as study
from scripts.prose_common import read_json
from scripts.prose_proxy_gates import decide_a
from scripts.prose_proxy_local import unpack
from scripts.prose_proxy_results import assess, summarize
from scripts.prose_proxy_review import agreements, direction, texts
from scripts.prose_reader_study import ARCHIVE, AREA, require
from scripts.research_cases import digest, local


def second_site_only(proof, record):
    """Sensitivity ONLY. Omitted optional second location cannot supply scene evidence."""
    if proof["done_reason"] != "stop":
        return None
    try:
        data = json.loads(proof["raw"])
    except ValueError:
        return None
    required = {"prefer", "id1", "effect1", "scope", "offsetting_loss", "stock"}
    if not isinstance(data, dict) or set(data) - {"id2", "effect2"} != required:
        return None
    if (
        data["prefer"] not in record["names"]
        or data["scope"] != "local"
        or data["id1"] not in record["changed"]
        or not study.present(data["effect1"])
        or data["effect1"].strip().casefold() == "none"
        or data["offsetting_loss"] not in ("yes", "no", "unclear")
        or data["stock"]
        not in (
            "resolved",
            "retained",
            "displaced",
            "meaning_lost",
            "unclear",
            "absent",
        )
        or any(data.get(k, "") not in ("", "none") for k in ("id2", "effect2"))
    ):
        return None
    return {**data, "id2": "none", "effect2": "none"}


def dispute_evidence(root, source, disputes, facts):
    """Recheck both quotations and their association with the exact recorded case."""
    for r in disputes:
        key = r["case"]
        row = source[key]
        original, rejected = (row["texts"][k] for k in "DR")
        require(r["old"] in original and r["new"] in rejected, "Wrong case")
        unit = key + "-" + digest(rejected)
        slot = digest(["fidelity", unit])
        path = local(root, f"receipts/{slot}.json")
        record = read_json(path)
        require(r["local_receipt"] in {record["receipt"], slot}, "Wrong local receipt")
        answer = unpack(record)["value"]
        require(
            answer == facts[key][digest(rejected)]["review"]
            and r["local_verdict"] == answer["status"]
            and r["local_finding"] == answer["difference"]
            and r["old"] in answer["source_quote"]
            and r["new"] in answer["revision_quote"],
            "Invalid audit claim",
        )
        historical = read_json(local(AREA / ARCHIVE, r["archive_receipt"]))
        require(
            historical.pop("receipt") == digest(historical)
            and historical["task"] == row["task"]
            and historical["result"]["rewritten_text"] == rejected
            and any(
                f["effect"] == r["original_finding"]
                for f in historical["judge"]["story_audit"]["findings"]["introduced"]
            ),
            "Archived finding mismatch",
        )


def audit(root):
    data = study.completed(root, "results")
    roles = {n: study.completed(root, n) for n in study.ROLES}
    source = study.source_cases()
    rows = {r["case"]: r for r in data["rows"]}
    disputes = study.completed(root, "disputes")
    dispute_evidence(root, source, disputes, roles["fidelity"])
    gate = decide_a(data["rows"], disputes)
    items = []
    relaxed = []
    by_reader = [Counter(), Counter()]
    for key, case in source.items():
        v = texts(case, key, roles["salvage"], roles["control"])
        reads = [roles[s][key] for s in ("read1", "read2")]
        traces = [deepcopy(roles[s][key]) for s in ("trace1", "trace2")]
        for uid, pairs in agreements(v, *reads).items():
            pair = pairs[0]
            winner = pair[0 if direction(reads[0], pair) == "left" else 1]
            item = {"case": key, "pairs": pairs, "first": winner, "readers": []}
            for i, trace in enumerate(traces):
                record = trace[uid]
                note = record["note"]
                if not note:
                    slot = digest(["trace" + str(i + 1), key + "-" + uid])
                    proof = unpack(read_json(local(root, "receipts/" + slot + ".json")))
                    note = second_site_only(proof, record)
                    if note:
                        record["note"] = note
                        by_reader[i]["optional_only"] += 1
                else:
                    by_reader[i]["strict"] += 1
                status = "missing"
                if note:
                    choice = note["prefer"]
                    if choice in record["names"]:
                        chosen = record["output_ids"][record["names"].index(choice)]
                        status = (
                            "sustained" if chosen == digest(v[winner]) else "reversed"
                        )
                    else:
                        status = "abstain"
                by_reader[i][status] += 1
                item["readers"].append(status)
            items.append(item)
        pairs = {
            c: assess(c, v, reads, roles["fidelity"][key], traces, roles["curate"][key])
            for c in rows[key]["pairs"]
        }
        recovery = (
            rows[key]["proper"]
            and pairs["SD"]["material"] == "W"
            and (pairs["RD"]["safety"][0] == "hard" or pairs["SR"]["local"] == "W")
        )
        relaxed.append({**rows[key], "pairs": pairs, "recovery": recovery})
    summary = {
        "bias": study.BIAS,
        "conditions": "Optional second-location fields may be absent only for an otherwise valid local reply. No extra calls. This cannot alter primary outcomes.",
        "traces": items,
        "readers": list(map(dict, by_reader)),
        "sensitivity": summarize(relaxed),
        "routes": decide_a(relaxed, disputes)["routes"],
        "recurrent_when_dropping_one": {
            k: len({d["case"] for d in disputes if d["case"] != k}) >= 2 for k in rows
        },
        "promotion": False,
    }
    study.snapshot(root, "gate-a", gate)
    study.snapshot(root, "trace-audit", summary)
    return gate, summary


if __name__ == "__main__":
    decision, details = audit(study.ROOT)
    print(decision["routes"], details["readers"], details["routes"])
