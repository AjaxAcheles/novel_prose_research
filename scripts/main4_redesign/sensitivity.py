"""Local fixed-panel sensitivity. No reconstructed text leaves the audit."""

import json
from collections import defaultdict

from scripts import research_markers as marks
from scripts import research_rd4 as rd4
from scripts.main4_redesign import marker_audit as m
from scripts.main4_redesign.common import AREA, check, data, freeze, require
from scripts.research_cases import digest, local
from scripts.research_sprint import qualify


def watch_metadata():
    p = local(AREA, "continuous-watch-01/reviews/000038.json")
    r = json.loads(p.read_bytes())
    require(r["receipt"] == digest(r["content"]), "Watch receipt drift")
    match = [q for q in r["content"]["rows"] if "dimly light" in q["markers"]["added"]]
    require(len(match) == 1, "Watch scope")
    row = match[0]
    return {
        "separate": True,
        "gate": row["gate"],
        "net": row["markers"]["count"],
        "multiword": [k for k in row["markers"]["added"] if " " in k],
        "after_removing_dimly_light": m.reasons(row["markers"], {"dimly light"}, True),
    }


def weights(text):
    values = defaultdict(float)
    for _, _, name, w in marks.matches(text, corrected=True):
        values[name] += w
    return values


def subtract(obj, deleted, masses):
    before, after = obj["before"], obj["after"]

    def metric(side, w):
        c = side["corrected"]
        mass = c["weighted"] - sum(w.get(k, 0) for k in deleted)
        n = c["count"] - sum(c["phrases"].get(k, 0) for k in deleted)
        return n, 1000 * mass / max(1, side["tokens"])

    a, da = metric(before, masses[0])
    b, db = metric(after, masses[1])
    delta = obj["changes"]["corrected"]
    revised = {
        k: {name: n for name, n in delta[k].items() if name not in deleted}
        for k in ("added", "removed")
    }
    return revised | {"density": db - da, "count": b - a}


def execute(verify=False):
    check()
    original = data("veto/assignments.json")
    keys = sorted({k for r in original for k in r["added"]} | m.EIGHT)
    require(len(keys) <= 64, "Not bounded")
    trials = {k: {k} for k in keys} | {
        "original": set(),
        "no_veto": set(),
        "both_sides_eight": m.EIGHT,
    }
    summary = {
        key: {
            "round_actions": [],
            "retirements": [],
            "joint": 0,
            "shortlist_rows": 0,
            "removed": 0,
            "created": 0,
            "monitor_changes": 0,
            "pending_changes": 0,
        }
        for key in trials
    }
    stories = {k: defaultdict(dict) for k in trials}
    for n, panel, meta, state, arms, plan, hist, report in m.local_rounds():
        before = m.outcome(panel, state, arms, plan, hist)
        review = m.read(f"reviews/{n:06}.json")
        review_rows = {r["receipt"]: r for r in review["rows"]}
        bind = {item: (weights(row["source"]), weights(row["text"])) for item, row in meta.items()}
        for label, missing in trials.items():
            result = summary[label]
            edits = {}
            measurements = {}
            for (arm, task), row in meta.items():
                record = panel[arm][task]
                obj = record["markers"]
                delta = subtract(obj, missing, bind[arm, task])
                if not missing:
                    d = obj["changes"]["corrected"]
                    require(
                        d["count"] == delta["count"]
                        and abs(d["density"] - delta["density"]) < 1e-8,
                        "Diagnostic drift",
                    )
                    delta = d
                veto = m.reasons(delta) if label != "no_veto" else []
                result["removed"] += bool(obj["veto"]) and not veto
                result["created"] += bool(veto) and not obj["veto"]
                if obj["veto"] != veto:
                    edits[arm, task] = veto
                measurements[arm, task] = delta
            after = m.changes(panel, edits)
            if edits:
                alt = m.outcome(after, state, arms, plan, hist)
                impact = m.decision_delta(before, alt)
                if impact["action"]:
                    result["round_actions"].append(n)
                if impact["retirement_changed"]:
                    result["retirements"].append(n)
                result["monitor_changes"] += int(impact["active_changed"])
                result["pending_changes"] += int(impact["pending_changed"])
            for (arm, task), row in meta.items():
                changed = after[arm][task]
                eligible = rd4.qualifies(changed)
                result["joint"] += eligible
                if review["phase"] == "comparison":
                    continue
                observed = review_rows[row["path"]]
                projection = observed | {
                    "eligible": eligible,
                    "markers": measurements[arm, task],
                    "veto": changed["markers"]["veto"],
                }
                if qualify([projection]):
                    result["shortlist_rows"] += 1
                    stories[label][digest(arms[arm])].setdefault(task, observed["fingerprint"])
    for label, blocks in stories.items():
        summary[label]["shortlisted_recipes"] = sum(
            len(set(group.values())) >= 2 for group in blocks.values()
        )
    prior = json.loads(local(m.ROOT, "SHORTLIST.json").read_bytes())
    require(
        summary["original"]["shortlisted_recipes"] == len(prior["candidates"])
        and prior["promotion"] is False,
        "Final record mismatch",
    )
    out = {
        "key_count": len(keys),
        "watch": watch_metadata(),
        "trials": summary,
        "action_sensitive": {
            k: summary[k]["round_actions"] for k in keys if summary[k]["round_actions"]
        },
        "new_vetoes": {k: summary[k]["created"] for k in keys if summary[k]["created"]},
        "different_recipe_count": [
            k for k, r in summary.items() if r["shortlisted_recipes"] != len(prior["candidates"])
        ],
    }
    freeze("veto/sensitivity.json", out, verify)
    return out


if __name__ == "__main__":
    r = execute()
    print({k: v for k, v in r.items() if k != "trials"})
    print([r["trials"][k] for k in ("original", "no_veto", "both_sides_eight")])
