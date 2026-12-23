"""Persist proposal opportunities and adapt on compatible development evidence."""
from collections import Counter
from statistics import mean

SUPPORT = ("passage-selector", "fidelity-checker", "alternative-ranker", "partial-recovery")
SPECIALTY = (*SUPPORT, "pretrained-editor")
INITIAL = {**dict.fromkeys(SPECIALTY, 1), "routing": 3, "full-scene": 3,
           "narrative-plan": 3, "voice-context": 3, "competing": 3}
OFFLINE = ("algorithmic", "classifier", "local-model")
OPENING = ("pretrained-editor", "passage-selector", "fidelity-checker", "routing", "full-scene")
FAMILY = {**dict.fromkeys(SUPPORT, "hybrid"), "pretrained-editor": "local-model", "routing": "hybrid", "full-scene": "full-scene",
          "narrative-plan": "narrative-plan", "voice-context": "voice-context",
          "competing": "competing"}


def approach(family):
    if family in SPECIALTY:
        return family
    if family == "local-model":
        return "pretrained-editor"
    return next((key for key, value in FAMILY.items() if value == family), None)


def allocation(state):
    plan = state.get("research_schedule")
    if plan is None:
        return {"cycle": 0, "counts": dict(INITIAL), "completed": [], "history": [], "version": 2}
    if "standalone" in plan["counts"]:
        return {"cycle": plan["cycle"] + 1, "counts": dict(INITIAL), "completed": [],
                "history": [*plan["history"], {"legacy_schedule": plan}], "version": 2}
    return plan


def reserve(state, count):
    """Spread all methods across a cycle rather than exhaust one family at a time."""
    plan = allocation(state)
    used = Counter(row["approach"] for row in plan["completed"])
    result = []
    for _ in range(min(count, sum(plan["counts"].values()) - len(plan["completed"]))):
        offset = len(plan["completed"]) + len(result)
        # Mix standalone, support and writer proposals in the first batch.
        if plan["cycle"] == 0 and offset < len(OPENING) and used[OPENING[offset]] < plan["counts"][OPENING[offset]]:
            method = OPENING[offset]
        else:
            method = min((k for k in INITIAL if used[k] < plan["counts"][k]),
                         key=lambda k: (used[k] / plan["counts"][k], list(INITIAL).index(k)))
        family = FAMILY[method]
        index = len(plan["completed"]) + len(result) + 1
        result.append({"id": f"cycle-{plan['cycle']+1:04d}-proposal-{index:02d}",
                       "approach": method, "family": family})
        used[method] += 1
    return result


def record(state, slots, trials, *, verified):
    plan = allocation(state)
    state["research_schedule"] = plan
    for slot, trial in zip(slots, trials, strict=True):
        if any(row["id"] == slot["id"] for row in plan["completed"]):
            continue
        rows = trial.get("rows", [])
        scores = []
        outcomes = []
        for row in rows:
            if not row["task"].startswith("dev/"):
                continue
            verdict = row["judge"]
            delta = verdict.get("quality_delta")
            gate = verdict["gate"]
            if gate in ("skipped", "unjudged", "noop"):
                delta = None
            elif verdict["gate"] in ("fidelity", "diversity", "constraints"):
                delta = -1
            outcomes.append({"task": row["task"], "tier": row.get("quality_tier", "mediocre"),
                             "status": "skipped" if gate == "noop" else gate,
                             "quality_delta": delta, "reason": verdict.get("reason")})
            if delta is not None:
                scores.append({"task": row["task"], "quality": delta,
                               "tier": row.get("quality_tier", "mediocre"),
                               "win": bool(delta > 0 and row.get("quality_tier") != "strong" and verdict.get("comparisons", {}).get("draft", {}).get("material_win")),
                               "calls": row["result"]["llm_calls"],
                               "writer": row["result"].get("rewrite_model"),
                               "judge": row.get("judge_model"),
                               "rubric": verdict.get("rubric"),
                               "scope": row.get("scope")})
        assigned = set(trial.get("assigned_tasks", [r["task"] for r in rows if r["task"].startswith("dev/")]))
        accounted = {o["task"] for o in outcomes}
        for task in sorted(assigned - accounted):
            outcomes.append({"task": task, "tier": None, "status": "unjudged",
                             "quality_delta": None, "reason": "missing_assignment"})
        plan["completed"].append({**slot, "status": trial["stage"], "scores": scores, "outcomes": outcomes,
                                  "assigned_tasks": sorted(assigned),
                                  "safe": bool(outcomes) and accounted == assigned and len(outcomes) == len(rows)
                                  and all(o["quality_delta"] is not None for o in outcomes)
                                  and any(o["tier"] == "strong" and o["status"] == "passed" for o in outcomes)
                                  and not trial["metrics"].get("strong_control_losses", 0)
                                  and not trial["metrics"].get("fidelity_failures", 0)
                                  and trial["metrics"].get("diversity_passed", False)
                                  and not trial["metrics"].get("protected_regressions", 0)
                                  and not trial["metrics"].get("unacceptable_tradeoffs", 0)
                                  and not trial["metrics"].get("incomplete", 0)})
    if len(plan["completed"]) != sum(plan["counts"].values()):
        return
    old = dict(plan["counts"])
    counts = dict(old)
    transfers = []
    # Only compare methods with matched tasks and a repeated, safe material win.
    if verified:
        grouped = {key: [row for row in plan["completed"] if row["approach"] == key and row["safe"]]
                   for key in INITIAL if key not in SPECIALTY}
        for _ in range(2):
            options = []
            for recipient, entries in grouped.items():
                good = [r for r in entries if r["safe"] and any(s["win"] for s in r["scores"])]
                books = {s["task"].split("/")[-1].split("__")[0] for r in good
                         for s in r["scores"] if s["win"]}
                if len(good) < 2 or len(books) < 2:
                    continue
                for donor, other in grouped.items():
                    if donor == recipient or counts[donor] <= 1:
                        continue
                    def signature(score):
                        return (score["task"], score["writer"], score["judge"], score["rubric"], score["scope"])
                    def by_task(records):
                        groups = {}
                        for record in records:
                            for score in record["scores"]:
                                groups.setdefault(signature(score), []).append(score["quality"])
                        return {key: mean(values) for key, values in groups.items()}
                    left, right = by_task(entries), by_task(other)
                    overlap = left.keys() & right.keys()
                    if len({key[0] for key in overlap}) < 2:
                        continue
                    tiers = {signature(s): s["tier"] for r in entries + other for s in r["scores"]}
                    weights = {"poor": .5, "mediocre": .3, "strong": .2}
                    effects = {tier: mean(left[t]-right[t] for t in overlap if tiers[t]==tier)
                               for tier in weights if any(tiers[t]==tier for t in overlap)}
                    gain = sum(weights[t]*v for t,v in effects.items()) / sum(weights[t] for t in effects)
                    if gain > .05:
                        options.append((gain, recipient, donor, sorted({key[0] for key in overlap})))
            if not options:
                break
            gain, recipient, donor, overlap = max(options)
            counts[recipient] += 1
            counts[donor] -= 1
            transfers.append({"from": donor, "to": recipient, "matched_quality_gain": gain, "tasks": overlap})
    plan["history"].append({"cycle": plan["cycle"] + 1, "old": old, "new": counts,
                            "transfers": transfers, "results": plan["completed"], "verified": verified})
    plan.update(cycle=plan["cycle"] + 1, counts=counts, completed=[])
