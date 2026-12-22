"""Persist proposal opportunities and adapt on compatible development evidence."""
from collections import Counter
from statistics import mean

INITIAL = {"standalone": 5, "routing": 3, "full-scene": 3,
           "narrative-plan": 3, "voice-context": 3, "competing": 3}
OFFLINE = ("algorithmic", "classifier", "local-model")
OPENING = ("standalone", "standalone", "standalone", "routing", "full-scene")
FAMILY = {"routing": "hybrid", "full-scene": "full-scene",
          "narrative-plan": "narrative-plan", "voice-context": "voice-context",
          "competing": "competing"}


def approach(family):
    if family in OFFLINE:
        return "standalone"
    return next((key for key, value in FAMILY.items() if value == family), None)


def allocation(state):
    return state.get("research_schedule", {"cycle": 0, "counts": dict(INITIAL), "completed": [], "history": []})


def reserve(state, count):
    """Spread all methods across a cycle rather than exhaust one family at a time."""
    plan = allocation(state)
    used = Counter(row["approach"] for row in plan["completed"])
    result = []
    for _ in range(min(count, sum(plan["counts"].values()) - len(plan["completed"]))):
        offset = len(plan["completed"]) + len(result)
        # Start a fresh cycle of research with all three offline specialties,
        # a trained hybrid and a writer-led method before allocating the rest.
        # The remaining slots still enforce the full cycle's 25% initial budget.
        if plan["cycle"] == 0 and offset < len(OPENING) and used[OPENING[offset]] < plan["counts"][OPENING[offset]]:
            method = OPENING[offset]
        else:
            method = min((k for k in INITIAL if used[k] < plan["counts"][k]),
                         key=lambda k: (used[k] / plan["counts"][k], list(INITIAL).index(k)))
        family = (OFFLINE[(plan["cycle"] + used[method]) % len(OFFLINE)]
                  if method == "standalone" else FAMILY[method])
        index = len(plan["completed"]) + len(result) + 1
        result.append({"id": f"cycle-{plan['cycle']+1:04d}-proposal-{index:02d}",
                       "approach": method, "family": family})
        used[method] += 1
    return result


def record(state, slots, trials, *, verified):
    plan = state.setdefault("research_schedule", allocation(state))
    for slot, trial in zip(slots, trials, strict=True):
        if any(row["id"] == slot["id"] for row in plan["completed"]):
            continue
        rows = trial.get("rows", [])
        scores = []
        for row in rows:
            if not row["task"].startswith("dev/"):
                continue
            verdict = row["judge"]
            delta = verdict.get("quality_delta")
            if verdict["gate"] == "noop":
                delta = 0
            elif verdict["gate"] in ("fidelity", "diversity", "constraints"):
                delta = -1
            if delta is not None:
                scores.append({"task": row["task"], "quality": delta,
                               "tier": row.get("quality_tier", "mediocre"),
                               "win": bool(delta > 0 and verdict.get("comparisons", {}).get("draft", {}).get("material_win")),
                               "calls": row["result"]["llm_calls"]})
        plan["completed"].append({**slot, "status": trial["stage"], "scores": scores,
                                  "safe": not trial["metrics"].get("fidelity_failures", 0)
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
        grouped = {key: [row for row in plan["completed"] if row["approach"] == key]
                   for key in INITIAL}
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
                    def by_task(records):
                        return {task: mean(s["quality"] for r in records for s in r["scores"] if s["task"] == task)
                                for task in {s["task"] for r in records for s in r["scores"]}}
                    left, right = by_task(entries), by_task(other)
                    overlap = left.keys() & right.keys()
                    if len(overlap) < 2:
                        continue
                    tiers = {s["task"]: s["tier"] for r in entries + other for s in r["scores"]}
                    weights = {"poor": .5, "mediocre": .3, "strong": .2}
                    effects = {tier: mean(left[t]-right[t] for t in overlap if tiers[t]==tier)
                               for tier in weights if any(tiers[t]==tier for t in overlap)}
                    gain = sum(weights[t]*v for t,v in effects.items()) / sum(weights[t] for t in effects)
                    if gain > .05:
                        options.append((gain, recipient, donor, sorted(overlap)))
            if not options:
                break
            gain, recipient, donor, overlap = max(options)
            counts[recipient] += 1
            counts[donor] -= 1
            transfers.append({"from": donor, "to": recipient, "matched_quality_gain": gain, "tasks": overlap})
    plan["history"].append({"cycle": plan["cycle"] + 1, "old": old, "new": counts,
                            "transfers": transfers, "results": plan["completed"], "verified": verified})
    plan.update(cycle=plan["cycle"] + 1, counts=counts, completed=[])
