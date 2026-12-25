"""Persist proposal opportunities and adapt on compatible development evidence."""
import json
import math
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
    if family == "hybrid":
        return "routing"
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


def match_key(score, *, varying="method_family"):
    """Official comparisons vary method alone. Never wildcard an unknown condition."""
    fields = ("task", "tier", "task_kind", "input_digest", "scope", "writer", "judge", "rubric", "role")
    if any(not isinstance(score.get(k), str) or not score[k].strip() for k in fields):
        return None
    inputs, sample, budget = (score.get(k) for k in ("allowed_inputs", "sampling", "budget"))
    if (not isinstance(inputs, list) or not inputs or any(not isinstance(k, str) or not k for k in inputs)
            or type(budget) is not int or budget < 0 or not isinstance(sample, dict)
            or not isinstance(sample.get("strategy"), str) or not sample["strategy"]):
        return None
    if (score["tier"] not in ("poor", "mediocre", "strong") or not score.get("method_family")
            or type(score.get("calls")) is not int or not 0 <= score["calls"] <= budget):
        return None
    if budget:
        temp = sample.get("temperature")
        temps = temp if isinstance(temp, list) else [temp]
        if (sample.get("model") != score["writer"] or not temps or
                any(type(t) not in (int, float) or not math.isfinite(t) for t in temps)):
            return None
    elif sample != {"strategy": "offline"} or score["writer"] != "offline":
        return None
    # The host may predeclare one axis for an exploratory contrast. Official
    # transfers always use the method-only key, independently of that declaration.
    if varying not in ("method_family", "temperature", "strategy", "scope", "writer"):
        raise ValueError("Unsupported comparison axis")
    fixed = dict(sample)
    if varying == "writer":
        fixed.pop("model", None)
    elif varying in ("temperature", "strategy"):
        fixed.pop(varying, None)
    method = None if varying == "method_family" else score["method_family"]
    return (*(score[k] for k in fields if k != varying), tuple(sorted(inputs)),
            json.dumps(fixed, sort_keys=True), budget, varying, method)


def record(state, slots, trials, *, verified, research_only=False, varying="method_family"):
    if not research_only and varying != "method_family":
        raise ValueError("Official schedules compare methods only")
    if research_only:
        # Never mutate the official allocation, even if a caller supplies verified=True.
        state = state.setdefault("exploratory_schedule", {})
        verified = False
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
            if gate != "passed" or type(delta) not in (int, float) or not math.isfinite(delta):
                delta = None
            outcomes.append({"task": row["task"], "tier": row.get("quality_tier", "mediocre"),
                             "status": "skipped" if gate == "noop" else gate,
                             "quality_delta": delta, "reason": verdict.get("reason"),
                             "match_key": None})
            if delta is not None:
                scores.append({"task": row["task"], "quality": delta,
                               "tier": row.get("quality_tier"),
                               "win": bool(delta > 0 and row.get("quality_tier") != "strong" and verdict.get("comparisons", {}).get("draft", {}).get("material_win")),
                               "calls": row["result"].get("llm_calls"),
                               **{k: row.get(k) for k in ("task_kind", "input_digest", "allowed_inputs",
                                                         "writer", "sampling", "budget", "role", "method_family")},
                               "paired_delta": row.get("support_comparison", {}).get("paired_delta"),
                               "judge": row.get("judge_model"),
                               "rubric": verdict.get("rubric"),
                               "scope": row.get("scope")})
                signature = match_key(scores[-1], varying=varying)
                if signature is not None:
                    outcomes[-1]["match_key"] = json.dumps(signature, separators=(",", ":"))
        assigned = set(trial.get("assigned_tasks", [r["task"] for r in rows if r["task"].startswith("dev/")]))
        accounted = {o["task"] for o in outcomes}
        for task in sorted(assigned - accounted):
            outcomes.append({"task": task, "tier": None, "status": "unjudged",
                             "quality_delta": None, "reason": "missing_assignment"})
        plan["completed"].append({**slot, "varying": varying, "status": trial["stage"], "scores": scores, "outcomes": outcomes,
                                  "assigned_tasks": sorted(assigned),
                                  "safe": bool(outcomes) and accounted == assigned and len(outcomes) == len(rows) == len(assigned)
                                  and all(o["status"] == "passed" and o["match_key"] for o in outcomes)
                                  and all(o["tier"] != "strong" or (o["quality_delta"] is not None and o["quality_delta"] >= 0)
                                          for o in outcomes)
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
    if verified is True and not research_only:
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
                    def by_task(records):
                        groups = {}
                        for record in records:
                            for score in record["scores"]:
                                key = match_key(score)
                                if key is not None:
                                    groups.setdefault(key, []).append(score["quality"])
                        return {key: mean(values) for key, values in groups.items()}
                    left, right = by_task(entries), by_task(other)
                    overlap = left.keys() & right.keys()
                    wins = [(r["id"], s["task"].split("__")[0]) for r in good for s in r["scores"]
                            if s["win"] and match_key(s) in overlap]
                    if (len({trial for trial, _ in wins}) < 2 or len({book for _, book in wins}) < 2
                            or not any(key[1] == "strong" for key in overlap)):
                        continue
                    tiers = {key: key[1] for key in overlap}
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


def revision_schedule(*, slots, writer_cap):
    """Finite exploratory options. Never spend the official allocation."""
    if type(slots) is not int or type(writer_cap) is not int or not 0 < slots <= sum(INITIAL.values()) or writer_cap < 0:
        raise ValueError("Explicit bounded schedule required")
    plan = reserve({}, slots)
    for slot in plan:
        if slot["approach"] == "narrative-plan":
            slot.update(approach="sentence-revision", family="prompt")
    return dict(slots=plan, writer_cap=writer_cap, official_transfers=False)


def retire_hypothesis(branch, hypothesis, assigned, outcomes, *, required, terminal, retry):
    """Only the branch loses this exact experiment. Never reassign spent slots."""
    ledger = branch.setdefault("retired", {})
    if hypothesis in ledger:
        return ledger[hypothesis]
    if len(set(assigned)) != len(assigned) or not outcomes.keys() <= set(assigned) or not retry:
        raise ValueError("Invalid opportunities")
    if any(x in ("quota", "timeout", "unavailable", "interrupted") for x in outcomes.values()):
        return {"reason": "paused"}
    remaining = [k for k in assigned if k not in outcomes]
    hits = sum(v == "useful" for v in outcomes.values())
    if any(v in ("invalid", "duplicate") for v in outcomes.values()):
        reason = "invalid_or_duplicate"
    elif terminal and sum(v == terminal for v in outcomes.values()) >= 2:
        reason = "repeated_failure"
    elif hits + len(remaining) < required:
        reason = "unreachable"
    else:
        return None
    ledger[hypothesis] = dict(reason=reason, attempts=len(outcomes), retry=retry,
                              counterevidence=dict(outcomes), unspent=len(remaining),
                              skipped=[dict(task=k, status="skipped", delta=None) for k in remaining])
    return ledger[hypothesis]
