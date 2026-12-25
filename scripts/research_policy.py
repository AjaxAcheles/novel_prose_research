"""Reversible research versions. No writing checkpoint or promotion capability."""

import json
import subprocess
import tempfile
from copy import deepcopy
from pathlib import Path
from statistics import mean

from scripts.provisional_seed.revision import SELECTIONS
from scripts.research_cases import digest
from scripts.research_ledger import transaction

BASE = {"version": "policy-v1", "selection": "baseline", "parent": None}
RISK = {"mechanics": 2, "search": 3, "craft": 4}
RESOURCES = ("writer", "judge", "research", "repair")
FAILURES = ("no_target", "echo", "copy", "veto", "fidelity", "fidelity_uncertain", "unchanged", "skipped", "invalid")


def filtered(observations):
    # No case identities, control rows, sources, free text or response payloads.
    rows = {digest(o): {"reason": o["reason"], "count": o["count"], "citation": digest(o)[:16]}
            for o in observations if o["reason"] in FAILURES
            and type(o["count"]) is int and 0 < o["count"] <= 100000}
    return sorted(rows.values(),key=lambda row:(-row["count"],row["citation"]))[:12]


def isolated(source, view):
    from scripts.candidate_isolation import _namespace

    payload = json.dumps({"source": source, "view": view})
    if len(payload.encode()) > 32768:
        raise ValueError("Oversize policy input")
    command = [
        *_namespace(),
        "--ro-bind",
        str(Path(__file__).with_name("research_policy_worker.py").resolve()),
        "/policy.py",
        "--chdir",
        "/tmp",
        "/usr/bin/python3",
        "-IS",
        "/policy.py",
    ]
    with tempfile.TemporaryFile() as output:
        result = subprocess.run(
            command,
            input=payload.encode(),
            stdout=output,
            stderr=subprocess.DEVNULL,
            timeout=6,
            check=False,
        )
        output.seek(0)
        raw = output.read(16385)
    if result.returncode or len(raw) >= 16384:
        raise ValueError("Policy worker failed")
    return json.loads(raw)


def validate_decision(d, active, evidence, caps):
    if set(caps) != set(RESOURCES) or any(type(n) is not int or n < 0 for n in caps.values()):
        raise ValueError("Invalid policy costs")
    fields = {
        "baseline",
        "selection",
        "component",
        "prediction",
        "primary",
        "gain",
        "costs",
        "confirm",
        "stop",
        "rollback",
        "citation",
        "dimension",
        "successor",
    }
    # A target selector is at least search risk. Two-case mechanics checks are isolated.
    if (
        not isinstance(d, dict)
        or set(d) != fields
        or d["baseline"] != digest(active)
        or d["selection"] not in SELECTIONS
        or d["selection"] == active["selection"]
        or d["component"] not in RISK
        or type(d["confirm"]) is not int
        or d["confirm"] != RISK[d["component"]]
        or d["component"] == "mechanics"
        or d["dimension"] != ("DOM" if d["component"] == "craft" else "INV")
        or d["primary"] not in ("yield", "writer", "judge", "research")
        or d["gain"] != (2 if d["primary"] == "yield" else 0.2)
        or d["prediction"] not in FAILURES
        or d["stop"] != "unreachable"
        or d["rollback"] != "safety-or-two-losses"
        or not any(o["citation"] == d["citation"] and o["reason"] == d["prediction"] for o in evidence)
        or digest(d["costs"]) != digest(caps)
        or d["successor"] not in ("recent", "frequency")
    ):
        raise ValueError("Invalid or unauthorized successor")
    return deepcopy(d)


def propose_successor(
    active, observations, caps, *, source=None, judge=None, ledger=None, arm=None, trial=None, retired=()
):
    if active.get("version") == "evidence-v2":
        from scripts.research_decision import decide
        if source is not None or judge is not None:
            raise ValueError("The matched decision is offline and host-validated")
        return decide(active, observations, caps, retired)["proposal"]
    evidence = filtered(observations)
    if not evidence:
        return None
    # Legacy synthetic simulations use a bounded, deterministic single-unit view.
    # The matched procedure compares typed evidence before choosing any intervention.
    item = evidence[0]
    choices = {"no_target": "broad", "echo": "broad", "copy": "long"}
    selection = choices.get(item["reason"], "baseline")
    permitted = [s for s in SELECTIONS if s != active["selection"] and s not in retired]
    if not permitted:
        return None
    if selection not in permitted:
        selection = next(s for s in ("broad", "long", "low-coverage", "baseline") if s in permitted)
    draft = {
        "baseline": digest(active),
        "selection": selection,
        "component": "search",
        "dimension": "INV",
        "prediction": item["reason"],
        "citation": item["citation"],
        "primary": "yield",
        "gain": 2,
        "costs": caps,
        "confirm": 3,
        "stop": "unreachable",
        "rollback": "safety-or-two-losses",
        "successor": "frequency" if active.get("successor") != "frequency" else "recent",
    }
    view = {"evidence": evidence, "template": draft, "selections": permitted}
    if source is not None:
        draft = isolated(source, view)
    elif judge is not None:
        # Only a host-budgeted isolated CodexJudge may be used here, never the writer.
        import os

        from scripts.candidate_isolation import CodexJudge
        from scripts.research_ledger import Ledger
        from scripts.story_contract import JUDGE

        if (
            type(judge) is not CodexJudge
            or judge.model != JUDGE
            or not isinstance(ledger, Ledger)
            or not trial
            or not caps["research"]
            or not os.environ.get("PROSE_BOUNDED_GATE")
        ):
            raise ValueError("Independent policy session required")
        prompt = (
            "Return one JSON decision following template. Change only selection "
            "or successor (recent or frequency). " + json.dumps(view)
        )
        draft = json.loads(
            ledger.call(
                arm,
                trial,
                "policy",
                JUDGE,
                {"tools": "disabled"},
                prompt,
                0,
                "research",
                lambda: judge.call(prompt, None, "policy-" + digest([trial, arm, view])).text,
                lambda raw: validate_decision(json.loads(raw), active, evidence, caps),
            )
        )
    result = validate_decision(draft, active, evidence, caps)
    if result["selection"] not in permitted:
        raise ValueError("Retired intervention requires new evidence")
    return result


def fork_trial(active, proposal, snapshot):
    if proposal["baseline"] != digest(active) or digest(snapshot["caps"]) != digest(proposal["costs"]):
        raise ValueError("Unmatched starting conditions")
    challenger = {
        "version": active["version"],
        "parent": digest(active),
        "selection": proposal["selection"],
        "successor": proposal["successor"],
        "decision": digest(proposal),
    }
    return {
        key: {"policy": deepcopy(policy), "snapshot": deepcopy(snapshot), "retired": {}}
        for key, policy in (("base", active), ("challenger", challenger))
    }


def summary(rows):
    useful = {}
    costs = dict.fromkeys(RESOURCES, 0)
    wins = 0
    for key, row in rows.items():
        if set(row["cost"]) != set(costs):
            raise ValueError("Missing attempt counts")
        for name, n in row["cost"].items():
            if type(n) is not int or n < 0:
                raise ValueError("Invalid cost")
            costs[name] += n
        if row["status"] == "judged":
            if (
                row["gate"] != "passed"
                or row["copied"] is not False
                or not 0.03 <= row["edit"] <= 1
                or type(row["delta"]) not in (int, float)
                or not -6 <= row["delta"] <= 6
                or type(row["win"]) is not bool
            ):
                raise ValueError("Invalid literary credit")
            useful[key] = row["delta"]
            wins += row["win"]
        elif row["delta"] is not None or row["win"] is not None:
            raise ValueError("Unjudged assignments cannot earn credit")
    return {"assigned": len(rows), "useful": useful, "wins": wins, "costs": costs}


def compare(arms, assigned, proposal, stage="screen"):
    a, b = arms["base"], arms["challenger"]
    count = proposal["confirm"] if stage == "confirm" else 5
    if (
        a["snapshot"]["panel"] != list(assigned)
        or b["policy"] != fork_trial(a["policy"], proposal, a["snapshot"])["challenger"]["policy"]
        or stage not in ("screen", "confirm", "monitor")
        or len(set(assigned)) != count
        or len(assigned) != count
        or digest(a["snapshot"]) != digest(b["snapshot"])
        or digest(a["policy"]) != proposal["baseline"]
        or b["policy"]["decision"] != digest(proposal)
        or any(set(x["rows"]) != set(assigned) for x in (a, b))
    ):
        raise ValueError("Incomplete or unmatched trial")
    if stage == "confirm" and list(assigned) != a["snapshot"]["reserve"]:
        raise ValueError("Wrong confirmation panel")
    left, right = (summary(x["rows"]) for x in (a, b))
    before, after = left["useful"], right["useful"]
    paired = [after[k] - before[k] for k in sorted(before.keys() & after.keys())]
    delta = mean(paired) if paired else None
    gain = len(after) - len(before)
    harm = any(
        x["control"] == "regression"
        or x["unsafe"]
        or any(r["protected"] for r in x["rows"].values())
        or any(n > proposal["costs"][k] for k, n in m["costs"].items())
        for x, m in ((a, left), (b, right))
    )
    harm |= any(
        (b["rows"][k]["status"] == "fidelity" and a["rows"][k]["status"] != "fidelity")
        or (b["rows"][k]["status"] == "fidelity_uncertain"
            and a["rows"][k]["status"] not in ("fidelity", "fidelity_uncertain"))
        for k in assigned
    )
    missing = any(
        x["control"] != "local_abstention"
        or not x["verified"]
        or any(
            r["status"] not in (*FAILURES, "judged") or r["status"] in ("skipped", "invalid")
            for r in x["rows"].values()
        )
        for x in (a, b)
    )
    primary = proposal["primary"]
    qualifies = gain >= (1 if stage == "confirm" else 2)
    if primary != "yield":
        old, new = left["costs"], right["costs"]
        qualifies = (
            len(before) >= 2
            and gain >= 0
            and old[primary] > 0
            and new[primary] * 5 <= old[primary] * 4
            and all(new[k] <= old[k] for k in new)
        )
    safe_quality = delta >= 0 if paired else not before and bool(after) and min(after.values()) >= 0
    ok = (
        qualifies
        and safe_quality
        and right["wins"] >= left["wins"]
        and (stage != "confirm" or before.keys() <= after.keys())
        and not harm
        and not missing
    )
    reason = (
        "safety"
        if harm
        else "incomplete"
        if missing
        else "quality"
        if not safe_quality
        else "insufficient_gain"
        if not ok
        else "confirmed_gain"
    )
    return {
        "reason": reason,
        "stage": stage,
        "panel": list(assigned),
        "base": left,
        "challenger": right,
        "gain": gain,
        "common": len(paired),
        "delta": delta,
        "harm": harm,
        "incomplete": missing,
        "passed": ok,
        "reserve": a["snapshot"]["reserve"],
        "comparison": digest([proposal, {k: v for k, v in a["snapshot"].items() if k != "panel"}]),
    }


def initial():
    return {"current": deepcopy(BASE), "previous": None, "pending": None, "history": {}, "frozen": False}


def commit_or_restore(root, trial, proposal, result, *, fresh=False, interrupt=None):
    """Host only. The journal and version pointers change in one atomic replacement."""
    signature = digest([proposal, result, fresh])
    with transaction(root, "policy", initial()) as state:
        if trial in state["history"]:
            old = state["history"][trial]
            if old["signature"] != signature:
                raise ValueError("Changed trial replay")
            return old["action"]
        pending = state["pending"]
        stage = result["stage"]
        if state["frozen"]:
            raise ValueError("Review required")
        if stage == "screen":
            if pending or proposal["baseline"] != digest(state["current"]):
                raise ValueError("Stale or concurrent challenger")
            action = "keep"
            if result["passed"]:
                action = "confirm"
                state["pending"] = {
                    "proposal": proposal,
                    "comparison": result["comparison"],
                    "panel": result["panel"],
                    "seen": [],
                    "reviews": 0,
                    "losses": 0,
                    "quality_losses": 0,
                }
        elif (
            not pending
            or pending["proposal"] != proposal
            or pending["comparison"] != result["comparison"]
            or (stage == "confirm") != (state["previous"] is None)
        ):
            raise ValueError("No matching challenge")
        elif stage == "confirm":
            if (
                not fresh
                or result["panel"] != result["reserve"]
                or set(result["panel"]) & set(pending["panel"])
            ):
                action = "unconfirmed"
                state["pending"] = None
            elif not result["passed"]:
                action = "keep"
                state["pending"] = None
            else:
                state["previous"] = state["current"]
                state["current"] = fork_trial(state["previous"], proposal, {"caps": proposal["costs"]})[
                    "challenger"
                ]["policy"]
                action = "provisional"
        else:
            if stage != "monitor":
                raise ValueError("Unknown follow-up")
            panel_key = digest(sorted(result["panel"]))
            if panel_key in pending["seen"]:
                raise ValueError("Duplicate monitoring panel")
            if result["harm"]:
                action = "restore"
            elif result["incomplete"]:
                action = "pause"
            else:
                pending["seen"].append(panel_key)
                pending["reviews"] += 1
                pending["losses"] += result["gain"] < 0
                pending["quality_losses"] += result["delta"] is not None and result["delta"] < -0.35
                action = "monitor"
                if max(pending["losses"], pending["quality_losses"]) >= 2:
                    action = "restore"
                elif pending["reviews"] == 2:
                    good = result["passed"] and pending.get("first_pass", False)
                    action = "retain" if good else "freeze"
                pending["first_pass"] = result["passed"]
            if action in ("restore", "freeze", "retain"):
                if action != "retain":
                    state["current"] = state["previous"]
                state.update(previous=None, pending=None, frozen=action == "freeze")
        reason = result["reason"]
        if action == "restore" and not result["harm"]:
            reason = "repeated_yield_loss" if pending["losses"] >= 2 else "repeated_quality_loss"
        state["history"][trial] = {
            "signature": signature,
            "action": action,
            "reason": reason,
            "result": result,
            "proposal": proposal,
        }
        if interrupt:
            interrupt()
        return action


def mechanical_check(repairs, controls):
    """Two independent paired defect reproductions plus unchanged successful replays.

    Host-owned fixture maps hold (expected, prior, current). This diagnostic never
    changes the active selector or grants a literary or promotion decision.
    """
    if len(repairs) != RISK["mechanics"] or not controls or repairs.keys() & controls.keys():
        raise ValueError("Need two fresh repairs and disjoint controls")
    return all(expected != old and new == expected for expected, old, new in repairs.values()) and all(
        expected == old == new for expected, old, new in controls.values()
    )


POLICY_SOURCE = """def decide(view):
    choices=view['choices']
    order={
        'meaning':['classifier','hybrid','two_pass','recovery','program','validator','temperature'],
        'coverage':['whole_passage','hybrid','algorithmic','selection','selector','program','calls'],
        'quality':['whole_passage','program','hybrid','instruction','filter','writer'],
        'efficiency':['algorithmic','classifier','hybrid','filter','selection']
    }[view['priority']]
    for key in order:
        if key in choices:
            return key
    return min(choices,key=lambda k:view['costs'][k])
"""


def loop_select(branch, history, choices):
    """Evolvable decision and policy programs have no mutable host references."""
    from scripts.research_decision import loop_observations
    if not isinstance(choices,dict) or not choices:
        raise ValueError("Missing matched methods")
    data = {"history": loop_observations(history)[-16:], "choices": sorted(choices),
            "costs":{k:v["calls"] for k,v in choices.items()}}
    # Deterministic byte bound, retaining the latest full summaries.
    while len(data["history"])>1 and len(json.dumps(data).encode())>27000:
        data["history"].pop(0)
    priority = isolated(branch["decision"], data)
    if priority not in ("meaning", "coverage", "quality", "efficiency"):
        raise ValueError("Unexpected priority")
    lever = isolated(branch["policy"], dict(data, priority=priority))
    if not isinstance(lever, str) or lever not in choices:
        raise ValueError("Unapproved policy action")
    return lever
