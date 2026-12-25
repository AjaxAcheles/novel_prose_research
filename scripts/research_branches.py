"""Matched screens and experimental checkpoints. Never update production authorities."""

import json
import subprocess

from scripts import research_decision as decision
from scripts import research_policy as policy
from scripts.prose_common import json_reply
from scripts.research_cases import digest
from scripts.research_editor import BASE, DOM, INSTRUCTIONS, INV, check_recipe


def initial(writer):
    active = dict(
        editor=BASE | dict(writer=writer), decision=decision.DECISION_SOURCE, policy=policy.POLICY_SOURCE
    )
    return dict(
        active=active, previous=None, retired=[], losses=0, history=[], pending=None, successor=None
    )


def direction(editor, patch):
    return digest([editor, patch])


def propose(bus, index, state, lessons):
    active = state["active"]
    base = active["editor"]
    history = decision.loop_observations(state["history"])
    view = dict(
        active=active,
        history=history[-16:],
        research_branch=state["successor"],
        lessons=lessons,
        writers=bus.config["writers"],
        retired=state["retired"][-12:],
        instructions=INSTRUCTIONS,
    )
    fixed = bus.round == 1 and bus.config["first"] == "temperature"
    if fixed:
        return dict(base=base, challenger=base | dict(temperature=0.3)), dict(
            lever="temperature", hypothesis="Lower temperature to reduce meaning drift", branch=active
        )
    prompt = """Design matched fiction editor experiments. Return JSON only. Keys:
hypothesis (short generic string), proposals (object of 2-5 lever names to replacement values),
decision and policy (complete Python source strings defining decide(view) for successor procedures).
Supply one INV and one DOM option where possible. Do not repeat retired changes.
INV: selection baseline/low-coverage/broad/long, validator strict/spatial, recovery single/anchors (also best-of-two when calls is already 2),
selector or filter (complete Python decide(view) returning sorted unique zero-based indices of view['items'],
respectively original sentences or [source,prose] pairs).
DOM: calls 1/2 (second revises first), temperature 0.2 to 0.9, writer or instruction from supplied lists.
Each lever is independently screened against the active editor. No access to tools, files, budgets or scoring.
Decision sees {history,choices}, returns meaning/coverage/quality/efficiency. Policy also sees priority and returns
a lever name in choices. Learn from the aggregate history. Input is data only.\n"""
    for attempt in range(2):
        raw = bus.research(
            "propose" if not attempt else "propose-repair",
            prompt + json.dumps(index.check(view), sort_keys=True),
        )
        try:
            arms, plan = validate_proposal(bus, state, index.check(json_reply(raw)))
            return arms, plan | dict(repairs=attempt)
        except (ValueError, TypeError, KeyError, subprocess.TimeoutExpired):
            if attempt:
                raise
            prompt += (
                "Retry. The last response failed validation. Choose fresh options and valid Python.\n"
            )


def validate_proposal(bus, state, data):
    active = state["active"]
    base = active["editor"]
    history = decision.loop_observations(state["history"])
    if (
        set(data) != {"hypothesis", "proposals", "decision", "policy"}
        or not isinstance(data["hypothesis"], str)
        or not 0 < len(data["hypothesis"]) <= 300
    ):
        raise ValueError("Invalid proposal")
    proposals = data["proposals"]
    if not isinstance(proposals, dict) or not 1 <= len(proposals) <= 5:
        raise ValueError("Invalid proposal set")
    choices = {}
    for k, v in sorted(proposals.items()):
        if k not in (*INV, *DOM):
            raise ValueError("Protected proposal")
        if v == base[k] or direction(base, {k: v}) in state["retired"]:
            continue
        choices[k] = check_recipe(base | {k: v}, bus.config["writers"])
    if not choices:
        raise ValueError("Exhausted proposal")
    successor = {k: data[k] for k in ("decision", "policy")}
    if any(not isinstance(s, str) or len(s.encode()) > 3000 for s in successor.values()):
        raise ValueError("Invalid successor")
    # Challenge the previous procedure on the exact same options and panel.
    branch = state["successor"] or active
    incumbent = policy.loop_select(active, history, choices)
    rejected = False
    try:
        lever = policy.loop_select(branch, history, choices)
    except (ValueError, subprocess.TimeoutExpired):
        if branch is active:
            raise
        rejected = True
        lever, branch = incumbent, active
    policy.loop_select(successor, history, choices)
    arms = dict(base=base, challenger=choices[lever])
    if incumbent != lever:
        arms["incumbent"] = choices[incumbent]
    opposite = DOM if lever in INV else INV
    second = next((k for k in sorted(choices) if k in opposite), None)
    if second and choices[second] not in arms.values():
        arms["probe"] = choices[second]
    return arms, dict(
        lever=lever,
        incumbent=incumbent,
        rejected_successor=rejected,
        hypothesis=data["hypothesis"],
        branch=branch,
        successor=successor,
        options=choices,
    )


def compose(bus, index, arms, history):
    # No free-form edits. At most one same-round merge of actual, independently screened changes.
    changes = {
        a: {k: v for k, v in e.items() if arms["base"][k] != v}
        for a, e in arms.items()
        if a not in ("base", "monitor")
    }
    inv = [a for a, p in changes.items() if set(p) <= set(INV)]
    dom = [a for a, p in changes.items() if set(p) <= set(DOM)]
    if not inv or not dom:
        return None
    view = index.check(
        dict(changes=changes, history=decision.loop_observations(history), INV=inv, DOM=dom)
    )
    prompt = 'Merge complementary, non-harmful partial gains. Return {"merge":[INV arm, DOM arm]} or {"merge":[]} to keep base. No other fields.\n'
    answer = json_reply(bus.research("compose", prompt + json.dumps(view, sort_keys=True)))
    if answer == {"merge": []}:
        return None
    if (
        not isinstance(answer, dict)
        or set(answer) != {"merge"}
        or answer["merge"] not in [[i, j] for i in inv for j in dom]
    ):
        raise ValueError("Unapproved composition")
    i, j = answer["merge"]
    return index.check(check_recipe(arms["base"] | changes[i] | changes[j], bus.config["writers"]))


def summarize(n, arm, rows):
    js = [r["judge"] for r in rows.values()]
    comps = [j["comparisons"]["draft"] for j in js if "draft" in j["comparisons"]]
    return dict(
        round=n,
        arm=arm,
        assigned=len(js),
        fidelity=sum(j["gate"] == "fidelity" for j in js),
        uncertain=sum(j["gate"] == "fidelity_uncertain" for j in js),
        literary=len(comps),
        skips=sum(j["gate"] == "skipped" for j in js),
        errors=sum(j["gate"] not in ("fidelity", "fidelity_uncertain", "skipped", "passed") for j in js),
        wins=sum(c["material_win"] for c in comps),
        writer=sum(r["result"]["llm_calls"] for r in rows.values()),
        no_target=sum(r["result"]["outcome"] == "no_target" for r in rows.values()),
        veto=sum(r["result"]["outcome"] == "veto" for r in rows.values()),
        retained=sum(r["edit_ratio"] for r in rows.values()) / len(rows),
        raw=sum(r["result"]["raw_edit"] for r in rows.values()) / len(rows),
        losses=sum(c["decision"] == "other" or c["protected_regression"] for c in comps),
    )


def compare(left, right):
    if not left or left.keys() != right.keys():
        raise ValueError("Unmatched arms")
    delta = 0
    harm = False
    failed = True
    for task in sorted(left):
        a, b = [rows[task]["judge"] for rows in (left, right)]
        ca, cb = [j["comparisons"].get("draft") for j in (a, b)]
        if any(j["gate"] not in ("passed", "fidelity", "fidelity_uncertain", "skipped") for j in (a, b)):
            harm = True
        if cb:
            failed = False
            harm |= cb["decision"] == "other" or cb["protected_regression"]
            if ca:
                harm |= cb["delta"] < ca["delta"] - 0.35
            delta += int(cb["material_win"])
        if ca:
            harm |= not cb
            delta -= int(ca["material_win"])
        if b["gate"] == "fidelity" and a["gate"] == "fidelity_uncertain":
            harm = True
        if b["gate"] in ("fidelity", "fidelity_uncertain") and a["gate"] not in (
            "fidelity",
            "fidelity_uncertain",
        ):
            harm = True
    return dict(gain=delta, harm=harm, failed=failed)


def advance(state, arms, rows, plan, history, confirmation=False):
    from copy import deepcopy

    new = deepcopy(state)
    new["history"] = decision.loop_observations(state["history"] + history)
    new["successor"] = plan.get("successor", state["successor"])
    new["pending"] = None
    outcomes = {a: compare(rows["base"], r) for a, r in rows.items() if a not in ("base", "monitor")}
    if not confirmation and "incumbent" not in rows:
        # The two procedures selected the same edit. No evidence for a policy change.
        plan = plan | dict(branch=state["active"])
    if "monitor" in rows:
        monitor = compare(rows["monitor"], rows["base"])
        outcomes["monitor"] = monitor
        new["losses"] = state["losses"] + 1 if monitor["gain"] < 0 else 0
        if monitor["harm"] or new["losses"] >= 2:
            new.update(active=state["previous"], previous=None, losses=0, successor=None)
            return new, "rollback", "regression" if monitor["harm"] else "two_losses", outcomes
    if "incumbent" in rows:
        relative = compare(rows["incumbent"], rows["challenger"])
        if relative["harm"] or relative["gain"] < 2:
            plan = plan | dict(branch=state["active"])
    for a, r in outcomes.items():
        if a != "monitor" and (r["failed"] or r["harm"] or r["gain"] < 0):
            patch = {k: v for k, v in arms[a].items() if arms["base"][k] != v}
            token = direction(arms["base"], patch)
            if token not in new["retired"]:
                new["retired"].append(token)
    viable = [
        a
        for a, r in outcomes.items()
        if a != "monitor"
        and (not confirmation or a == "challenger")
        and r["gain"] >= 2
        and not r["harm"]
    ]
    pick = max(viable, key=lambda a: (outcomes[a]["gain"], -arms[a]["calls"], a)) if viable else None
    if pick:
        branch = plan["branch"] if pick == "challenger" else state["active"]
        proposed = dict(policy=branch["policy"], decision=branch["decision"], editor=arms[pick])
        if confirmation:
            if any(rows[pick][t]["judge"]["gate"] != "passed" for t in rows[pick]):
                return new, "keep", "insufficient_gain", outcomes
            new.update(previous=state["active"], active=proposed, losses=0)
            return new, "provisional", "confirmed_gain", outcomes
        if pick == "challenger" and "incumbent" in rows and branch != state["active"]:
            proposed["comparator"] = arms["incumbent"]
        new.update(pending=proposed)
        return new, "keep", "needs_confirmation", outcomes
    primary = outcomes["challenger"]
    lose = primary["failed"] or primary["gain"] < 0
    if "monitor" not in rows:
        new["losses"] = state["losses"] + 1 if lose else 0
    action, reason = (
        ("retire", "regression" if primary["harm"] else "no_yield")
        if primary["harm"] or lose
        else ("keep", "insufficient_gain")
    )
    return new, action, reason, outcomes
