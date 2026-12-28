"""Matched screens and experimental checkpoints. Never update production authorities."""

import json
import subprocess

from scripts import research_decision as decision
from scripts.research_evidence import diagnostics
from scripts import research_policy as policy
from scripts import research_systems as systems
from scripts.research_contracts import check_program
from scripts.prose_common import json_reply
from scripts.research_cases import digest
from scripts.research_editor import BASE, DOM, INSTRUCTIONS, INV, check_recipe


def initial(writer):
    active = dict(
        editor=BASE | systems.SUPPLEMENT | dict(writer=writer),
        decision=decision.DECISION_SOURCE,
        policy=policy.POLICY_SOURCE,
    )
    return dict(active=active, previous=None, retired=[], losses=0, history=[], pending=None, successor=None)


def direction(editor, patch):
    return digest([editor, patch])


def propose(bus, index, state, lessons, *, opportunity=None):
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
        retired_harm=state.get("retired_harm", [])[-12:],
        retired_untested=state.get("retired_untested", [])[-12:],
        instructions=INSTRUCTIONS,
    )
    if state.get("paused"):
        view["paused"] = state["paused"][-12:]
    if bus.config.get("pilot"):
        from scripts.research_pilot_local import propose as local_propose
        return local_propose(bus,index,state,lessons,opportunity=opportunity)
    if bus.config.get("study")=="rd-v3":
        from scripts import research_rd3, research_fact
        return research_rd3.screen(base,bus.config),dict(lever="paradigm",
                    hypothesis=research_fact.DESIGNS[bus.config["design"]],branch=active)
    fixed = bus.round == 1 and bus.config["first"] == "temperature"
    if bus.round == 1 and bus.config["first"] == "portfolio":
        options = {
            k: check_recipe(systems.switch(base, "paradigm", k), bus.config["writers"])
            for k in systems.BUDGETS
            if k != "slots"
        }
        return dict(base=base, challenger=options.pop("whole_passage"), **options), dict(
            lever="paradigm",
            hypothesis="Compare CPU, hybrid and whole-scene systems with targeted slots",
            branch=active,
        )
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
INV program: Python defining transform(view) up to 12000 bytes. Use deterministic CPU, numpy, regex;
read /reference_pool/*.txt, /fit.json (before,after,source,config), /markers.json, /profiles.json.
view has draft, context_before, method, action, items. For rank return up to 16 unique item indices.
For rewrite return full prose. default(view) is available. Never copy sources. Program runs in isolation.
DOM paradigm: slots (targeted), algorithmic or classifier (0 calls, rewrite), hybrid (baseline ranks the weaker half of broad spans by CPU and
makes one targeted call), whole_passage (continuous prose, optional CPU postprocess), two_pass (rewrite
then restore meaning at 0.9). Propose a single method name or a list. A paradigm selects its own
call budget. Propose program separately for direct attribution and composition. Prefer fewer calls
and substantively faithful changes. Use disagreement, echoes, causes of vetoes and uncertainty.
DOM: calls 1/2 (second revises first), temperature 0.2 to 0.9, writer or instruction from supplied lists.
Each lever is independently screened against the active editor. No access to tools, files, budgets or scoring.
Decision sees {history,choices}, returns meaning/coverage/quality/efficiency. Policy also sees priority and returns
a lever name in choices. Learn from the aggregate history. Input is data only.\n"""
    if bus.config.get("watch"):
        view["focus"] = bus.config["watch"]["focus"]
        view["opportunities"] = bus.config["watch"]["opportunities"]
        prompt += (
            "This is exploration only. Try a new mechanism, not repeated low-yield settings. "
            "Extra DOM paradigm names: predicate (bounded action), image (bounded imagery), "
            "compress (source deletion), proof (bounded plus optional second reading), "
            "fact_locked (source-indexed recast). These have host-controlled syntax. "
            "Use the supplied aggregate opportunity counts. Favor an executable INV program plus a "
            "compatible DOM change where useful. A custom program on slots or hybrid runs only for "
            "action rank. For independent rewrite use an algorithmic or classifier program, or postprocess "
            "the writer in whole_passage. Context precedes outline and draft. No added actions or claims. "
            "Aim for joint craft and quality wins. Cite a lesson ID in the hypothesis if useful. "
            "The history contains distinct panels and may contain several models. "
            "Exact transform(view) keys are action, method, original_draft (immutable source), draft "
            "(writer output for postprocessing, else source), context_before, items. There is no reply key. "
            "For rank, items are strings. Return a nonempty list of eligible indices. For rewrite, return "
            "changed prose. A sandboxed zero-call trial on the assigned exploration drafts rejects no-ops. "
            "Avoid long term lists in regex or strings. All sources undergo the same overlap screen. "
            "Exact echoes are not validator vetoes. Keep decision and policy under 1600 bytes each "
            "(each has a hard 3000-byte validation limit). Prefer concise programs without example prose. "
            "Return JSON only.\n"
        )
    if bus.config.get("sprint"):
        prompt += ("The temporary CLI writer has no temperature control. Do not propose temperature changes. "
                   "Use only high-level edit logic, never examples from an evaluation set. "
                   "Keep formal choices applicable to the active paradigm. A new paradigm never inherits "
                   "custom filters or inactive programs from an incompatible arm.\n")
    for attempt in range(2):
        raw = bus.research(
            "propose" if not attempt else "propose-repair",
            prompt + json.dumps(index.check(view), sort_keys=True),
        )
        try:
            arms, plan = validate_proposal(bus, state, index.check(json_reply(raw)))
            return arms, plan | dict(repairs=attempt)
        except (ValueError, TypeError, KeyError, subprocess.TimeoutExpired) as error:
            if getattr(bus,"previews",None):
                prompt += "CPU probe rejected non-applicable or invalid programs. Select an applicable independent alternative.\n"
            if str(error)=="Source overlap":
                prompt += "Exclusion match. Use different concise logic, without data strings or lists.\n"
            if attempt:
                raise
            prompt += "Retry. The last response failed validation. Choose fresh options and valid Python.\n"


def validate_proposal(bus, state, data):
    active = state["active"]
    base = active["editor"]
    history = decision.loop_observations(state["history"])
    if getattr(bus, "attributed", False) is True:
        if set(data) != {"hypothesis", "proposals"} or len(data["proposals"]) != 1:
            raise ValueError("Expected a single A1 intervention")
        data = data | {k: active[k] for k in ("decision", "policy")}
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
        if bus.config.get("sprint") and k=="temperature":
            continue
        if not systems.applicable(base["paradigm"], k):
            continue
        variants = v if k == "paradigm" and isinstance(v, list) else [v]
        for value in variants:
            if value == base[k] or (
                base["paradigm"] == "hybrid"
                and k == "selection"
                and {base[k], value} == {"baseline", "broad"}
            ):
                continue
            if (bus.config.get("watch") and k == "paradigm" and isinstance(value,str)
                    and value in ("predicate", "image", "compress", "proof", "fact_locked")):
                if not bus.config["watch"]["opportunities"].get(value):
                    continue
                choice = check_recipe(base | dict(paradigm=value, calls=2 if value=="proof" else 1),
                                      bus.config["writers"], watch=True)
            else:
                choice = check_recipe(systems.switch(base, k, value), bus.config["writers"])
            if bus.config.get("watch") and not check_program(bus,choice):
                continue
            changes = {key: num for key, num in choice.items() if base[key] != num}
            if direction(base, changes) not in state["retired"] + state.get("paused", []):
                choices[value if k == "paradigm" else k] = choice
    if len(choices) > 8:
        raise ValueError("Too many choices")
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
    opposite = (*DOM, *systems.BUDGETS) if lever in INV else INV
    if bus.config.get("watch") and lever in INV:
        opposite += ("predicate", "image", "compress", "proof", "fact_locked")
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
    view = index.check(dict(changes=changes, history=decision.loop_observations(history), INV=inv, DOM=dom))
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
    merged = arms["base"] | changes[i] | changes[j]
    if bus.config.get("watch") and merged["paradigm"] not in systems.BUDGETS:
        return None
    if not all(systems.applicable(merged["paradigm"], k) for k in changes[i]):
        return None
    try:
        check_recipe(merged, bus.config["writers"])
    except ValueError:
        return None  # Individually valid settings can be mutually incompatible.
    if bus.config.get("watch") and not check_program(bus,merged):
        return None
    return index.check(merged)


def summarize(n, arm, rows):
    js = [r["judge"] for r in rows.values()]
    comps = [j["comparisons"]["draft"] for j in js if "draft" in j["comparisons"]]
    summary = dict(
        round=n,
        arm=arm,
        assigned=len(js),
        fidelity=sum(j["gate"] == "fidelity" for j in js),
        uncertain=sum(j["gate"] == "fidelity_uncertain" for j in js),
        literary=len(comps),
        skips=sum(j["gate"] == "skipped" for j in js),
        constraints=sum(j["gate"] == "constraints" for j in js),
        errors=sum(j["gate"] not in ("fidelity", "fidelity_uncertain", "skipped", "passed", "constraints") for j in js),
        wins=sum(c["material_win"] for c in comps),
        writer=sum(r["result"]["llm_calls"] for r in rows.values()),
        no_target=sum(r["result"]["outcome"] == "no_target" for r in rows.values()),
        veto=sum(r["result"]["outcome"] == "veto" for r in rows.values()),
        retained=sum(r["edit_ratio"] for r in rows.values()) / len(rows),
        raw=sum(r["result"]["raw_edit"] for r in rows.values()) / len(rows),
        losses=sum(c["decision"] == "other" or c["protected_regression"] for c in comps),
    )

    summary.update(diagnostics(rows))
    summary.update(
        raw_edit_ratio=summary["raw"],
        retained_edit_ratio=summary["retained"],
        fidelity_uncertain=summary["uncertain"],
        literary_comparisons=summary["literary"],
        material_wins=summary["wins"],
    )
    summary["quality_wins"] = sum(r.get("quality", {}).get("win", False) for r in rows.values())
    summary["signal_disagreements"] = sum(
        r.get("quality", {}).get("disagreement", False) for r in rows.values()
    )
    return summary


def yield_vector(row):
    result = row.get("result", {})
    stats = result.get("diagnostics", {})
    quality = row.get("quality", {})
    passed = row["judge"]["gate"] == "passed"
    selected = stats.get("complete_replies", 0) and result.get("selected", 0)
    return dict(
        complete=int(bool(stats.get("complete_replies")) and not stats.get("malformed_or_truncated_replies")),
        diverse=(
            1 - (stats.get("echo_targets", 0) + stats.get("cross_span_copy", 0)) / selected
            if selected and result.get("accepted", 0)
            else 0
        ),
        faithful=row.get("edit_ratio", 0) if passed else 0,
        clean=(quality.get("antislop_delta") or 0) if passed and quality.get("eligible") else 0,
        quality=(quality.get("quality_gain") or 0) if passed and quality.get("eligible") else 0,
    )


def compare(left, right):
    if not left or left.keys() != right.keys():
        raise ValueError("Unmatched arms")
    gain = new_failure = matched_regression = unpaired_skip = 0
    harm = False
    failed = True
    thresholds = dict(complete=1, diverse=0.20, faithful=0.03, clean=0.1, quality=0.1)
    # CPU-only arms have no writer transport to compare. Missing attempts
    # on either side can never become evidence of better reply completeness.
    yield_net = dict.fromkeys(thresholds, 0)
    quality_net = 0
    for task in sorted(left):
        x, y = left[task], right[task]
        a, b = x["judge"], y["judge"]
        ca, cb = [j["comparisons"].get("draft") for j in (a, b)]
        unpaired_skip += int((a["gate"] == "skipped") != (b["gate"] == "skipped"))
        bad = b["gate"] in ("fidelity", "fidelity_uncertain")
        regression = bad and (
            a["gate"] == "passed" or (a["gate"] == "fidelity_uncertain" and b["gate"] == "fidelity")
        )
        fresh = bad and a["gate"] == "skipped"
        new_failure += int(fresh)
        unknown = any(
            j["gate"] not in ("passed", "fidelity", "fidelity_uncertain", "skipped")
            or bool(j["comparisons"].get("draft")) != (j["gate"] == "passed")
            for j in (a, b)
        )
        harm |= unknown or fresh or bool(ca and not cb) or bool(y.get("control_regression"))
        if cb:
            failed = False
            adverse = cb["decision"] == "other" or cb["protected_regression"]
            harm |= adverse
            if ca:
                regression |= cb["delta"] < ca["delta"] - 0.35 or (adverse and ca["decision"] != "other")
            quality = y.get("quality")
            if quality is not None:
                harm |= not quality["eligible"]
            gain += int(cb["material_win"] and (quality is None or quality["win"]))
        if ca:
            gain -= int(ca["material_win"] and x.get("quality", {}).get("win", True))
        harm |= regression
        matched_regression += int(regression)
        u, v = yield_vector(x), yield_vector(y)
        quality_net += v["quality"] - u["quality"]
        for key, cutoff in thresholds.items():
            if key in ("complete", "diverse") and not all(
                z.get("result", {}).get("llm_calls") for z in (x, y)
            ):
                continue
            diff = v[key] - u[key]
            yield_net[key] += int(diff >= cutoff) - int(diff <= -cutoff)
    yield_gain = max(yield_net.values())
    research = (
        not harm
        and yield_gain >= 2
        and gain >= 0
        and min(yield_net.values()) >= 0
        and all(r["judge"]["gate"] in ("skipped", "passed") for r in right.values())
    )
    return dict(
        gain=gain,
        harm=harm,
        failed=failed,
        new_failure=new_failure,
        matched_regression=matched_regression,
        unpaired_skip=unpaired_skip,
        research=research,
        yield_net=yield_net,
        quality_net=quality_net,
    )


def _track(new, token, name, arms, rows, result, history, sources):
    """One implementation relative to one actual comparator. No text enters the record."""
    from scripts.research_stops import observation, assess_implementation

    prior = new.setdefault("implementation_evidence", {}).setdefault(token, {})
    base = rows["base"]
    for task, row in rows[name].items():
        work, scene = sources.get(task, ("unknown", task))
        outcome = result.get("outcomes", {}).get(task)
        if outcome is None:
            # Legacy guarded scores have no direct matched reading. Never use
            # absent pairwise evidence to conclude literary futility.
            outcome = "unsafe" if row["judge"]["gate"] == "fidelity" else "unmeasured"
        item = observation(work, scene, base[task], row, outcome)
        if item["opportunity"]:
            prior.setdefault(item["scene"], item)
    assessment = assess_implementation(prior.values(), multi_work=len({w for w,_ in sources.values()}) > 1)
    assessment["lever"] = sorted(k for k,v in arms[name].items() if v != arms["base"].get(k))
    assessment["operation"] = [arms[name].get("paradigm", "slots"), arms[name]["instruction"]]
    result["implementation"] = assessment
    for h in history:
        if h["arm"] == name:
            h["implementation"] = assessment
    return assessment["technique_action"]


def advance(state, arms, rows, plan, history, confirmation=False, *, attributed=False, provenance=None):
    from copy import deepcopy

    new = deepcopy(state)
    new["successor"] = plan.get("successor", state["successor"])
    new["pending"] = None
    if attributed:
        from scripts import research_a1_review as review
        if confirmation or set(rows) != {"base", "challenger"}:
            raise ValueError("Direct review requires one exploratory challenger")
        outcomes = {"challenger": review.matched(rows, history)}
    else:
        outcomes = {a: compare(rows["base"], r) for a, r in rows.items() if a not in ("base", "monitor")}
    # A missing comparison is not a literary loss. Keep only demonstrated
    # harm on the hard exclusion list. Still report abstention to the policy.
    for name, result in outcomes.items():
        if name == "monitor":
            continue
        patch = {k:v for k,v in arms[name].items() if arms["base"][k]!=v}
        token = direction(arms["base"],patch)
        if not confirmation and (attributed or provenance is not None):
            technique = _track(new, token, name, arms, rows, result, history, provenance or {})
            if technique not in ("retire_implementation", "pause_implementation"):
                continue
            result.update(blocked=True, research=False)
            category = "retired" if technique == "retire_implementation" else "paused"
            if token not in new.setdefault(category, []):
                new[category].append(token)
            for h in history:
                if h["arm"] == name:
                    h["retirement" if category == "retired" else "pause"] = result["implementation"]["reason"]
            continue
        if result["research"]:
            continue
        # Preserve the pre-registered legacy and confirmation rules for their original studies.
        proven = any(r.get("control_regression") or r["judge"]["gate"] == "fidelity"
                     for r in rows[name].values())
        if proven or not result["failed"] and (result["harm"] or result["gain"]<0):
            category = "retired_harm"
            if token not in new["retired"]:
                new["retired"].append(token)
        elif result["failed"]:
            category = "retired_untested"
        else:
            continue
        if token not in new.setdefault(category, []):
            new[category].append(token)
        for observation in history:
            if observation["arm"]==name:
                observation["retirement"]=category
    new["history"] = decision.loop_observations(state["history"] + history)
    if not confirmation and "incumbent" not in rows:
        # The two procedures selected the same edit. No evidence for a policy change.
        plan = plan | dict(branch=state["active"])
    if "monitor" in rows:
        monitor = compare(rows["monitor"], rows["base"])
        outcomes["monitor"] = monitor
        new["losses"] = state["losses"] + 1 if monitor["gain"] < 0 else 0
        if monitor["harm"] or new["losses"] >= 2:
            new.update(active=state["previous"], previous=None, losses=0, successor=None)
            return (
                new,
                "rollback",
                (
                    "new_failure"
                    if monitor["new_failure"]
                    else "matched_regression"
                    if monitor["matched_regression"]
                    else "regression"
                    if monitor["harm"]
                    else "two_losses"
                ),
                outcomes,
            )
    if "incumbent" in rows:
        relative = compare(rows["incumbent"], rows["challenger"])
        if relative["harm"] or (relative["gain"] < 2 and (confirmation or not relative["research"])):
            plan = plan | dict(branch=state["active"])
    viable = [
        a
        for a, r in outcomes.items()
        if a != "monitor"
        and not r.get("blocked")
        and (not confirmation or a == "challenger")
        and r["gain"] >= 2
        and not r["harm"]
        and all(row["judge"]["gate"] in ("passed", "skipped") for row in rows[a].values())
    ]
    pick = (
        max(
            viable,
            key=lambda a: (
                outcomes[a]["gain"],
                outcomes[a]["quality_net"] - 0.05 * arms[a]["calls"],
                -arms[a]["calls"],
                a,
            ),
        )
        if viable
        else None
    )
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
    if not confirmation and not state["previous"]:
        research = [a for a, r in outcomes.items() if r["research"] and a != "monitor"]
        if research:
            pick = max(
                research,
                key=lambda a: (
                    outcomes[a]["quality_net"] - 0.05 * arms[a]["calls"],
                    sum(outcomes[a]["yield_net"].values()),
                    a,
                ),
            )
            branch = plan["branch"] if pick == "challenger" else state["active"]
            new.update(
                previous=state["active"],
                active=dict(policy=branch["policy"], decision=branch["decision"], editor=arms[pick]),
                losses=0,
            )
            return new, "explore", "research_gain", outcomes
    primary = outcomes["challenger"]
    if "implementation" in primary:
        assessment = primary["implementation"]
        action = {"pause_implementation": "pause_arm", "retire_implementation": "retire",
                  "defer": "defer"}.get(assessment["technique_action"], "keep")
        reason = assessment["reason"] if action != "keep" else (
            "revision_rejected" if primary["harm"] else
            "withheld" if primary["failed"] or primary.get("blocked") else "insufficient_gain")
        return new, action, reason, outcomes
    lose = primary["failed"] or primary["gain"] < 0
    if "monitor" not in rows:
        new["losses"] = state["losses"] + 1 if lose else 0
    action, reason = (
        (
            "retire",
            "matched_regression"
            if primary["matched_regression"]
            else "new_failure"
            if primary["new_failure"]
            else "safety_stop"
            if primary["harm"]
            else "no_yield",
        )
        if primary["harm"] or lose
        else ("keep", "insufficient_gain")
    )
    return new, action, reason, outcomes
