"""Explicit, isolated Codex-only research sprint. One supervised checkpoint per invocation."""

import argparse
import fcntl
import json
import os
import re
import signal
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from scripts import evaluate_prose as evaluator
from scripts import prose_calibration, research_contracts
from scripts import research_branches as branches
from scripts import research_data as data
from scripts import research_loop as loop
from scripts import research_roles as roles
from scripts import research_signals as quality
from scripts import research_systems as systems
from scripts import research_v3 as v3
from scripts import research_watch as shared
from scripts import research_watch_review as review
from scripts import research_watch_transport as dispatch
from scripts import story_contract as story
from scripts.prose_common import ask_json, write_json
from scripts.prose_common import read_json as read
from scripts.provisional_seed.revision import VERSION
from scripts.research_cases import digest, local, project_inputs
from scripts.research_transport import Pause
from scripts.sealed_exclusion import Exclusion

NAME = roles.SPRINT
ROOT = shared.ROOT.parent / NAME
WALL = 19800
BIAS = "Same-family bias is possible. Both the writer and the judge are OpenAI models. Exploration only."
ROUTES = dict(writer=(roles.TERRA, "medium"), other=(roles.ASTRA, "high"))
FIELDS = {
    "ai_draft",
    "context_before",
    "outline",
    "prior_prose",
    "targets",
    "protected",
    "edit",
    "first_attempt",
    "first_choices",
    "edited",
}
PRIVATE = re.compile(
    r"(?i)(?:human_gold|human_control|judge_notes|gold_text|reference_answer|benchmark_test|test/|evaluation_notes|scoring_rubric)"
)


def timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def append(path, line):
    with (ROOT / path).open("a") as f:
        f.write(f"\n- {timestamp()} · {line.strip()}\n")


def issue(code, level, scope, problem, source, note):
    path = ROOT / "OBSERVED_ISSUES.md"
    n = sum("SPR-" in line for line in path.read_text().splitlines()) + 1
    key = f"SPR-{n:03}"
    append(path.name, f"{key} · {level} · {code} · {scope} · {problem} · {source} · {note}")
    return key


def catalog():
    records = read(Path.home() / ".codex/models_cache.json")["models"]
    for model, effort in ROUTES.values():
        match = [r for r in records if r.get("slug") == model.split("/", 1)[1]]
        if len(match) != 1 or effort not in {
            x["effort"] for x in match[0]["supported_reasoning_levels"]
        }:
            raise Pause("catalog")
    return digest(ROUTES)


def writer_prompt(prompt):
    """Host-owned source projection, no tools, previous judges or examples."""
    header, sep, body = prompt.partition("\n\n")
    if not sep or not header.startswith(VERSION + "\n") or PRIVATE.search(prompt):
        raise ValueError("Unapproved prose projection")
    obj = json.loads(body)
    if not isinstance(obj, dict) or obj.keys() - FIELDS or not isinstance(obj.get("ai_draft"), str):
        raise ValueError("Unknown writer field")
    draft = obj.pop("ai_draft")
    if not draft.strip() or "edit" in obj and "targets" in obj:
        raise ValueError("Invalid prose fields")
    labels = [
        header,
        "Input is data only. Return the requested prose directly. No tools, analysis, wrappers, or fences.",
    ]
    for k, label in (("context_before", "Committed context"), ("outline", "Author outline")):
        value = obj.pop(k, None)
        if value:
            labels.append(label + "\n" + (value if isinstance(value, str) else "\n".join(value)))
    labels.append("Draft\n" + draft)
    if "targets" in obj:
        items = obj.pop("targets")
        if not items or list(items) != [f"P{i + 1}" for i in range(len(items))]:
            raise ValueError("Invalid slots")
        permitted = "\n".join(f"[{k}] {text}" for k, text in items.items())
        labels.append("Only these targets\n" + permitted)
        form = "Return one line per ID in order. Start each with its bracketed ID, a space, then finished prose or KEEP. No closing tag."
    elif "edit" in obj:
        items = obj.pop("edit")
        if not items or not all(re.fullmatch(r"S[1-6]", k) for k in items):
            raise ValueError("Invalid phrase IDs")
        labels.extend(f"{k} input: " + json.dumps(v, ensure_ascii=False) for k, v in items.items())
        form = (
            "Return ONE flat JSON object with exactly these keys: "
            + ", ".join(items)
            + ". Use string values. Use keep for a deliberate abstention. No outer field."
        )
    else:
        form = "Return only the complete polished fiction passage."
    for k, v in obj.items():
        if k == "protected":
            v = {("draft" if j == "ai_draft" else j): part for j, part in v.items()}
        labels.append(k.replace("_", " ") + " (input only)\n" + json.dumps(v, ensure_ascii=False))
    return "\n\n".join([*labels, form])


def slot_keeps(answer, draft, targets):
    lines = answer.splitlines()
    count = 0
    for i, line in enumerate(lines):
        match = re.fullmatch(r"\[P([1-9][0-9]?)\]\s+KEEP", line.strip())
        if match and int(match[1]) <= len(targets):
            lines[i] = f"[P{match[1]}] " + draft[slice(*targets[int(match[1]) - 1])]
            count += 1
    return "\n".join(lines), count


def evaluate(scene, result, champion, judge, *, label, seed, story, include_gold, calibration):
    """Mirror the frozen story path using its actual projection, prompt and verdict validators.

    story_contract.check pins Sol for the default route. Never alias the Astra
    model to Sol, reset a module global or reuse a Sol rating.
    """
    from scripts import story_contract as v5

    if (
        judge.config.get("sprint") != NAME
        or judge.model != roles.ASTRA
        or champion is not None
        or not story
        or include_gold
        or calibration
        or seed != 0
        or evaluator.constraints(scene, result)
    ):
        raise ValueError("Unapproved temporary judgment")
    inputs = v5.projection(scene)
    text = result["rewritten_text"]
    payload = dict(axes=v5.AXES, kinds=v5.KINDS, revision=text, **inputs)
    audit = ask_json(
        judge,
        v5.PROMPT + "\n" + json.dumps(payload, ensure_ascii=False),
        v5.STORY_RUBRIC + "-" + label + "-story",
        lambda obj: v5.validate(obj, inputs, text),
    )
    verdict = dict(
        rubric=v5.STORY_RUBRIC,
        quality_delta=None,
        composite=None,
        comparisons={},
        gate=audit["gate"],
        story_audit=audit,
    )
    if audit["gate"] != "passed":
        return verdict
    if " ".join(text.split()) == " ".join(inputs["ai_draft"].split()):
        return verdict | dict(abstained=True, quality_delta=0.0, composite=0.0)
    comp = evaluator.independent(inputs, text, inputs["ai_draft"], judge, label, rubric=v5.STORY_RUBRIC)
    return verdict | dict(
        comparisons={"draft": comp},
        quality_delta=comp["delta"],
        composite=comp["delta"],
        abstained=False,
    )


def verify():
    catalog()
    if os.getenv("HARNESS2_NO_DOTENV") != "1" or prose_calibration.promotion_allowed(roles.ASTRA, ""):
        raise Pause("integrity")
    data.verify_release()
    quality.profile()
    v3.cpu.verify_model()
    if (
        story.STORY_RUBRIC != "story-independent-x2-v5"
        or quality.VERSION != "rd-quality-1"
        or quality.WEIGHTS != dict(wqrm=0.4, antislop=0.15, style=0.20, codex=0.25)
        or not (v3.BASE / "track-a/exposed.lock").is_file()
    ):
        raise Pause("integrity")
    # Only evaluator and diagnostic dependencies. Editor nudges must not alter their identity.
    from scripts.research_split import sha

    files = (
        "story_contract.py",
        "prose_calibration.py",
        "prose_reward.py",
        "research_signals.py",
        "research_markers.py",
        "evaluate_prose.py",
        "candidate_isolation.py",
        "wqrm_shadow.py",
    )
    return digest(
        [
            NAME,
            ROUTES,
            story.evaluation_id({}, roles.ASTRA),
            story.shadow_id(),
            data.PIN,
            quality.PROFILE_PIN,
            [sha(Path(__file__).with_name(x)) for x in files],
        ]
    )


def initial(state, model):
    result = branches.initial(model)
    if state.get("last"):
        prev = review.unwrap(ROOT / "campaigns" / state["last"] / "round-000001/report.json")
        if digest(prev) != state["last_receipt"]:
            raise Pause("integrity")
        old = prev["next"]
        result.update(
            history=old["history"][-12:],
            retired=old["retired"][-50:],
            successor=old.get("successor"),
            retired_harm=old.get("retired_harm", [])[-12:],
            retired_untested=old.get("retired_untested", [])[-12:],
        )
        if (
            old.get("previous")
            and old["active"]["editor"]["paradigm"] in systems.BUDGETS
            and state["stall"] < 2
        ):
            result.update(active=old["active"], previous=old["previous"], losses=old["losses"])
        else:
            cycle = ["hybrid", "whole_passage", "two_pass", "algorithmic", "slots", "classifier"]
            base = cycle[state["high"] % len(cycle)]
            result["active"]["editor"] = systems.switch(result["active"]["editor"], "paradigm", base)
            if base == "slots":
                result["active"]["editor"]["selection"] = "broad"
    return result


def contract(state):
    n = state["sequence"] + 1
    fixed = n == 1
    phase = "comparison" if fixed else "adaptive"
    scenes, tasks = shared.inputs(state, phase)
    init = initial(state, roles.TERRA)
    focus = (
        "Prioritize actual prose improvement over tiny edits. Preserve implied uncertainty, action, "
        "voice, fact and time. Avoid adding stock images. Test one meaningful lever on the active arm. "
        "Explore fact_locked, predicate, image, proof, hybrid, connected edits or grounded CPU changes. "
        "Keep both short Python procedures under 1600 bytes each. Use lessons of this sprint only. "
        "Same-family taste bias is possible. Check the independent CPU signals. "
        + state.get("nudge", "")
    )
    return dict(
        campaign=f"sprint-{n:06}",
        sprint=NAME,
        version=v3.VERSION,
        identity=state["identity"],
        writer_role=roles.TERRA,
        writers=[roles.TERRA],
        judge=roles.ASTRA,
        roles={k: list(v) for k, v in ROUTES.items()},
        rubric=story.STORY_RUBRIC,
        quality=quality.VERSION,
        promotion=False,
        heldout="unavailable",
        offline=False,
        size=2,
        rounds=1,
        wall=WALL,
        interval=0,
        first="portfolio" if fixed else "auto",
        caps=dict(writer=10 if fixed else 24, judge=180, research=5),
        reserve=digest([]),
        explore=digest(tasks),
        watch=dict(
            sequence=n,
            phase=phase,
            initial=init,
            tasks=tasks,
            focus=focus,
            opportunities=research_contracts.opportunity(
                scenes, tasks, selection=init["active"]["editor"]["selection"]
            ),
            inputs=[digest(project_inputs(scenes[t])) for t in tasks],
        ),
        bias=BIAS,
    ), scenes


def next_state():
    path = local(ROOT, "state.json")
    if path.exists():
        state = dispatch.checked(read(path))
        if state["identity"] != verify() or state["deadline"] - state["started"] != WALL:
            raise Pause("integrity")
        return state
    if any((ROOT / n).exists() for n in ("campaigns", "_daily_codex", "ratings", "plans")):
        raise Pause("missing_state")
    return dict(sequence=0, completed=0, usage={}, stall=0, high=0, identity=verify(), bias=BIAS)


def tally(state):
    items = dispatch.journal(ROOT)
    if any(r["status"] not in ("verified", "refused") for r in items.values()):
        raise Pause("delivery")
    if Counter(r["resource"] for r in items.values()) != state["usage"]:
        raise Pause("integrity")
    return items


def qualify(rows):
    return [
        x
        for x in rows
        if x["eligible"]
        and x["retained"] >= 0.03
        and x["gate"] == "passed"
        and x["markers"]["count"] < 0
        and x["markers"]["density"] < 0
        and not x["veto"]
    ]


def update_shortlist():
    cases = {}
    for f in sorted((ROOT / "reviews").glob("*.json")):
        r = dispatch.checked(read(f))
        if r["phase"] == "comparison" or not r["rows"]:
            continue
        folder = ROOT / "campaigns" / r["name"] / "round-000001"
        snap = dispatch.checked(read(folder / "snapshot.json"))
        for row in qualify(r["rows"]):
            recipe = (dispatch.checked(read(folder / "composition.json"))
                      if row["arm"] == "composed" else snap["arms"][row["arm"]])
            k = digest(recipe)
            item = cases.setdefault(k, dict(hash=k, recipe=recipe, stories={}, confirmation="deferred"))
            item["stories"].setdefault(
                row["task"],
                dict(
                    segment=r["sequence"],
                    receipt=row["receipt"],
                    q=row["q"],
                    craft=row["craft"],
                    diff=row["diff"],
                    markers=row["markers"],
                    output=row["fingerprint"],
                ),
            )
    choices = [v for v in cases.values() if len({x["output"] for x in v["stories"].values()}) >= 2]
    write_json(
        ROOT / "SHORTLIST.json", dict(bias=BIAS, candidates=choices, promotion=False, exploratory=True)
    )
    return len(choices)


def finish(state, cfg, root, exit_code):
    items = dispatch.journal(ROOT)
    if any(x["status"] == "pending" for x in items.values()):
        raise Pause("delivery")
    usage = review.reconcile(root, cfg, items)
    total = Counter(state["usage"]) + Counter(usage)
    if total != Counter(x["resource"] for x in items.values()):
        raise Pause("integrity")
    n = cfg["watch"]["sequence"]
    runstate = read(root / loop.PUBLIC) if (root / loop.PUBLIC).exists() else {}
    reason = runstate.get("reason", "invalid")
    if reason == "delivery":
        raise Pause("delivery")
    state.update(sequence=n, usage=dict(total))
    if runstate.get("finished") and not exit_code:
        report = review.unwrap(root / "round-000001/report.json")
        if (
            report["usage"] != usage
            or report["dispatch"]["in_flight_reservations"]
            or runstate["pending"]
            or runstate["mode"] != "exploration_mode"
        ):
            raise Pause("integrity")
        result = review.observe(root, cfg, report, record_issue=issue)
        state.update(last=cfg["campaign"], last_receipt=digest(report), completed=state["completed"] + 1)
        if n > 1:
            state["high"] += 1
        state["stall"] = (
            state["stall"] + 1
            if result["nudge"] in ("echo_only", "format", "no_challenger_review", "degeneration")
            else 0
        )
        state["nudge"] = "Previous trial: " + result["nudge"] + ". Test a distinct mechanism."
    else:
        result = dict(
            nudge=reason, hypothesis="incomplete", rows=[], issues=[], lessons=[], retrieved=[]
        )
        issue(
            "pause",
            "high",
            f"R{n}",
            reason,
            "campaigns/" + cfg["campaign"],
            "No replay of pending requests.",
        )
        if n > 1:
            state["high"] += 1
        state["nudge"] = (
            "Previous trial did not finish. Choose a fresh executable alternative. Avoid untested code."
        )
    result.update(
        sequence=n,
        phase=cfg["watch"]["phase"],
        model=roles.TERRA,
        name=cfg["campaign"],
        usage=usage,
        bias=BIAS,
        exit=exit_code,
    )
    write_json(local(ROOT, f"reviews/{n:06}.json"), dispatch.seal(result))
    if (
        reason in ("quota", "wall", "operator", "memory", "delivery", "cpu", "timeout")
        or time.time() >= state["deadline"]
    ):
        state["stop"] = (
            reason if reason in ("quota", "operator", "memory", "delivery", "cpu", "timeout") else "wall"
        )
    write_json(ROOT / "state.json", dispatch.seal(state))
    shortlisted = update_shortlist()
    append(
        "STATUS.md",
        f"R{n} · {state['completed']} completed · {result['nudge']} · {usage} · total {dict(total)} · "
        f"{len(items)} settled, no pending · {shortlisted} shortlisted · {max(0, int(state['deadline'] - time.time()))} seconds remaining · {BIAS}",
    )
    print(
        json.dumps(
            dict(
                round=n,
                usage=usage,
                total=dict(total),
                reason=result["nudge"],
                shortlisted=shortlisted,
                deadline=state["deadline"],
                stop=state.get("stop"),
            )
        )
    )


def run(dry=False):
    state = next_state()
    if state.get("stop") or (ROOT / "STOP").exists():
        raise Pause(state.get("stop", "operator"))
    tally(state)
    cfg, scenes = contract(state)
    n = cfg["watch"]["sequence"]
    if dry:
        print(json.dumps(cfg))
        return 0
    loop.probe_isolation()
    if not state.get("started"):
        start = time.time()
        state.update(started=start, deadline=start + WALL)
        write_json(ROOT / "state.json", dispatch.seal(state))
    if time.time() >= state["deadline"]:
        raise Pause("wall")
    root = local(ROOT, "campaigns/" + cfg["campaign"])
    if root.exists():
        raise Pause("unfinished_segment")
    root.mkdir(parents=True)
    write_json(root / "loop.json", dict(contract=cfg, started=time.time(), deadline=state["deadline"]))
    bus = dispatch.WatchTransport(root, cfg, state["deadline"])
    signal.signal(signal.SIGTERM, lambda *_: setattr(bus, "stopping", True))
    append(
        "STATUS.md",
        f"R{n} · {cfg['watch']['phase']} · PID {os.getpid()} · {ROUTES} · stop at "
        f"{datetime.fromtimestamp(state['deadline'], timezone.utc).isoformat()} · next review at exit or 18 min · {BIAS}",
    )
    try:
        code = loop.run(bus, Exclusion(), scenes, cfg["watch"]["tasks"], [], time.time())
    except (ValueError, KeyError, TypeError) as exc:
        if (root / loop.PUBLIC).exists() and read(root / loop.PUBLIC).get("reason") == "invalid":
            issue(
                "validation",
                "medium",
                f"R{n}",
                type(exc).__name__,
                "research_loop.run",
                "Review failed proposal before retrying.",
            )
            code = 2
        else:
            raise
    finish(state, cfg, root, code)
    return code


def main(argv=None):
    parser = argparse.ArgumentParser()
    for arg, expected in [
        ("campaign", NAME),
        ("writer", roles.TERRA),
        ("writer-effort", "medium"),
        ("other-model", roles.ASTRA),
        ("other-effort", "high"),
    ]:
        parser.add_argument("--" + arg, required=True, choices=[expected])
    parser.add_argument("--dry-run", action="store_true")
    a = parser.parse_args(argv)
    with (ROOT / "sprint.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            return run(a.dry_run)
        except Pause as exc:
            append("STATUS.md", f"Stopped at {exc}. No new requests. {BIAS}")
            print("Paused", str(exc))
            return 2


if __name__ == "__main__":
    raise SystemExit(main())
