"""Local observation and reconciliation only. No inference or candidate execution."""

import difflib
import time
from collections import Counter
from datetime import datetime, timezone

from scripts import prose_experience as memory
from scripts import research_markers as markers
from scripts import research_roles as roles
from scripts import research_watch as work
from scripts import research_watch_transport as transport
from scripts.prose_common import read_json as read
from scripts.prose_common import write_json
from scripts.research_cases import digest, local
from scripts.research_transport import Pause

ROOT = work.ROOT


def stamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def append(name, line):
    with (ROOT / name).open("a", encoding="utf-8") as log:
        log.write("\n" + line.strip() + "\n")


def issue(code, severity, context, symptom, source, note, status=None):
    log = ROOT / "OBSERVED_ISSUES.md"
    text = log.read_text()
    rows = [r for r in text.splitlines() if r.startswith("- ISS-")]
    prior = [r for r in rows if f" · {code} · " in r]
    tag = f"ISS-{len(rows) + 1:03}"
    if not status:
        status = "repeated" if prior else "first-seen"
        if prior and context.split(" / ")[0] not in prior[-1]:
            status = "systemic-cross-model"
    append(
        log,
        f"- {tag} · {stamp()} · {severity} · {code} · {context} · {status} · {symptom} · {source} · {note}",
    )
    return tag


def reconcile(root, cfg, items):
    subset = {k: v for k, v in items.items() if v["campaign"] == cfg["campaign"]}
    if not subset and not (root / "attempts/reservations.json").exists():
        return {}
    ledger = read(local(root, "attempts/reservations.json"))
    if ledger["config"]["campaign"] != digest(cfg) or set(ledger["attempts"]) != set(subset):
        raise Pause("integrity")
    counts = Counter()
    for slot, r in subset.items():
        entry = ledger["attempts"][slot]
        if r["status"] == "pending" or entry["status"] in ("pending", "preflight"):
            raise Pause("delivery")
        if r["status"] != entry["status"] or r["resource"] != entry["resource"]:
            raise Pause("integrity")
        proof = read(local(root, "audit/" + slot + ".json"))
        if digest(proof) != r["proof"]:
            raise Pause("integrity")
        model, stage, resource = r["model"], r["role"], r["resource"]
        counts[resource] += 1
        task = digest([1, r["arm"], stage])
        a = "base" if r["arm"] == "base" else "challenger"
        if (
            digest(
                [[digest(cfg), task, stage, model, r["settings"], r["prompt"], r["index"], resource], a]
            )
            != slot
        ):
            raise Pause("integrity")
        if ledger["slots"][digest([a, task, stage, r["index"], resource])]["key"] != slot:
            raise Pause("integrity")
        sprint = cfg.get("sprint")
        if resource != "writer" or sprint:
            route, effort = roles.spec(resource, stage, sprint=sprint)
            if (
                model != route
                or proof.get("channel") + "/" + proof.get("model") != route
                or proof["reasoning_effort"] != effort
                or r["settings"]["reasoning_effort"] != effort
                or proof["role"] != stage
                or proof["prompt_digest"] != r["prompt"]
                or (sprint and proof.get("campaign") != sprint)
            ):
                raise Pause("integrity")
            argv = (
                roles.options(stage, resource=resource, sprint=sprint)
                if resource == "research" or sprint
                else roles.iso._codex_options(model.split("/", 1)[1], edit=False)
            )
            if proof["argv_digest"] != roles.validate_args(resource, stage, argv, sprint=sprint):
                raise Pause("integrity")
        if r["status"] == "refused":
            continue
        if r["status"] != "verified":
            raise Pause("delivery")
        ans = read(local(root, "attempts/" + slot + ".json"))
        if (
            digest(ans) != entry["audit"]
            or ans["key"] != slot
            or ans["checksum"] != digest(ans["response"])
        ):
            raise Pause("integrity")
        if resource == "writer" and not sprint:
            if (
                model != cfg["writers"][0]
                or proof.get("model") != model.split("/", 1)[1]
                or proof["temperature" if model in transport.EXTERNAL else "generation_options"] is None
                or proof["payload"] != r["prompt"]
                or proof["checksum"] != ans["checksum"]
            ):
                raise Pause("integrity")
            if model in transport.LOCAL:
                if (
                    proof["model_digest"] != cfg["ollama"]["digest"]
                    or proof["done_reason"] != "stop"
                    or proof["generation_options"]["temperature"] != r["settings"]["temperature"]
                ):
                    raise Pause("integrity")
            elif proof["cost_status"] != "reported_zero":
                raise Pause("charge")
            else:
                offer = read(local(root, "audit/" + slot + ".offer.json"))
                price = read(local(root, "audit/" + slot + ".pricing.json"))
                if (
                    price["zero_cost"] is not True
                    or offer["offer_digest"] != price["offer_digest"]
                    or price["model_id"] != proof["model"]
                    or proof["temperature"] != r["settings"]["temperature"]
                    or proof["purpose"] != "research-prose"
                ):
                    raise Pause("integrity")
        elif proof["returncode"] or proof["answer"] != ans["response"]:
            raise Pause("integrity")
    return dict(counts)


def unwrap(path):
    r = read(path)
    if r.pop("receipt") != digest(r):
        raise Pause("integrity")
    return r


def changed(a, b):
    left, right = a.split(), b.split()
    return [
        [" ".join(left[i:j]), " ".join(right[p:q])]
        for op, i, j, p, q in difflib.SequenceMatcher(None, left, right, autojunk=False).get_opcodes()
        if op != "equal"
    ]


def observe(root, cfg, report, *, record_issue=issue):
    """Keep the full audit locally and a concise readable queue for the supervisor."""
    rd = root / "round-000001"
    snap = transport.checked(read(rd / "snapshot.json"))
    plan = snap["plan"]
    arms = snap["arms"]
    content = transport.checked(read(rd / "panel.json"))
    tasks = cfg["watch"]["tasks"]
    if (
        content != {"tasks": tasks, "confirmation": False}
        or report["confirmation"]
        or snap["panel"] != digest(content)
        or snap["parent"] != digest(cfg["watch"]["initial"])
        or report["parent"] != snap["parent"]
    ):
        raise Pause("integrity")
    (rec,) = memory._read_records(root / "memory")
    if digest(rec) != report["memory"] or rec["status"] != "complete":
        raise Pause("integrity")
    if (rd / "composition.json").exists():
        merge = transport.checked(read(rd / "composition.json"))
        if merge and "composed" in report["recipe_digests"]:
            arms["composed"] = merge
    if report["recipe_digests"] != {k: digest(v) for k, v in arms.items()}:
        raise Pause("integrity")
    scenes = work.data.panel("lamp", explore_only=True)[0]
    rows = []
    model = cfg["writers"][0]
    sequence = cfg["watch"]["sequence"]
    context = f"{model} / R{sequence}"
    notes = []

    def add(code, level, evidence, source, remedy, scope=""):
        notes.append(record_issue(code, level, context + scope, evidence, source, remedy))

    for arm, recipe in arms.items():
        for task in tasks:
            rel = f"{arm}/evaluations/{task}.json"
            path = rd / rel
            row = unwrap(path)
            rollout = unwrap(rd / arm / "rollouts" / (task + ".json"))
            data = work.cases.project_inputs(scenes[task])
            binding = digest([cfg["identity"], task, data, recipe, arm, 1])
            r = row["result"]
            draft = data["ai_draft"]
            revised = r["rewritten_text"]
            j = row["judge"]
            qa = row["quality"]
            ma = row["markers"]
            if (
                row["binding"] != binding
                or rollout != dict(binding=binding, result=r)
                or row["recipe"] != digest(recipe)
                or row["task"] != task
                or r["llm_calls"] > recipe["calls"]
                or r["llm_calls"] > 2
                or r["local_cpu_seconds"] >= 60
                or ma != markers.compare(draft, revised)
                or qa != work.quality.evaluate(row, scenes[task])
            ):
                raise Pause("integrity")
            d = r.get("diagnostics", {})
            g = j["gate"]
            key = task[9:21]
            scope = f" / {arm}-{recipe['paradigm']} / {key}"
            evidence = f"campaigns/{root.name}/round-000001/{rel}"

            def flag(code, level, problem, source, next_step):
                add(code, level, problem + " · " + evidence, source, next_step, scope)

            if r["outcome"] == "terminal_length":
                flag(
                    "length",
                    "medium",
                    "Provider ended at the token limit.",
                    "research_watch_transport.py",
                    "Terminal reply, no retry.",
                )
            elif r.get("runtime_error"):
                flag(
                    "editor_error",
                    "high",
                    "Invalid or timed-out editor execution",
                    "research_editor.py:350",
                    "Check writer receipts and worker isolation separately.",
                )
            if d.get("malformed_or_truncated_replies"):
                flag(
                    "format-" + recipe["paradigm"],
                    "medium",
                    "Incomplete or malformed response " + str([a["status"] for a in r["attempts"]]),
                    "research_editor.py:190 or research_systems.py:130",
                    "Review response contract and finish reason.",
                )
            if d.get("degeneration"):
                flag(
                    "degeneration",
                    "high",
                    "Repetitive generation",
                    "research_systems.py:64",
                    "Retire this writer/strategy pairing if repeated.",
                )
            if work.echo_only(row):
                flag(
                    "echo-" + recipe["paradigm"],
                    "medium",
                    "All selected spans echoed or kept. No validated changes.",
                    "research_editor.py:220",
                    "Separate exact echo from filter attrition.",
                )
            if ma["veto"] or ma["shorter_review"]:
                flag(
                    "stock-veto" if ma["veto"] else "shortening",
                    "medium" if ma["veto"] else "noise?",
                    f"Corrected marker change {ma['changes']['corrected']['count']:+d}, {ma['veto'] or 'review only'}",
                    "research_markers.py:217",
                    "Inspect phrases and denominator.",
                )
            if (qa.get("wqrm_delta") or 0) > 0 and (ma["veto"] or g == "fidelity"):
                flag(
                    "proxy-disagreement",
                    "medium",
                    f"WQRM {qa['wqrm_delta']:+.3f} despite {g} or new stock language.",
                    "research_signals.py:155",
                    "Preserve independent gates.",
                )
            if g in ("constraints", "diversity", "unjudged", "fidelity_uncertain", "fidelity"):
                flag(
                    "gate-" + g,
                    "medium",
                    f"Gate {g}. See findings and retained diff.",
                    "story_contract.py:15, evaluate_prose.py:38",
                    "Inspect for drift versus reviewer error.",
                )
            if r["local_cpu_seconds"] > 30:
                flag(
                    "cpu_slow",
                    "medium",
                    f"Editor took {r['local_cpu_seconds']:.2f}s",
                    "research_editor.py:340",
                    "Profile worker overhead.",
                )
            if row.get("wqrm_shadow", {}).get("status") != "ok":
                flag(
                    "missing_score",
                    "high",
                    "WQRM unavailable",
                    "wqrm_shadow.py:141",
                    "Do not credit missing observations.",
                )
            rows.append(
                dict(
                    arm=arm,
                    method=recipe["paradigm"],
                    task=task,
                    receipt=evidence,
                    calls=r["llm_calls"],
                    gate=g,
                    raw=r["raw_edit"],
                    retained=r["retained_edit"],
                    craft=qa["codex_delta"],
                    q=qa["quality_gain"],
                    eligible=work.rd4.qualifies(row),
                    wqrm=qa["wqrm_delta"],
                    style=qa["style_continuity_delta"],
                    markers=ma["changes"]["corrected"],
                    veto=ma["veto"],
                    review=ma["shorter_review"],
                    outcome="exact_echo" if work.echo_only(row) else r["outcome"],
                    diff=changed(draft, revised),
                    fingerprint=digest(revised),
                    findings=j.get("story_audit", {}).get("findings", {}),
                    raw_craft=j["comparisons"].get("draft", {}).get("material_win", False),
                    votes=[x["evidence"] for x in j["comparisons"].get("draft", {}).get("votes", [])],
                )
            )
    high = all(work.quality.features(scenes[t]["ai_draft"])["slop"] >= 20 for t in tasks)
    leads = []
    for arm, recipe in arms.items():
        wins = [r for r in rows if r["arm"] == arm and r["eligible"]]
        if len(wins) == 2 and high and len({w["fingerprint"] for w in wins}) == 2:
            leads.append(
                dict(
                    recipe=recipe,
                    digest=digest(recipe),
                    tasks=tasks,
                    receipts=[r["receipt"] for r in wins],
                    mean_q=sum(w["q"] for w in wins) / 2,
                    confirmation="required",
                    promotion=False,
                )
            )
    return dict(
        hypothesis=plan["hypothesis"],
        decision=report["reason"],
        rows=rows,
        lessons=rec["lessons"],
        retrieved=snap["lessons"],
        nudge=work.evaluate_stop(report["history"]),
        issues=notes,
        leads=leads,
    )


def finalize(number, scope_exit):
    state = work.load_state()
    if number != state["sequence"] + 1:
        raise Pause("integrity")
    payload = transport.checked(read(ROOT / f"plans/{number:06}.json"))
    cfg = payload["config"]
    model = cfg["writers"][0]
    phase = cfg["watch"]["phase"]
    name = cfg["campaign"]
    root = work.RUNS / name
    status = read(root / loopfile) if (root / loopfile).exists() else {}
    if status.get("reason") == "charge":
        raise Pause("charge")
    if status.get("reason") == "delivery":
        raise Pause("delivery")
    all_items = transport.journal(ROOT)
    if any(x["status"] == "pending" for x in all_items.values()):
        raise Pause("delivery")
    usage = reconcile(root, cfg, all_items)
    expected = Counter(state["usage"]) + Counter(usage)
    if expected != Counter(x["resource"] for x in all_items.values()):
        raise Pause("integrity")
    state.update(usage=dict(expected), sequence=number, cooldowns=payload["cooldowns"])
    elapsed = round(time.time() - payload["started"], 1)
    if model in transport.LOCAL:
        state["local"] += 1
    reason = status.get("reason", "launch")
    if status.get("finished") and not scope_exit:
        report = unwrap(root / "round-000001/report.json")
        if (
            usage != report["usage"]
            or status["pending"]
            or status["dispatch"]["in_flight_reservations"]
            or status["remaining"]
            or status["mode"] != "exploration_mode"
        ):
            raise Pause("integrity")
        review = observe(root, cfg, report)
        state["models"][model] = dict(
            receipt=digest(report), name=name, count=state["models"].get(model, {}).get("count", 0) + 1
        )
        state["completed"] += 1
        if phase != "comparison":
            state["high"] += 1
        if review["leads"]:
            write_json(local(ROOT, f"leads/{number:06}.json"), transport.seal(review["leads"]))
        state["no_yield"] = (
            state["no_yield"] + 1
            if review["nudge"] in ("echo_only", "format", "no_challenger_review")
            else 0
        )
        state["last_nudge"] = review["nudge"]
        if state["no_yield"] >= 2:
            issue(
                "challenger-stall",
                "high",
                f"{model} / R{number}",
                "Consecutive ineffective challengers, control scores excluded.",
                "research_watch.py:evaluate_stop",
                "Rotate model and mechanism on the next disjoint pair.",
                status="nudged",
            )
        for lead in review["leads"]:
            if lead["mean_q"] > state.get("best", {}).get("mean_q", -100):
                state["best"] = dict(recipe=lead["digest"], mean_q=lead["mean_q"], sequence=number)
    else:
        if reason in ("charge", "delivery", "integrity", "operator"):
            raise Pause(reason)
        if reason == "quota":
            state["resume_after"] = time.time() + 2700
        elif (
            reason in ("provider_refused", "route", "credential", "daily")
            and model in transport.EXTERNAL
        ):
            state["cooldowns"][model] = time.time() + 2700
        state["last_nudge"] = "Abandoned safely at " + reason + ". Choose a different approach."
        issue(
            "pause-" + reason,
            "high",
            f"{model} / R{number}",
            f"Exit {scope_exit}, see checks/r{number:06}/screen.log",
            "research_loop.py:run",
            "All reservations reconciled. Diagnose before continuing.",
        )
        review = dict(nudge=reason, rows=[], issues=[], leads=[], hypothesis="unfinished")
    review.update(
        usage=usage,
        model=model,
        name=name,
        phase=phase,
        seconds=elapsed,
        sequence=number,
        scope_exit=scope_exit,
    )
    write_json(local(ROOT, f"reviews/{number:06}.json"), transport.seal(review))
    write_json(ROOT / "state.json", transport.seal(state))
    append(
        "STATUS.md",
        f"- {stamp()} · {phase} · {model}, scope exited · {state['completed']} rounds completed. "
        f"R{number} {elapsed}s, {usage}, all {len(all_items)} cumulative receipts reconciled. "
        f"Available {transport.headroom():.1f} GiB. Last observation {review['nudge']}, "
        f"best exploratory lead {state.get('best', 'none')}. Confirmation unavailable. Next check at next round exit or monitoring interval.",
    )
    return review


loopfile = "loop-status.json"
