"""One foreground checkpoint of continuous-watch-01. No scheduling or provider worker."""

import argparse
import copy
import json
import os
import signal
import time
from datetime import datetime, timezone
from types import SimpleNamespace

from scripts import prose_calibration
from scripts import prose_experience as memory
from scripts import research_branches as branches
from scripts import research_cases as cases
from scripts import research_data as data
from scripts import research_evidence as evidence
from scripts import research_loop as loop
from scripts import research_markers as markers
from scripts import research_ollama as ollama
from scripts import research_rd3 as rd3
from scripts import research_rd4 as rd4
from scripts import research_roles as roles
from scripts import research_signals as quality
from scripts import research_systems as systems
from scripts import research_v3 as v3
from scripts import research_watch_transport as watch
from scripts import story_contract as story
from scripts import writer_providers as api
from scripts.prose_common import ROOT as PROJECT
from scripts.prose_common import read_json as read
from scripts.prose_common import write_json
from scripts.research_cases import digest, local
from scripts.research_split import sha
from scripts.research_transport import Pause
from scripts.sealed_exclusion import Exclusion

ROOT = rd4.ROOT.parent / "continuous-watch-01"
RUNS = ROOT / "campaigns"
SWITCH = watch.CUTOVER
FIRST = "rd-lamp-live-02"
COMPARISON = v3.BASE / "live-screen/rd-lamp-local-01/round-000001/panel.json"
SOURCE = rd4.ROOT / "campaigns/_procedures/verified.json"
FOCUSES = (
    "Try a deterministic zero-call transform using a genuinely different syntax or rhythm operation. Preserve arguments and semantic scope.",
    "Recover valid local clauses after writer drift. Balance missed opportunity, stock substitutions, anchors, and actual retention.",
    "Test a CPU ranking or phrase mechanism for high-marker exposition. Reject invented detail, count echoes separately.",
    "Address whole-passage cadence and stale abstractions while keeping time, intent and epistemic scope. Test a compatible independent CPU lever.",
    "Find a stronger editor on structurally different drafts. Learn from failure diagnostics and test a distinct hypothesis.",
)


def import_lessons(shared, index):
    entries = read(SOURCE)["entries"]
    evidence.verify(entries, index)
    for e in entries:
        evidence.publish(shared, index, e["payload"])


def recent(shared, index, family):
    if not (shared / "verified.json").exists():
        return []
    entries = read(shared / "verified.json")["entries"]
    return index.check(
        memory.retrieve(
            shared, family, records=[dict(e["payload"], id=e["receipt"]) for e in entries[-2:]]
        )
    )


def echo_only(row):
    r = row["result"]
    d = r.get("diagnostics", {})
    return bool(
        r.get("selected")
        and not r["accepted"]
        and r["llm_calls"]
        and d.get("echo_targets", 0) >= r["selected"]
        and not d.get("malformed_or_truncated_replies")
        and not d.get("validator_vetoes")
        and not d.get("cross_span_copy")
    )


def diagnostics(summary, rows):
    from scripts.research_contracts import attribution

    summary.update(attribution(rows))
    pure = sum(echo_only(r) for r in rows.values())
    summary["echo_only_inputs"] = pure
    summary["veto"] = sum(
        r["result"]["outcome"] in ("veto", "validator_veto") and not echo_only(r) for r in rows.values()
    )
    summary["rejected_changes"] = sum(
        sum(r["result"].get("diagnostics", {}).get("validator_vetoes", {}).values())
        for r in rows.values()
    )


def selection(rows):
    """Apply selection vetoes to transient decisions only. Preserve all measured scores."""
    result = copy.deepcopy(rows)
    for group in result.values():
        for r in group.values():
            if r["markers"]["veto"]:
                r["quality"].update(eligible=False, win=False)
            if not rd4.qualifies(r):
                r["quality"]["win"] = False
    return result


def evaluate_stop(history):
    # Control judgments cannot mask a failed experimental direction.
    trials = [x for x in history if x["arm"] not in ("base", "monitor", "incumbent")]
    if any(x["degeneration"] for x in trials):
        return "degeneration"
    if trials and all(x["echo_only_inputs"] == x["assigned"] for x in trials):
        return "echo_only"
    if trials and all(x["malformed_or_truncated_replies"] and not x["applied_edits"] for x in trials):
        return "format"
    if not any(x["literary"] for x in trials):
        return "no_challenger_review"
    if not any(x["qualified"] for x in trials):
        return "no_joint_gain"
    return "inspect_lead"


def lock_values():
    if (
        os.getenv("HARNESS2_NO_DOTENV") != "1"
        or prose_calibration.promotion_allowed(story.JUDGE, "") is not False
        or story.STORY_RUBRIC != "story-independent-x2-v5"
        or quality.VERSION != "rd-quality-1"
        or story.JUDGE != "codex_cli/gpt-6.2-sol"
        or story.MIN_EDIT != 0.03
        or quality.WEIGHTS != dict(wqrm=0.4, antislop=0.15, style=0.2, codex=0.25)
    ):
        raise Pause("integrity")
    protected = read(rd4.ROOT / "experiment.json")
    # Legacy evaluator, calibrated profile, marker tables, exclusions and corpus permissions.
    files = {
        p: h
        for p, h in protected["files"].items()
        if p.endswith(
            (
                "/story_contract.py",
                "/prose_reward.py",
                "/evaluate_prose.py",
                "/prose_calibration.py",
                "/research_markers.py",
                "/research_signals.py",
                "/candidate_isolation.py",
                "/research_data.py",
                "/exposed.lock",
                "/human-baselines.json",
                "/american-english",
                "/th_en_US_v2.idx",
                "/th_en_US_v2.dat",
                "/wqrm_shadow.py",
                "/wqrm_cpu.py",
            )
        )
    }
    if len(files) < 12 or any(sha(PROJECT / p) != h for p, h in files.items()):
        raise Pause("integrity")
    return dict(
        protected=files,
        roles=roles.RESEARCH,
        model_pins={m: ollama.contract(m.split("/", 1)[1]) for m in watch.LOCAL},
        marker=markers.VERSION,
        veto=markers.RULE,
        judge=story.JUDGE,
        quality=quality.WEIGHTS,
        release=data.PIN,
        prior=sha(SOURCE),
        panel=rd3.PANEL_PIN,
        opening=sha(COMPARISON),
        promotion=False,
        confirmation=False,
    )


def boot():
    data.verify_release()
    quality.profile()
    v3.cpu.verify_model()
    values = lock_values()
    name = local(ROOT, "authority.json")
    if name.exists():
        if digest(values) != digest(watch.checked(read(name))):
            raise Pause("integrity")
    else:
        if (ROOT / "state.json").exists() or RUNS.exists():
            raise Pause("integrity")
        write_json(name, watch.seal(values))
    return digest(values)


def load_state():
    path = local(ROOT, "state.json")
    if not path.exists():
        if RUNS.exists() or (ROOT / "plans").exists():
            raise Pause("integrity")
        return dict(
            sequence=0,
            completed=0,
            local=0,
            high=0,
            cooldowns={},
            no_yield=0,
            models={},
            usage={},
            exploration_only=True,
        )
    return watch.checked(read(path))


def prior(state, model):
    ref = state["models"].get(model)
    if not ref:
        return None
    path = local(RUNS, ref["name"] + "/round-000001/report.json")
    report = read(path)
    if report.pop("receipt") != ref["receipt"] or digest(report) != ref["receipt"]:
        raise Pause("integrity")
    return report


def strategy(state, model, phase):
    s = branches.initial(model)
    if phase == "comparison":
        return s
    previous = prior(state, model)
    if previous:
        old = previous["next"]
        s.update(
            history=old["history"][-12:],
            retired=old["retired"][-64:],
            successor=old.get("successor"),
            retired_untested=old.get("retired_untested", [])[-20:],
            retired_harm=old.get("retired_harm", [])[-20:],
        )
        if (
            phase == "adaptive"
            and state["no_yield"] < 2
            and previous["action"] in ("explore", "keep")
            and old["active"]["editor"]["paradigm"] in systems.BUDGETS
            and old["previous"]
        ):
            s.update(active=old["active"], previous=old["previous"], losses=old["losses"])
            return s
    if phase == "adaptive":
        seeds = ("hybrid", "algorithmic", "whole_passage", "classifier", "slots", "two_pass")
        # Both counters can advance together, which skips every other mechanism.
        mode = seeds[(state["high"] - 1) % len(seeds)]
        editor = systems.switch(s["active"]["editor"], "paradigm", mode)
        if mode == "slots":
            editor["selection"] = "broad"
        s["active"]["editor"] = editor
    return s


def inputs(state, phase):
    scenes, eligible, reserve = data.panel("lamp", explore_only=True)
    if len(eligible) != 38 or reserve:
        raise Pause("integrity")
    allowed = rd3.panel(scenes, eligible)
    if phase == "comparison":
        tasks = watch.checked(read(COMPARISON))["tasks"]
    else:
        # Every high-marker component cycles once before reuse, including J/Q.
        allowed += [
            k
            for k in eligible
            if k not in allowed and quality.features(scenes[k]["ai_draft"])["slop"] >= 20
        ]
        if len(allowed) != 21:
            raise Pause("integrity")
        tasks = [allowed[(state["high"] * 2 + i) % len(allowed)] for i in (0, 1)]
    if len(set(tasks)) != 2 or not set(tasks) <= set(eligible):
        raise Pause("integrity")
    return scenes, tasks


def contract(state, model, phase, authority):
    n = state["sequence"] + 1
    scenes, tasks = inputs(state, phase)
    dev = {k: v["revision"] for k, v in cases.load_dev(PROJECT).items()}
    fixed = phase == "comparison"
    tag = model.split("/", 1)[1] if model in watch.LOCAL else None
    name = FIRST if fixed and model == api.LIGHTNING else f"watch-{n:06d}"
    if name == FIRST and (
        (v3.BASE / "live-screen" / FIRST).exists() or (evidence.CAMPAIGNS / FIRST).exists()
    ):
        raise Pause("integrity")
    args = SimpleNamespace(
        campaign_id=name,
        watch=True,
        offline_loop=False,
        first_lever="portfolio" if fixed else "auto",
        rounds=1,
        until_budget=False,
        screen_size=2,
        edit_source="lamp",
        interval_seconds=30 if fixed else 0,
        max_writer_calls=10 if fixed else 24,
        max_judge_calls=60 if fixed else 180,
        max_proposer_calls=2 if fixed else 5,
        wall_seconds=7200,
        local_ollama_model=tag,
        local_daily_writer_calls=10,
        daily_writer_calls=10,
        free_writer=[model],
    )
    cfg = loop.config(args, dev)
    cfg.update(
        explore=digest(tasks),
        reserve=digest([]),
        version=v3.VERSION,
        cpu_model=v3.cpu.MODEL_SHA,
        cpu_methods=v3.METHODS,
    )
    if tag:
        cfg["ollama"] = ollama.contract(tag)
        cfg["identity"] = digest(
            [cfg["identity"], cfg["ollama"], sha(PROJECT / "scripts/local_rewriter.py")]
        )
    cfg["identity"] = digest([v3.VERSION, cfg["identity"], v3.cpu.MODEL_SHA, v3.METHODS])
    if name == FIRST:
        frozen = read(v3.BASE / "checks/final-dry.json")["config"]
        for key in frozen:
            if key not in ("code", "explore") and frozen[key] != cfg[key]:
                raise Pause("integrity")
        if tasks != watch.checked(read(COMPARISON))["tasks"]:
            raise Pause("integrity")
    initial = strategy(state, model, phase)
    focus = FOCUSES[(state["high"] + state["no_yield"]) % len(FOCUSES)]
    if state.get("last_nudge"):
        focus += " Prior observation: " + state["last_nudge"]
    from scripts.research_contracts import opportunity

    cfg["watch"] = dict(
        sequence=n,
        phase=phase,
        tasks=tasks,
        initial=initial,
        authority=authority,
        focus=focus,
        opportunities=opportunity(scenes, tasks, selection=initial["active"]["editor"]["selection"]),
        inputs=[digest(cases.project_inputs(scenes[t])) for t in tasks],
    )
    return cfg


def plan():
    now = datetime.now(timezone.utc)
    if (ROOT / "STOP").exists():
        raise Pause("operator")
    authority = boot()
    state = load_state()
    if not (ROOT / "state.json").exists():
        write_json(ROOT / "state.json", watch.seal(state))
    attempts = watch.journal(ROOT)
    if any(r["status"] not in ("verified", "refused") for r in attempts.values()):
        raise Pause("delivery")
    if len(attempts) != sum(state["usage"].values()):
        raise Pause("integrity")
    if state.get("resume_after", 0) > now.timestamp():
        raise Pause("quota")
    rot = state["local"]
    model, probes = watch.select(ROOT, now, rot, state["cooldowns"])
    phase = (
        "comparison"
        if model not in state["models"]
        else "high_portfolio"
        if state["models"][model]["count"] == 1
        else "adaptive"
    )
    if (
        model == api.LIGHTNING
        and phase == "comparison"
        and watch.available(ROOT, now.date().isoformat()) != 10
    ):
        state["cooldowns"][model] = int(now.timestamp()) + 2700
        model, extra = watch.select(ROOT, now, rot, state["cooldowns"])
        probes.update(extra)
        phase = "comparison" if model not in state["models"] else "adaptive"
    cfg = contract(state, model, phase, authority)
    name = cfg["campaign"]
    if (RUNS / name).exists():
        raise Pause("integrity")
    payload = dict(config=cfg, probes=probes, cooldowns=state["cooldowns"], started=time.time())
    path = local(ROOT, f"plans/{state['sequence'] + 1:06}.json")
    if path.exists():
        raise Pause("unfinished_plan")
    write_json(path, watch.seal(payload))
    return payload


def run(n):
    state = load_state()
    payload = watch.checked(read(local(ROOT, f"plans/{n:06}.json")))
    cfg = payload["config"]
    model = cfg["writers"][0]
    phase = cfg["watch"]["phase"]
    if (
        n != state["sequence"] + 1
        or cfg != contract(state, model, phase, boot())
        or (ROOT / "STOP").exists()
        or (model not in watch.LOCAL and watch.today() < SWITCH)
    ):
        raise Pause("integrity")
    if model in watch.LOCAL:
        ollama.verify(cfg["ollama"])
    else:
        watch.external_gate(ROOT, model)
    loop.probe_isolation()
    root = local(RUNS, cfg["campaign"])
    root.mkdir(parents=True, exist_ok=False)
    write_json(root / "loop.json", dict(contract=cfg, started=payload["started"]))
    bus = watch.WatchTransport(root, cfg, payload["started"] + cfg["wall"])
    signal.signal(signal.SIGTERM, lambda *_: setattr(bus, "stopping", True))
    scenes, tasks = inputs(state, phase)
    return loop.run(bus, Exclusion(), scenes, tasks, [], payload["started"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["run", "boot", "plan"])
    parser.add_argument("sequence", type=int, nargs="?")
    args = parser.parse_args()
    if args.action == "boot":
        print(boot())
    elif args.action == "plan":
        print(json.dumps(plan()))
    else:
        raise SystemExit(run(args.sequence))
