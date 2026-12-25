"""rd-v2 integration. Separate output namespaces, shared real writer authority."""

from datetime import datetime, timezone
from pathlib import Path
import os

from scripts import research_cpu_portfolio as cpu, research_evidence as evidence
from scripts import research_systems as systems, writer_providers as providers
from scripts.prose_common import read_json
from scripts.research_cases import digest, local

VERSION = "sealed-loop-v3"
METHODS = {"algorithmic": "combined", "classifier": "classifier", "hybrid": "rank"}
BASE = cpu.ROOT.parent


def root_for(name, offline):
    return local(BASE, ("rehearsal/" if offline else "live-screen/") + name)


def authority(root, cfg):
    # A new output directory must never create a second daily writer budget.
    if cfg.get("study") == "rd-v4":
        from scripts.research_rd4 import ROOT
        return ROOT
    if cfg.get("study")=="rd-v3":
        from scripts.research_rd3 import ROOT
        return ROOT
    if cfg.get("version") == VERSION and not cfg["offline"]:
        return evidence.CAMPAIGNS
    return root.parent


def live_gate(cfg, resume=False):
    if os.environ.get("ALLOW_NVIDIA_LIVE_SCREEN") != "true" or not os.environ.get(
        "NVIDIA_API_KEY"
    ):
        raise ValueError("Live writer disabled or missing exported credential")
    now = datetime.now(timezone.utc)
    if now.date().isoformat() < "2026-12-26":
        raise ValueError("Writer day not available")
    day = local(evidence.CAMPAIGNS, "_daily/" + now.date().isoformat() + ".json")
    if not resume and day.exists() and read_json(day)["ids"]:
        raise ValueError("Use an unused UTC day")
    proof = providers.research_offer(providers.LIGHTNING)
    if proof["zero_cost"] is not True or proof["purposes"] != ["research-prose"]:
        raise ValueError("Missing free writing route")


def bind(cfg, registered, *, tag=None,cycle=None):
    if tag:
        from scripts import local_rewriter, research_ollama
        from scripts.research_split import sha
        if (cfg["offline"] or cfg["writers"] != ["ollama/" + tag] or cfg["first"] != "portfolio"
                or (not cycle and not cfg["campaign"].startswith("rd-lamp-local-"))):
            raise ValueError("Invalid local portfolio")
        cfg["ollama"] = research_ollama.contract(tag)
        cfg["identity"] = digest([cfg["identity"], cfg["ollama"], sha(Path(local_rewriter.__file__))])
    elif cfg["writers"] != [providers.LIGHTNING] or cfg["first"] != "portfolio":
        raise ValueError("rd-v2 requires the single Lightning portfolio")
    if cycle:
        from scripts import research_rd3
        if (not tag or cfg["track"]!="lamp" or cfg["size"]!=2 or cfg["daily"]!=(32 if cycle=="bounded" else 60) or cfg["wall"]!=7200
                or registered!=29 or cfg["offline"]):
            raise ValueError("Invalid locked experiment")
        if cycle == "bounded":
            from scripts import research_rd4
            research_rd4.bind(cfg)
        else:
            research_rd3.bind(cfg,cycle)
    elif not cfg["offline"]:
        if (
            cfg["track"] != "lamp"
            or cfg["size"] != 2
            or cfg["rounds"] != 1
            or cfg["caps"] != {"writer": 10, "judge": 60, "research": 2}
            or cfg["daily"] != 10
            or cfg["wall"] != 7200
            or registered != 29
        ):
            raise ValueError("Invalid bounded LAMP screen")
    cpu.verify_model()
    cfg.update(
        version=VERSION,
        cpu_model=cpu.MODEL_SHA,
        cpu_methods=METHODS,
        identity=digest([VERSION, cfg["identity"], cpu.MODEL_SHA, METHODS]),
    )
    return cfg


def portfolio(cfg):
    from scripts.research_branches import initial
    from scripts.research_editor import check_recipe

    base = initial(cfg["writers"][0])["active"]["editor"]
    return {
        method: check_recipe(systems.switch(base, "paradigm", method), cfg["writers"])
        for method in systems.BUDGETS
    }


def import_lessons(store, index):
    # Explicit one-way path from fit/exploration to research. Never read the
    # synthetic campaign store into a live run.
    saved = read_json(local(cpu.ROOT, "_procedures/verified.json"))["entries"]
    evidence.verify(saved, index)
    for entry in saved:
        evidence.publish(store, index, entry["payload"])


def execute_cpu(bus, task, inputs, recipe):
    from scripts.research_editor import EditorError, execute_slots
    from scripts.research_hybrid import prepare
    from scripts.evolution import _edit_ratio
    import subprocess

    method = METHODS[recipe["paradigm"]]
    draft = inputs["ai_draft"]
    try:
        if method == "rank":
            prepared, targets, stats = prepare(inputs)
        else:
            result = cpu.screen(draft, (method,), inputs.get("context_before", ""))[
                method
            ]
    except (ValueError, TypeError, OSError, subprocess.TimeoutExpired) as e:
        raise EditorError(0) from e
    if method == "rank":
        row = execute_slots(
            bus, task, prepared, recipe, ranked=targets, original_draft=draft
        )
        row["local_cpu_seconds"] += stats["preparation_seconds"]
        row["diagnostics"].update(stats, cpu_preclean_applied=stats["preclean_edits"],
                                  writer_accepted_targets=row["accepted"])
        row["accepted"] += stats["preclean_edits"]
        if row["retained_edit"] and row["outcome"] in (
            "unchanged",
            "no_target",
            "veto",
        ):
            row["outcome"] = "rewrite"
        return row
    text = result["text"]
    ratio = _edit_ratio(draft, text)
    return dict(
        rewritten_text=text,
        attempts=[],
        llm_calls=0,
        local_cpu_seconds=result["seconds"],
        raw_edit=ratio,
        retained_edit=ratio,
        selected=result["targets"],
        accepted=len(result["rules"]),
        coverage=float(bool(result["targets"])),
        outcome="rewrite" if ratio else "veto" if result["available"] else "no_target",
        diagnostics=dict(
            echo_targets=0,
            cross_span_copy=0,
            formatting=0,
            complete_replies=0,
            malformed_or_truncated_replies=0,
            validator_vetoes=result["veto"],
            proposed=result["available"],
            applied_rules=result["rules"],
        ),
    )
