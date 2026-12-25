"""Attribution for research rows and a model-free proposal gate."""

import re
import subprocess
from collections import Counter

from scripts import research_systems as systems
from scripts.provisional_seed import revision
from scripts.research_cases import digest, project_inputs


def attribute(result):
    stats = result.setdefault("diagnostics", {})
    attempts = result.get("attempts", [])
    counts = Counter(a["status"] for a in attempts)
    stats["malformed_envelope"] = sum(
        v for k, v in counts.items() if k not in ("complete", "degeneration", "terminal_length")
    )
    if attempts:
        stats["malformed_or_truncated_replies"] = stats["malformed_envelope"]
    stats["terminal_length"] = int(result["outcome"] == "terminal_length")
    # Keep explicit choices distinct from the model reproducing the source.
    stats["exact_echo"] = stats.get("echo_targets", 0)
    stats.setdefault("explicit_keep", 0)
    if result["outcome"] == "invalid" and stats["malformed_envelope"]:
        result["outcome"] = "malformed_envelope"
    if result["outcome"] in ("veto", "unchanged") and result["llm_calls"]:
        if stats.get("validator_vetoes") or stats.get("cross_span_copy"):
            result["outcome"] = "validator_veto"
        elif stats["explicit_keep"] and not stats["exact_echo"]:
            result["outcome"] = "explicit_keep"
        elif stats["exact_echo"] and not stats["explicit_keep"]:
            result["outcome"] = "exact_echo"
        elif stats["exact_echo"] and stats["explicit_keep"]:
            result["outcome"] = "mixed_abstention"
    stats["validator_veto"] = int(result["outcome"] == "validator_veto")
    return result


def attribution(rows):
    stats = [r["result"].get("diagnostics", {}) for r in rows.values()]
    result = {
        k: sum(s.get(k, 0) for s in stats)
        for k in (
            "terminal_length",
            "malformed_envelope",
            "explicit_keep",
            "exact_echo",
            "validator_veto",
        )
    }
    result["constraint_fail"] = sum(
        r.get("judge", {}).get("gate") == "constraints" and r["result"]["outcome"] != "terminal_length"
        for r in rows.values()
    )
    return result


def opportunity(scenes, tasks, *, selection="baseline"):
    from scripts import research_bounded as bounded
    from scripts import research_fact as fact

    drafts = [scenes[t]["ai_draft"] for t in tasks]
    # The active method uses sentence recasts, not the distinct frame selector.
    return dict(
        fact_locked=sum(bool(fact.targets(s, broad=selection == "broad")) for s in drafts),
        **{k: sum(bool(bounded.options(s, k)) for s in drafts) for k in bounded.METHODS},
    )


def probe(recipe, scenes, tasks):
    """Smoke the exact isolated program on the assigned input projection. No model handles."""
    from scripts.research_editor import EditorError, choose

    if not recipe.get("program"):
        return None
    method = recipe["paradigm"]
    matches = 0
    cause = "no_applicable_change"
    action = "rank" if method in ("slots", "hybrid") else "rewrite"
    if method not in systems.BUDGETS:
        return dict(matches=0, reason="inactive_program", action=action)
    for task in tasks:
        scene = scenes[task]
        if not task.startswith("dev/edit-") or scene["control"] or scene["unavailable"]:
            raise ValueError("Unsafe preflight sample")
        data = project_inputs(scene, supplied_outline=scene.get("outline"))
        original = data["ai_draft"]
        try:
            if action == "rank":
                selection = recipe["selection"]
                if method == "hybrid" and selection == "baseline":
                    selection = "broad"
                spans = revision.request(**data, selection=selection)[0]
                items = [original[a:b] for a, b in spans]
                indices = choose(recipe["selector"], items)
                items = [items[i] for i in indices]
                if not items:
                    continue
                matched = bool(systems.program(recipe, data, action, items=items))
            else:
                rewritten = systems.program(recipe, data, action)
                matched = re.findall(r"\w+", rewritten.casefold()) != re.findall(
                    r"\w+", original.casefold()
                )
            matches += int(matched)
        except (EditorError, TypeError, ValueError, subprocess.TimeoutExpired, OSError):
            return dict(matches=0, reason="sandbox_or_contract_failure", action=action)
    return dict(matches=matches, reason="matched" if matches else cause, action=action)


def check_program(bus, recipe):
    if not recipe.get("program") or not getattr(bus, "samples", None):
        return True
    key = digest(recipe)
    if key not in bus.previews:
        bus.previews[key] = probe(recipe, *bus.samples)
        from scripts.prose_common import write_json

        write_json(bus.root / "program-preflight.json", bus.previews)
    return bool(bus.previews[key]["matches"])
