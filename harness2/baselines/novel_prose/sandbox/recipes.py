"""Executable, data-only experiment recipes for unattended runs."""
from __future__ import annotations

import math
import re
from collections import Counter

from sandbox.pipeline import rewrite_scene
from scripts.prose_common import words

FAMILIES = ("algorithmic", "classifier", "prompt")
CUES = ("long", "repeated_opener", "dialogue", "stock_phrase")


def validate_recipe(recipe: dict) -> dict:
    family = recipe.get("family")
    if family not in (*FAMILIES, "baseline"):
        raise ValueError(f"Unknown recipe family: {family!r}")
    name = recipe.get("name", family)
    if not isinstance(name, str) or not name.strip() or len(name) > 100:
        raise ValueError("Recipe name must contain 1–100 characters")
    rules = recipe.get("rules", [])
    if (not isinstance(rules, list) or len(rules) > 12 or any(
            not isinstance(rule, list) or len(rule) != 2 or not all(isinstance(s, str) for s in rule)
            or not rule[0].strip() or not rule[1].strip() or max(map(len, rule)) > 150
            for rule in rules)):
        raise ValueError("Use up to twelve literal [before, after] substitutions")
    guidance = recipe.get("guidance", "")
    if not isinstance(guidance, str) or len(guidance) > 1500:
        raise ValueError("Prompt guidance must be a string of at most 1,500 characters")
    weights = recipe.get("weights", {})
    if not isinstance(weights, dict) or set(weights) - set(CUES) or any(
            type(w) not in (int, float) or not math.isfinite(w) or abs(w) > 5 for w in weights.values()):
        raise ValueError("Invalid classifier weights")
    cutoff = recipe.get("cutoff", 0.5)
    if type(cutoff) not in (int, float) or not -10 <= cutoff <= 10:
        raise ValueError("Invalid classifier cutoff")
    flags = {key: recipe.get(key, True) for key in ("use_context", "use_metadata")}
    use_llm = recipe.get("use_llm", family == "prompt")
    if any(type(value) is not bool for value in [use_llm, *flags.values()]):
        raise ValueError("Recipe switches must be booleans")
    if family == "algorithmic" and use_llm:
        raise ValueError("Algorithmic recipes have zero model calls")
    if family in ("algorithmic", "classifier") and not rules:
        raise ValueError(f"{family} recipes need at least one editing rule")
    if family == "classifier" and not weights:
        raise ValueError("Classifier recipes need nonempty feature weights")
    if family == "prompt" and not use_llm:
        raise ValueError("Prompt recipes use a model call")
    return {"family": family, "name": name, "rules": rules, "guidance": guidance,
            "weights": weights, "cutoff": cutoff, "use_llm": use_llm, **flags}


def apply_recipe(recipe, draft, before, after, metadata, llm_client):
    recipe = validate_recipe(recipe)
    # Apply bounded literal edits only in narrative paragraphs. Keep quoted dialogue intact.
    paragraphs = re.split(r"(\n\s*\n)", draft)
    leading = [" ".join(words(p)[:2]).casefold() for p in paragraphs[::2]]
    repetitions = Counter(leading)
    remaining = [8] * len(recipe["rules"])
    has_dialogue = ['"' in p or '“' in p or p.lstrip().startswith(("—", "‘")) for p in paragraphs[::2]]
    for i, p in enumerate(paragraphs[::2]):
        if has_dialogue[i]:
            continue
        if recipe["family"] == "classifier":
            cues = {
                "long": len(words(p)) >= 75, "repeated_opener": repetitions[leading[i]] > 1,
                "dialogue": any(has_dialogue[max(0, i - 1):i + 2]),
                "stock_phrase": any(src in p for src, _ in recipe["rules"]),
            }
            if sum(recipe["weights"].get(tag, 0) * value for tag, value in cues.items()) < recipe["cutoff"]:
                continue
        for idx, (original, replacement) in enumerate(recipe["rules"]):
            matches = min(remaining[idx], p.count(original))
            p = p.replace(original, replacement, matches)
            remaining[idx] -= matches
        paragraphs[i * 2] = p
    guidance = recipe["guidance"] if recipe["use_llm"] else ""
    effective_metadata = dict(metadata) if recipe["use_metadata"] else {}
    if guidance:
        effective_metadata["editing_guidance"] = guidance
    return rewrite_scene(
        "".join(paragraphs),
        before if recipe["use_context"] else None,
        after if recipe["use_context"] else None,
        effective_metadata,
        llm_client if recipe["use_llm"] else None,
    )
