"""rd-v2 CPU preparation: guarded cleanup, then full-draft sentence ranking."""

import time

from scripts import research_cpu_portfolio as portfolio
from scripts.evolution import _edit_ratio

PRE_CLEAN = "combined"


def prepare(inputs):
    started = time.monotonic()
    if set(inputs) - {"ai_draft", "context_before", "outline"}:
        raise ValueError("Unapproved hybrid inputs")
    original = inputs["ai_draft"]
    clean = portfolio.screen(original, (PRE_CLEAN,))[PRE_CLEAN]
    draft = clean["text"]
    targets = portfolio.hybrid_targets(draft)
    elapsed = time.monotonic() - started
    if elapsed >= 52:
        raise ValueError("Insufficient time for downstream filters")
    return (
        inputs | {"ai_draft": draft},
        targets,
        {
            "preclean_edits": len(clean["rules"]),
            "preclean_ratio": _edit_ratio(original, draft),
            "preclean_vetoes": clean["veto"],
            "ranked_targets": len(targets),
            "preparation_seconds": elapsed,
        },
    )
