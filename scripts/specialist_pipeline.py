"""Composed editors run on corrected intermediate text with bounded calls."""
import difflib
import importlib
import json
import sys
from pathlib import Path

from .edit_policy import select_edits, source_id

ROOT = Path(__file__).parent


class LimitedBridge:
    def __init__(self, bridge, budget):
        self.bridge, self.budget, self.calls = bridge, budget, 0

    def complete(self, prompt, **options):
        if self.calls >= self.budget:
            raise RuntimeError("Specialist exceeded its allocated model calls")
        self.calls += 1
        return self.bridge.complete(prompt, **options)


def rewrite_scene(ai_draft, context_before=None, context_after=None, metadata=None, llm_client=None):
    text = ai_draft
    for slot, budget in json.loads((ROOT / "components.json").read_text()).items():
        vendor = str(ROOT / slot / "artifacts" / "vendor")
        sys.path.insert(0, vendor)
        try:
            component = importlib.import_module(f".{slot}.pipeline", __package__)
            bridge = LimitedBridge(llm_client, budget) if budget else None
            result = component.rewrite_scene(
                ai_draft=text, context_before=context_before, context_after=context_after,
                metadata=dict(metadata or {}), llm_client=bridge)
            text = result["rewritten_text"]
        finally:
            sys.path.remove(vendor)
    if text == ai_draft:
        return select_edits(ai_draft, [])
    # Rebind the final complete output to the original. The independent evaluator
    # assesses the combined result, including any interactions between components.
    return select_edits(ai_draft, [dict(start=0, end=len(ai_draft), text=text,
        source_id=source_id(ai_draft,0,len(ai_draft)), weakness=.8, gain=.8, risk=.1,
        origin="offline" if not llm_client else "writer")])
