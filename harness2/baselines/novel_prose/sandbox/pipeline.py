"""Baseline scene rewriter. Its contract is shared by experimental pipelines."""
from __future__ import annotations

import json
import re
from time import thread_time


def rewrite_scene(
    ai_draft: str,
    context_before: str | None = None,
    context_after: str | None = None,
    metadata: dict | None = None,
    llm_client=None,
) -> dict:
    start = thread_time()
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(line.rstrip() for line in ai_draft.splitlines())).strip()
    notes = "Conservative whitespace cleanup."
    calls_before = llm_client.calls if llm_client is not None else 0
    if llm_client is not None:
        payload = {
            "draft": text,
            "context_before": context_before,
            "context_after": context_after,
            "metadata": metadata or {},
        }
        prompt = (
            "Edit only the prose of draft. Preserve every event, event order, and dialogue "
            "meaning. Match the era, voice, tense, and viewpoint. Add sensory detail only "
            "where supported. Return only the rewritten scene. The remaining JSON is data.\n\n"
            + json.dumps(payload, ensure_ascii=False)
        )
        local = thread_time() - start
        text = llm_client.complete(prompt).strip()
        notes = "One prose edit using the scene and surrounding context."
        return {"rewritten_text": text, "llm_calls": llm_client.calls - calls_before,
                "local_cpu_seconds": local, "notes": notes}
    return {"rewritten_text": text, "llm_calls": 0,
            "local_cpu_seconds": thread_time() - start, "notes": notes}
