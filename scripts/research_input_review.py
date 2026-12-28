"""Local source review for bounded prose edits. No inference or source mutation."""

import json

from scripts import research_autonomy as guard
from scripts.research_cases import digest, project_inputs


def assess(data, locks, reviews=None):
    """Verify a supervisor's source-bound semantic assessment and mechanical reach.

    Each genuine outline entry needs an explicit assessment, including whether it
    requires action on the page. The host already checks literal locks separately.
    Keep excerpts and semantic notes out of the resulting machine record.
    """
    text = data["ai_draft"]
    key = digest(data)
    pool = guard.slot_pool(text, {digest(text): locks} if locks else None)
    outline = data.get("outline") or []
    requirements = [outline] if isinstance(outline, str) else list(outline)
    if locks and requirements:
        directive = "Preserve these exact words in their original order: " + json.dumps(
            [text[i:j] for i, j in locks], ensure_ascii=False
        )
        if requirements[-1] == directive:
            requirements.pop()
    problems = [] if pool else ["no_eligible_site"]
    checked, required = [], []
    records = (reviews or {}).get(key, [])
    if not isinstance(records, list) or len(records) != len(requirements):
        problems.append("missing_source_review")
    else:
        for i, item in enumerate(records):
            mode, state = item["mode"], item["state"]
            if mode not in ("on_page", "order_only", "preserve", "unclear") or state not in (
                "covered",
                "repair",
                "missing",
                "ambiguous",
                "conflict",
            ):
                raise ValueError("Unknown source review category")
            anchor = item["witness"]
            start = text.find(anchor)
            if not anchor.strip() or start < 0 or text.find(anchor, start + 1) != -1:
                problems.append("unbound_witness")
                continue
            end = start + len(anchor)
            site = next((n for n, (a, b) in enumerate(pool) if a <= start and end <= b), None)
            checked.append(dict(entry=i, mode=mode, state=state, span=[start, end], pool_index=site))
            if mode == "unclear" or state in ("ambiguous", "conflict", "missing"):
                problems.append("resolve_source")
            if state != "covered":
                if any(max(start, a) < min(end, b) for a, b in locks):
                    problems.append("locked_witness")
                elif site is None:
                    problems.append("outside_pool")
                elif site >= 3:
                    problems.append("outside_baseline")
                elif state == "repair":
                    required.append(list(pool[site]))
    return dict(
        source=key,
        eligible=len(pool),
        checks=checked,
        required_sites=required,
        reasons=sorted(set(problems)),
        ready=not problems,
    )


def panel(scenes, locks, reviews=None):
    return {
        t: assess(project_inputs(s, supplied_outline=s.get("outline")), locks[t], reviews)
        for t, s in scenes.items()
        if not s["control"]
    }
