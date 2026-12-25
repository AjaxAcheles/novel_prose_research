"""Read-only, quote-localized counterfactual on the two archived development screens."""

import json
import re
from pathlib import Path

from scripts.evolution import _edit_ratio
from scripts.prose_common import read_json
from scripts.research_cases import load_dev


def localize(row, draft):
    result = row["result"]
    text = result["rewritten_text"]
    edits = []
    offset = 0
    for span in result["spans"]:
        a, b, length = (span[k] for k in ("start", "end", "replacement_length"))
        left = a + offset
        edits.append((a, b, left, left + length))
        offset += length - (b - a)

    def retain(excluded):
        out = draft
        for i, (a, b, x, y) in reversed(list(enumerate(edits))):
            if i not in excluded:
                out = out[:a] + text[x:y] + out[b:]
        return out

    assert retain(set()) == text and _edit_ratio(draft, text) == row["edit_ratio"]
    findings = row["judge"]["story_audit"]["findings"]
    hits = {}
    for kind in ["introduced", "ambiguous", "unresolved"]:
        hits[kind] = set()
        for f in findings[kind]:
            matched = set()
            for k, body, index in [("draft_quote", draft, 0), ("revision_quote", text, 2)]:
                quote = f[k]
                if not quote:
                    continue
                for m in re.finditer(re.escape(quote), body):
                    matched.update(
                        i for i, e in enumerate(edits) if e[index] < m.end() and e[index + 1] > m.start()
                    )
            if kind != "unresolved" and len(matched) != 1:
                raise ValueError("Review localization", kind, matched)
            hits[kind].update(matched)
    bad = hits["introduced"]
    return {
        "gate": row["judge"]["gate"],
        "retained": len(edits),
        "edit": row["edit_ratio"],
        "flags": {k: len(v) for k, v in findings.items()},
        "localized": {k: sorted(v) for k, v in hits.items()},
        "without_introduced": _edit_ratio(draft, retain(bad)),
        "without_both": _edit_ratio(draft, retain(bad | hits["ambiguous"])),
    }


def audit(root):
    scenes = load_dev(root)
    for campaign in ["recast", "intent"]:
        folder = root / f"runs/novel_prose/rewrite-research/phase4-live-{campaign}-01"
        state = read_json(folder / "state.json")
        for arm, tasks in state["payloads"].items():
            for i, task in enumerate(tasks, 1):
                assert not scenes[task]["unavailable"]
                row = read_json(folder / f"round-000001/{arm}/evaluations/{task}.json")
                if "story_audit" in row["judge"]:
                    yield dict(
                        screen=campaign, arm=arm, scene=i, **localize(row, scenes[task]["ai_draft"])
                    )


if __name__ == "__main__":
    print(json.dumps(list(audit(Path(__file__).resolve().parents[1]))))
