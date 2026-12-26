#!/usr/bin/env python3
"""Recover whole existing sentences with source offsets and dependency closure."""

import difflib
import json
import re
from functools import lru_cache

from scripts.prose_proxy_study import GENERAL, TXT, enum, obj, present
from scripts.prose_reader_study import require


def boundaries(text):
    # Keep dialogue together when a quote spans a sentence break. Each span owns
    # its *leading* separator so a chosen paragraph opening survives verbatim.
    indices = [0]
    for hit in re.finditer(r"""[.!?](?:["”’])?(?=\s+["“‘A-Z])""", text):
        end = hit.end()
        prefix = text[:end]
        if re.search(r"\b(?:Mrs?|Ms|Dr|St|[A-Z])\.$", prefix):
            continue
        if prefix.count('"') % 2 or prefix.count("“") != prefix.count("”"):
            continue
        indices.append(end)
    return [*indices, len(text)]


def align(draft, revision):
    """Monotone many-to-many alignment, minimizing mismatched words and gratuitous merges."""
    require(draft.strip() and revision.strip(), "Empty source")
    x, y = boundaries(draft), boundaries(revision)

    @lru_cache(None)
    def words(side, i, k):
        text, edges = (draft, x) if side == 0 else (revision, y)
        return re.findall(r"\w+", text[edges[i] : edges[k]].casefold())

    @lru_cache(None)
    def solve(i, j):
        if i == len(x) - 1 and j == len(y) - 1:
            return 0, ()
        best = (float("inf"), ())
        for p in range(i + 1, min(i + 4, len(x))):
            for q in range(j + 1, min(j + 4, len(y))):
                if (p == len(x) - 1) != (q == len(y) - 1):
                    continue
                a, b = words(0, i, p), words(1, j, q)
                matches = sum(
                    w.size
                    for w in difflib.SequenceMatcher(
                        None, a, b, autojunk=False
                    ).get_matching_blocks()
                )
                cost = len(a) + len(b) - 2 * matches + 2 * (p - i + q - j - 2)
                rest, tail = solve(p, q)
                best = min(best, (cost + rest, ((x[i], x[p], y[j], y[q]), *tail)))
        return best

    spans = solve(0, 0)[1] or [(0, len(draft), 0, len(revision))]
    return [
        {"id": str(i), "D": [a, b], "R": [c, d]}
        for i, (a, b, c, d) in enumerate(spans, 1)
    ]


def choose_groups(draft, revision, spans, record):
    ids = {s["id"] for s in spans}
    require(
        isinstance(record, dict)
        and set(record) == {"decisions", "links", "survivors", "reason"}
        and set(record["decisions"]) == ids
        and present(record["reason"])
        and present(record["survivors"]),
        "Bad assembly decision",
    )
    require(all(v in ("D", "R") for v in record["decisions"].values()), "Bad option")
    chosen = {k for k, v in record["decisions"].items() if v == "R"}
    dependencies = []
    for g in record["links"]:
        require(
            isinstance(g, list) and set(g) <= ids and len(set(g)) >= 2,
            "Unknown dependency",
        )
        dependencies.append(set(g))
    # If an interdependent group is split, restore all overlapping groups.
    while True:
        old = chosen.copy()
        for g in dependencies:
            if not g <= chosen:
                chosen -= g
        if chosen == old:
            break
    source = {"D": draft, "R": revision}
    out = []
    kept = []
    whole = []
    for s in spans:
        k = s["id"]
        variant = "R" if k in chosen else "D"
        original = draft[slice(*s["D"])]
        replacement = revision[slice(*s["R"])]
        if original != replacement:
            whole.append(k)
            if variant == "R":
                kept.append(k)
        out.append(source[variant][slice(*s[variant])])
    text = "".join(out)
    return {
        "text": text,
        "kept": kept,
        "proper": bool(
            kept and len(kept) < len(whole) and text not in (draft, revision)
        ),
        "decision": record,
        "spans": spans,
        "changed_groups": len(whole),
    }


SALVAGE = (
    GENERAL
    + """You are selecting existing fiction edits, not writing prose. Each numbered unit has the source D and an optional alternative R. Read these in order. Prefer a revision only where it makes the experience better and preserves every concrete action, participant, object, timing, implication, viewpoint, uncertainty, possession and voice. Reject careless omissions and newly asserted motives or outcomes. Consider cadence and continuity at both joins. Select D or R for each unit. Link any units that must move together because of a pronoun, action, cause, setup/payoff or quotation. Give links as arrays of two or more different string IDs, [] when independent. A mixed linked group returns to D. In survivors briefly name details that still carry the meaning of any removed words. Give a short specific reason for your choices. No new fiction."""
)


def assemble(bus, route, key, draft, revision):
    spans = align(draft, revision)
    items = [
        {"id": s["id"], "D": draft[slice(*s["D"])], "R": revision[slice(*s["R"])]}
        for s in spans
    ]
    keys = [s["id"] for s in spans]
    schema = obj(
        {
            "decisions": obj({k: enum("D", "R") for k in keys}),
            "links": {
                "type": "array",
                "maxItems": 6,
                "items": {
                    "type": "array",
                    "minItems": 2,
                    "maxItems": 6,
                    "items": enum(*keys),
                },
            },
            "survivors": TXT,
            "reason": TXT,
        }
    )
    result = bus.call(
        route,
        "salvage",
        key,
        SALVAGE,
        json.dumps(items, ensure_ascii=False),
        schema,
        550,
    )
    try:
        return choose_groups(draft, revision, spans, result)
    except (ValueError, KeyError, TypeError):
        return {
            "text": None,
            "proper": False,
            "reason": "unusable selection",
            "spans": spans,
        }
