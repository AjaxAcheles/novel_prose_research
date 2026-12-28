"""Exploratory pairwise rubric. Raw taste, evidence, cost and net benefit remain separate."""

from __future__ import annotations

from scripts import research_a1_review as legacy
from scripts.main4 import alignment, forms
from scripts.main4.common import encode, require, sha
from scripts.main4_redesign.judgment import READ_TASK, span
from scripts.research_cases import digest

VERSION = "literary-net-v1"
COSTS = ("none", "minor_acceptable", "material_or_uncertain", "disqualifying")
FORM = forms.obj(
    choice=forms.enum("A", "B", "equal", "unable"),
    confidence=forms.enum("high", "medium", "low"),
    extent=forms.enum("line", "scene", "unclear"),
    cost=forms.enum(*COSTS),
    tradeoff=forms.TXT,
    evidence=legacy.READ["properties"]["evidence"],
    voice=forms.enum("A", "B", "equal", "unclear"),
    rhythm=forms.enum("A", "B", "equal", "unclear"),
    subtext=forms.enum("A", "B", "equal", "unclear"),
    repetition=forms.enum("A", "B", "equal", "unclear"),
    pacing=forms.enum("A", "B", "equal", "unclear"),
    diction=forms.enum("A", "B", "equal", "unclear"),
)
TASK = (
    READ_TASK
    + """
Choose by net reading preference. Do not reward length, change alone or text common to both.
Rate voice, rhythm, pacing, subtext, purposeful versus stale repetition, and diction separately.
For diction prefer precise language and penalize distracting stock phrasing only in context.
For each dimension select the better side or equal or unclear. Do not count surface cues.
For any preference cite the shortest unique excerpts touching the same difference on both sides.
Cost is none (empty tradeoff), minor_acceptable (specific cost plainly outweighed by the benefit),
material_or_uncertain (needs adjudication) or disqualifying. Describe any tradeoff in <=240 characters.
Acknowledge real costs without suppressing a raw preference. Aim at meaningful differences.
Return only the requested JSON. No assumptions about the author or which text came first."""
)


def pair(context, x, y):
    """Canonical x is the challenger. Two separate sessions receive only their own projection."""
    require(x.strip() and y.strip() and x != y, "Identity has no literary comparison")
    return [
        forms.packet(TASK, dict(preceding=context, A=a, B=b), FORM) for a, b in [(x, y), (y, x)]
    ]


def _orientation(context, x, y, order, item):
    packet = pair(context, x, y)[order]
    require(
        set(item) == {"request", "response", "session"}
        and item["request"] == sha(encode(packet))
        and forms.nonempty(item["session"], 128),
        "Unbound reading",
    )
    obj = forms.parse(FORM, item["response"], 6400)

    def canonical(v):
        return ("candidate" if (v == "A") != bool(order) else "other") if v in ("A", "B") else v

    raw = canonical(obj["choice"])
    cost = obj["cost"]
    note = obj["tradeoff"]
    reason = None
    if not (not note if cost == "none" else forms.nonempty(note, 240)):
        reason = "cost_evidence"
    sites = []
    ratio = None
    claims = []
    if raw in ("candidate", "other"):
        patches = alignment.atoms(x, y)
        # Reuse historical alignment primitives without overriding a reader's cost or confidence.
        try:
            require(1 <= len(obj["evidence"]) <= 2, "Missing or excessive evidence")
            for entry in obj["evidence"]:
                left, right = (entry["b"], entry["a"]) if order else (entry["a"], entry["b"])
                a, b = span(x, left, 180), span(y, right, 180)
                require(
                    a and b and left != right and forms.nonempty(entry["effect"], 240),
                    "Ambiguous witness",
                )
                hits = [
                    i
                    for i, p in enumerate(patches)
                    if legacy._touches(p.old, a) and legacy._touches(p.new, b)
                ]
                require(hits, "Evidence outside the change")
                changed = sum(legacy._quoted_change(x, y, patches[i], a, b) for i in hits)
                claims.append(hits)
                sites.extend(hits)
                ratio = min(changed / (len(left) + len(right)), ratio if ratio is not None else 1.0)
        except (ValueError, KeyError, TypeError, RecursionError):
            reason = "invalid_evidence"
        if reason is None:
            if obj["confidence"] == "low" or obj["extent"] == "unclear":
                reason = "uncertain"
            elif cost not in ("none", "minor_acceptable"):
                reason = cost
            elif ratio is None or ratio < legacy.QUOTE_ALERT:
                reason = "weak_attribution"
    elif obj["evidence"]:
        reason = "unexpected_evidence"
    return dict(
        raw=raw,
        confidence=obj["confidence"],
        scope=obj["extent"],
        severity=cost,
        tradeoff=note,
        sites=sorted(set(sites)),
        claims=claims,
        quote_fraction=ratio,
        order=order,
        signature=sha(item["response"]),
        problem=reason,
        dimensions={
            k: canonical(obj[k])
            for k in ("voice", "rhythm", "subtext", "repetition", "pacing", "diction")
        },
    )


def reconcile(context, x, y, items):
    if x == y:
        require(not items, "Identity cannot receive evidence")
        return dict(
            net="identical", raw="identical", votes=[], qualified=False, shared=[], release=False
        )
    require(
        len(items) == 2 and items[0]["session"] != items[1]["session"],
        "Two fresh readings required",
    )
    rows = [_orientation(context, x, y, i, item) for i, item in enumerate(items)]
    changes = alignment.atoms(x, y)
    moves = legacy._moves(x, y, changes)
    common = set.intersection(*[{moves.get(k, k) for k in v["sites"]} for v in rows])
    raw = rows[0]["raw"] if rows[0]["raw"] == rows[1]["raw"] else "split"
    net = "withhold"
    if raw == "split":
        net = "split"
    elif any(r["problem"] == "disqualifying" for r in rows):
        net = "reject_preference"
    elif not any(r["problem"] for r in rows):
        if raw == "equal":
            net = "tie"
        elif raw in ("candidate", "other") and common:
            net = raw
    # A scene claim needs two independently cited shared changes in separated paragraphs.
    scene = False
    if net in ("candidate", "other") and all(
        r["scope"] == "scene" and len(r["claims"]) == 2 for r in rows
    ):
        ids = {i: x[: changes[i].old[0]].count("\n\n") for i in common}
        for i in common:
            for k in common:
                if abs(ids[i] - ids[k]) >= 2 and all(
                    all(len({moves.get(a, a) for a in g} & {i, k}) == 1 for g in v["claims"])
                    for v in rows
                ):
                    scene = True
    return dict(
        binding=digest([context, x, y]),
        raw=raw,
        net=net,
        votes=rows,
        qualified=net == "candidate",
        scope="scene" if scene else "line" if net in ("candidate", "other") else "unclear",
        shared=sorted(common),
        release=False,
    )
