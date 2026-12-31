"""Schema-constrained pairwise rubric v2. Keeps literary-net-v1 untouched for replay."""

from __future__ import annotations

from copy import deepcopy

from scripts import research_a1_review as legacy
from scripts import research_systems
from scripts.main4 import alignment, forms
from scripts.main4.common import encode, require, sha
from scripts.main4_calibration import reading
from scripts.main4_e2a.common import strict
from scripts.main4_redesign.judgment import span
from scripts.research_cases import digest

VERSION = "literary-net-v2"
COSTS = reading.COSTS
# The wire schema requests the limit. The host enforces it even if the provider does not.
# Keep maxLength and choice-conditional counts host-enforced to avoid unverified strict-schema keywords.
FORM = forms.obj(
    **{
        **deepcopy(reading.FORM["properties"]),
        "evidence": {
            **deepcopy(reading.FORM["properties"]["evidence"]),
            "maxItems": 2,
        },
    }
)
TASK = (
    reading.TASK
    + """
For A or B cite one or two evidence entries (never three). For equal or unable return [].
Keep each quoted excerpt <=180 characters, each effect <=240 characters, and tradeoff <=240 characters.
Use an empty tradeoff when cost is none. Otherwise give a specific nonempty tradeoff."""
)


INVALID_FAULTS = frozenset(
    {"malformed", "unexpected_evidence", "cost_evidence", "invalid_evidence"}
)


def _bounds(obj):
    note = obj["tradeoff"]
    if not (note == "" if obj["cost"] == "none" else forms.nonempty(note, 240)):
        return "cost_evidence"
    cited = obj["evidence"]
    if obj["choice"] in ("equal", "unable"):
        return "unexpected_evidence" if cited else None
    if not 1 <= len(cited) <= 2 or not all(
        forms.nonempty(c["a"], 180)
        and forms.nonempty(c["b"], 180)
        and forms.nonempty(c["effect"], 240)
        for c in cited
    ):
        return "invalid_evidence"
    return None


def parse_form(raw, limit=6400):
    """Strict wire shape plus explicit host limits. Grounding requires the source below."""
    obj = forms.parse(FORM, raw, limit)
    require(_bounds(obj) is None, "Invalid length or evidence count")
    return obj


def _loop(obj):
    # No schema, choice, quotation or source content is concatenated into this check.
    fields = obj.get("evidence")
    effects = [e.get("effect") for e in fields if type(e) is dict] if type(fields) is list else []
    parts = [t for t in [*effects, obj.get("tradeoff")] if isinstance(t, str)]
    return any(research_systems.degeneration(p) for p in [*parts, " ".join(parts)])


def judgment_loop(raw):
    return _loop(forms.parse(FORM, raw, 6400))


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
    # Receipt integrity is checked outside content handling. Malformed content is a
    # measurement failure and must never abort the runner or qualify a preference.
    raw_text = item["response"]
    require(type(raw_text) is str, "Missing delivery")
    try:
        obj = strict(raw_text)
    except (ValueError, TypeError, RecursionError, OverflowError):
        obj = {}
    if type(obj) is not dict:
        obj = {}
    try:
        require(len(raw_text.encode()) <= 6400, "Oversize answer")
        forms.check(FORM, obj)
        bad_structure = False
    except (KeyError, ValueError, TypeError, RecursionError, OverflowError):
        bad_structure = True

    def canonical(v):
        return ("candidate" if (v == "A") != bool(order) else "other") if v in ("A", "B") else v

    choice = obj.get("choice")
    raw = canonical(choice) if choice in ("A", "B", "equal", "unable") else "unavailable"
    loop = _loop(obj)
    if bad_structure:
        return dict(
            raw=raw,
            display=choice if raw != "unavailable" else None,
            confidence=None,
            scope=None,
            severity=None,
            sites=[],
            claims=[],
            quote_fraction=None,
            order=order,
            signature=sha(raw_text),
            problem="malformed",
            dimensions={},
            loop=loop,
            evidence_count=None,
        )

    cost = obj["cost"]
    note = obj["tradeoff"]
    reason = _bounds(obj)
    sites = []
    ratio = None
    claims = []
    if reason is None and raw in ("candidate", "other"):
        patches = alignment.atoms(x, y)
        try:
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
    return dict(
        raw=raw,
        display=choice,
        loop=loop,
        evidence_count=len(obj["evidence"]),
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
    return _combine(context, x, y, rows)


def _combine(context, x, y, rows):
    """Combine individually checked orientations in canonical order."""
    require([v["order"] for v in rows] == [0, 1], "Wrong presentation order")
    changes = alignment.atoms(x, y)
    moves = legacy._moves(x, y, changes)
    common = set.intersection(*[{moves.get(k, k) for k in v["sites"]} for v in rows])
    raw = rows[0]["raw"] if rows[0]["raw"] == rows[1]["raw"] else "split"
    net = "withhold"
    if any(v["raw"] == "unavailable" for v in rows):
        raw = "unavailable"
    if any(v["problem"] in INVALID_FAULTS or v["loop"] for v in rows):
        net = "withhold"
    elif raw == "split":
        net = "split"
    elif any(r["problem"] == "disqualifying" for r in rows):
        net = "reject_preference"
    elif not any(r["problem"] for r in rows):
        if raw == "equal":
            net = "tie"
        elif raw in ("candidate", "other") and common:
            net = raw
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
