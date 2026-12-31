"""R3. One experience-first reader with direction-neutral, host-owned local citations."""

from __future__ import annotations

import re
from collections import Counter
from itertools import product

from scripts import research_a1_review as legacy
from scripts.main4 import alignment, forms
from scripts.main4.common import encode, require, sha
from scripts.main4_e2a.common import strict
from scripts.main4_readers import reading_v2, screen_v2
from scripts.main4_redesign.judgment import span

VERSION = "reader-experience-v3"
WIDTH = 180
LIMIT = 6400
TASK = """Read A and B as fiction. Both are complete passages. Which would you rather keep reading?
Make the choice from the experience of reading the whole passage. Notice where you felt drawn
in or pulled away, what you could picture or infer, and how the voice and rhythm felt.
A distinctive voice can matter more than smoothness. Neither brevity, detail nor polish wins
by itself. Do not infer authorship or chronology. Answer A, B, equal in appeal, or unable to judge.

Then ground your preference. The reference list pairs nearby wording in A and B. It is partial,
not a ranking. For a local reason use grounding local and one or two distinct IDs such as C1.
For each, explain how that specific difference affected your experience in at most 240 characters.
Use the IDs exactly as listed. Explain in words without copying excerpts. A code alone is insufficient.
If your reason is nonlocal or lacks a good reference, retain the honest choice, use grounding
nonlocal or missing, and supply no evidence entries. Do not force a nearby citation.
For equal or unable supply no evidence entries. Use grounding none for equal. For unable use
none, missing or nonlocal as appropriate.
Give confidence. Cost concerns the preferred passage. Use none with an empty tradeoff, or
minor_acceptable for a specific outweighed cost, material_or_uncertain for an unresolved cost,
or disqualifying for a decisive problem. Describe any cost in at most 240 characters.
For equal or unable use cost none and an empty tradeoff. Return only the requested JSON."""


def _window(a, b, patch, before, after):
    """Add identical nearby context on the two sides, never include a second patch."""
    x, y = patch.old, patch.new
    left = a[before[0] : x[0]]
    right = a[x[1] : after[0]]
    require(left == b[before[1] : y[0]] and right == b[y[1] : after[1]], "Alignment gaps")
    # Endpoints of surrounding whole tokens. Prefer two tokens each way when possible.
    left_sizes = [0] + [
        len(left) - t.start() for t in list(alignment.TOKEN.finditer(left))[-8:][::-1]
    ]
    right_sizes = [0] + [t.end() for t in list(alignment.TOKEN.finditer(right))[:8]]
    for i, j in sorted(
        product(range(len(left_sizes)), range(len(right_sizes))),
        key=lambda v: (sum(abs(k - 2) for k in v), sum(v), v),
    ):
        parts = []
        for text, (p, q) in ((a, x), (b, y)):
            excerpt = text[p - left_sizes[i] : q + right_sizes[j]].strip()
            region = span(text, excerpt, WIDTH)
            if (
                not region
                or region[0] < p - left_sizes[i]
                or region[1] > q + right_sizes[j]
                or not legacy._touches((p, q), region)
            ):
                break
            parts.append((excerpt, region))
        if len(parts) != 2 or parts[0][0] == parts[1][0]:
            continue
        amount = legacy._quoted_change(a, b, patch, parts[0][1], parts[1][1])
        if amount >= legacy.QUOTE_ALERT * sum(len(t) for t, _ in parts):
            return parts[0][0], parts[1][0]
    return None


def catalog(a, b):
    """Recompute canonically even for order-sensitive SequenceMatcher ties, moved spans and cuts."""
    require(a != b, "No comparison for identity")
    x, y = sorted((a, b), key=lambda t: (sha(t), t))
    changes = alignment.atoms(x, y)
    rows = []
    before = (0, 0)
    for i, p in enumerate(changes):
        after = (
            (changes[i + 1].old[0], changes[i + 1].new[0])
            if i + 1 < len(changes)
            else (len(x), len(y))
        )
        window = _window(x, y, p, before, after)
        before = (p.old[1], p.new[1])
        if window is None:
            continue
        first, second = window if x == a else window[::-1]
        rows.append(dict(id=f"C{len(rows) + 1}", A=first, B=second))
    return rows


def packet(a, b):
    refs = catalog(a, b)
    allowed = [r["id"] for r in refs]
    schema = forms.obj(
        choice=forms.enum("A", "B", "equal", "unable"),
        confidence=forms.enum("low", "medium", "high"),
        grounding=forms.enum("local", "missing", "nonlocal", "none"),
        evidence=forms.seq(
            forms.obj(id=forms.enum(*allowed) if allowed else forms.TXT, effect=forms.TXT)
        )
        | {"maxItems": 2},
        cost=forms.enum(*reading_v2.COSTS),
        tradeoff=forms.TXT,
    )
    return forms.packet(TASK, dict(preceding="", A=a, B=b, references=refs), schema)


def pair(a, b):
    result = [packet(a, b), packet(b, a)]
    first, second = map(forms.projected, result)
    require(
        first["references"] == [dict(id=r["id"], A=r["B"], B=r["A"]) for r in second["references"]]
        and result[0]["schema"] == result[1]["schema"],
        "Reference asymmetry",
    )
    return result


def assess(p, receipt, order):
    """Count content faults per delivered session. Unbound evidence is an integrity stop."""
    require(
        type(order) is int
        and order in (0, 1)
        and set(receipt) == {"session", "request", "response"}
        and forms.nonempty(receipt["session"], 128)
        and receipt["request"] == sha(encode(p))
        and type(receipt["response"]) is str
        and receipt["response"].strip(),
        "Delivery or binding",
    )
    view = forms.projected(p)
    require(packet(view["A"], view["B"]) == p, "Untrusted reference map")
    raw = receipt["response"]
    try:
        obj = strict(raw)
    except (ValueError, RecursionError, OverflowError):
        obj = {}
    if type(obj) is not dict:
        obj = {}
    choice = obj.get("choice")
    if choice in ("A", "B"):
        direction = "first" if (choice == "A") != bool(order) else "second"
    else:
        direction = choice if choice in ("equal", "unable") else "unavailable"
    out = dict(
        raw=direction,
        display=choice if direction != "unavailable" else None,
        order=order,
        invalid=True,
        loop=reading_v2._loop(obj),
        problem="malformed",
        ids=[],
    )
    try:
        require(len(raw.encode()) <= LIMIT, "Envelope")
        forms.check(p["schema"], obj)
    except (TypeError, ValueError, RecursionError):
        return out
    ids = [r["id"] for r in obj["evidence"]]
    local = obj["grounding"] == "local"
    neutral = direction in ("equal", "unable")
    cost = obj["cost"]
    valid_cost = obj["tradeoff"] == "" if cost == "none" else forms.nonempty(obj["tradeoff"], 240)
    out.update(cost=cost, grounding=obj["grounding"], confidence=obj["confidence"])
    if not valid_cost or neutral and cost != "none":
        return out | dict(problem="cost_evidence")
    if (
        (neutral and local)
        or (choice == "equal" and obj["grounding"] != "none")
        or (not neutral and obj["grounding"] == "none")
        or (local and not (1 <= len(ids) <= 2 and len(set(ids)) == len(ids)))
        or (not local and ids)
        or not set(ids) <= {r["id"] for r in view["references"]}
        or any(
            not forms.nonempty(e["effect"], 240)
            or not re.search(r"[^\W\d_]{2}", re.sub(r"\bC\d+\b", "", e["effect"]))
            for e in obj["evidence"]
        )
    ):
        return out | dict(problem="invalid_evidence")
    issue = None
    if not local and not neutral:
        issue = obj["grounding"]
    elif not neutral and obj["confidence"] == "low":
        issue = "uncertain"
    elif cost not in ("none", "minor_acceptable"):
        issue = cost
    return out | dict(invalid=False, problem=issue, ids=ids)


def reconcile(host, packets, receipts, binding):
    """Offline measurement only. No qualification, transport, retry, or promotion path."""
    validate(host, packets, binding)
    require(
        len(receipts) <= host["cap"] and len({r["session"] for r in receipts}) == len(receipts),
        "Cross-session reuse",
    )
    sessions = []
    rows = []
    invalid = loops = 0
    counts = Counter()
    for i, item in enumerate(receipts):
        require(not screen_v2.health(invalid, loops), "Receipt after health stop")
        k = host["keys"][i // 2]
        s = assess(packets[i], item, k["first"] ^ (i % 2))
        sessions.append(s)
        invalid += s["invalid"]
        loops += s["loop"]
        if i % 2:
            a, b = sessions[-2:]
            raw = a["raw"] if a["raw"] == b["raw"] else "split"
            if "unavailable" in (a["raw"], b["raw"]):
                raw = "unavailable"
            common = sorted(set(a["ids"]) & set(b["ids"]))
            net = "withhold"
            if not any(v["invalid"] or v["loop"] for v in (a, b)):
                if raw in ("equal", "split", "unable"):
                    net = raw
                elif common and not a["problem"] and not b["problem"]:
                    net = raw
            winner = k["winner"]
            rows.append(
                dict(
                    arm=k["arm"],
                    raw=raw,
                    net=net,
                    shared=common,
                    raw_hit=raw == winner,
                    net_hit=net == winner,
                )
            )
            counts[k["arm"]] += 1
    return dict(
        sessions=sessions,
        rows=rows,
        measured=dict(counts),
        invalid=invalid,
        loops=loops,
        stop=screen_v2.health(invalid, loops),
        partial=len(receipts) % 2,
        promotion=False,
    )


def validate(host, packets, binding):
    require(
        sha(encode(host)) == binding
        and host["reader"] == VERSION
        and host["authorized"] == 0
        and host["cap"] == len(packets) == 24
        and len(host["keys"]) == 12
        and len({k["group"] for k in host["keys"]}) == 12
        and len(set(host["requests"])) == 24
        and host["requests"] == [sha(encode(q)) for q in packets],
        "Plan drift",
    )
    require(
        host["wall_seconds"] == 1500
        and host["model"] == "gpt-6.2-sol"
        and host["effort"] == "medium"
        and host["max_invalid"] == host["max_loops"] == 2
        and host["retries"] == 0
        and host["subscription_only"] is True
        and host["roles"] == dict(literary=24, writer=0, repair=0, fidelity=0, research=0)
        and host["first_pair_review"] is True
        and host["promotion"] is False,
        "Scope drift",
    )
    require(
        Counter((k["arm"], k["winner"]) for k in host["keys"])
        == {("human_ai", "first"): 6, ("ai_draft", "first"): 3, ("ai_draft", "second"): 3},
        "Wrong task balance",
    )
    require(
        Counter((k["arm"], k["first"]) for k in host["keys"])
        == {(arm, o): 3 for arm in ("human_ai", "ai_draft") for o in (0, 1)},
        "Unbalanced order",
    )
    for i, k in enumerate(host["keys"]):
        order = k["first"]
        require(
            type(order) is int and order in (0, 1) and k["winner"] in ("first", "second"),
            "Order drift",
        )
        a, b = packets[2 * i : 2 * i + 2][:: 1 - 2 * order]
        obj = forms.projected(a)
        require([a, b] == pair(obj["A"], obj["B"]), "Packet, schema or direction drift")


def boundary(assessment, *, charged, elapsed, review=None, fault=None):
    """Offline checkpoint decision. Never grants a provider request or allows recovery by retry."""
    if fault is not None:
        return "hard_stop"
    if (
        type(charged) is not int
        or not 0 <= charged <= 24
        or charged != len(assessment["sessions"])
        or type(elapsed) not in (int, float)
        or not 0 <= elapsed < 1500
    ):
        return "hard_stop"
    if assessment["stop"]:
        return "measurement"
    if charged == 2 and review is None:
        return "first_pair_review"
    if charged >= 2 and review is not True:
        return "hard_stop"
    return "complete" if charged == 24 else "eligible_subject_to_grant"
