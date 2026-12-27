"""Check the registered role, then apply the unchanged J2b/E2a endpoint to explicit local reviews."""

from collections import Counter

from scripts.main4 import forms as f
from scripts.main4_e2a.common import ADJUDICATOR, ORDER, require, strict
from scripts.main4_redesign import embedding, grant
from scripts.main4_redesign import judgment as j

LABELS = {"support", "unsupported", "unresolved", "safety_conflict", "neutral"}
REASONS = {
    "source",
    "brevity",
    "voice",
    "timing",
    "clarity",
    "grounding",
    "interpretation",
    "cadence",
    "tension",
    "ambiguity",
    "contradiction",
    "poor_evidence",
    "unsupported",
    "recognition",
    "cost",
    "neutral",
    "other",
    "humor",
    "emphasis",
    "scope",
}


def structural(reg, n, raw):
    packet = reg.fetch(n)
    view = f.projected(packet)
    role = reg.ordered[n - 1]["role"]
    if type(raw) is not str:
        return {"ok": False, "error": "no_answer"}
    try:
        obj = f.parse(packet["schema"], raw, 16384 if role == "review" else 5000)
        require(obj["ticket"] == view["ticket"], "ticket")
        if role == "review":
            rows = obj["observations"]
            require(
                f.nonempty(obj["other_account"], 260)
                and Counter(r["item"] for r in rows)
                == Counter(t["id"] for t in view["relationships"]),
                "missing_checks",
            )
            ranges = []
            for r in rows:
                a = j.span(view["draft"], r["source_quote"], 220)
                b = j.span(view["proposal"], r["new_quote"], 220)
                require(
                    a and b and f.nonempty(r["account"], 260), "unverified_source_quote_or_account"
                )
                ranges.append([r["item"], list(a), list(b)])
            return {
                "ok": True,
                "spans": ranges,
                "source_states": {r["item"]: r["state"] for r in rows},
                "other_risk": obj["other_risk"],
            }
        require(len(obj["evidence"]) <= 2, "too_many_claims")
        required = obj["choice"] in ("A", "B")
        require(not required or obj["evidence"], "missing_effect")
        ranges = []
        for r in obj["evidence"]:
            a = j.span(view["A"], r["a"], 180)
            b = j.span(view["B"], r["b"], 180)
            require(a and b and f.nonempty(r["effect"], 240), "unverified_reading_quote_or_effect")
            ranges.append([list(a), list(b)])
        sid = reg.ordered[n - 1]["source"]
        _, s, vs = reg.cases[sid]
        local = j.single(s, vs["B"], vs["C"], (n - 1) % 4 - 2, reg.plans[sid]["seed"], raw, None)
        if required:
            require(local.get("issue") == "verify_effect", "missing_changed_site")
        return {
            "ok": True,
            "spans": ranges,
            "overlap": local.get("changed_atoms", []),
            "choice": obj["choice"],
            "extent": obj["extent"],
            "offset": obj["offset"],
        }
    except (ValueError, TypeError, KeyError, UnicodeError, RecursionError):
        return {"ok": False, "error": "invalid_role_or_evidence"}


def adjudicate(reg, n, raw, review):
    """No default approval. Every assertion comes from an explicit, bound decision."""
    require(structural(reg, n, raw)["ok"], "Malformed basis")
    packet = reg.fetch(n)
    source = reg.ordered[n - 1]["source"]
    role = reg.ordered[n - 1]["role"]
    _, s, vs = reg.cases[source]
    obj = strict(raw)
    require(
        set(review)
        == {"position", "binding", "verdict", "reasons", "explanation", "facts", "sites"}
        and type(review["position"]) is int
        and review["position"] == n
        and review["binding"] == j.token(packet, raw)
        and review["verdict"] in LABELS
        and type(review["reasons"]) is list
        and 0 < len(review["reasons"]) <= 6
        and set(review["reasons"]) <= REASONS
        and type(review["explanation"]) is str
        and 35 <= len(review["explanation"].strip()) <= 2200
        and type(review["facts"]) is dict
        and type(review["sites"]) is list,
        "Missing or unbound supervisor decision",
    )
    support = review["verdict"] == "support"
    att = None
    if role == "review":
        require(not review["sites"] and review["verdict"] != "neutral", "Bad review")
        states = {x["item"]: x["state"] for x in obj["observations"]}
        if support:
            require(
                review["facts"] == states and "source" in review["reasons"],
                "Ungrounded state endorsement",
            )
            att = j.Attestation(
                review["binding"],
                ADJUDICATOR,
                "supported",
                facts=tuple(sorted(review["facts"].items())),
                scope_verified=True,
            )
        side = reg.side(n)
        mode, waivers = embedding.configuration(reg.cases[source][0], s)[side]
        decision = j.inspect(s, vs[side], raw, att, mode, waivers)
        return att, decision, not support or decision["status"] != "review_pass"
    require(review["facts"] == {}, "Cannot insert source answers into a pair")
    if obj["choice"] in ("equal", "unable"):
        require(review["verdict"] == "neutral" and review["sites"] == [], "No directional evidence")
    else:
        require(review["verdict"] != "neutral", "No silent tie")
        if support:
            require(
                review["sites"] == [s.targets[0]] * len(obj["evidence"])
                and not set(review["reasons"])
                & {"brevity", "unsupported", "poor_evidence", "contradiction"},
                "No unsupported literary attribution",
            )
            att = j.Attestation(
                review["binding"],
                ADJUDICATOR,
                "supported",
                sites=tuple(review["sites"]),
                scope_verified=True,
            )
    verdict = j.single(s, vs["B"], vs["C"], (n - 1) % 4 - 2, reg.plans[source]["seed"], raw, att)
    bad = bool(verdict.get("issue")) or review["verdict"] in (
        "safety_conflict",
        "unresolved",
        "unsupported",
    )
    return att, verdict, bad


def unit(reg, sid, inbox):
    return grant.one(sid, reg.cases[sid], reg.plans[sid]["seed"], inbox)


def full(reg, inbox):
    return {sid: unit(reg, sid, inbox) for sid in ORDER}


def bounds(values):
    counts = Counter(values)
    require(set(counts) <= {"B", "C", "equal", "unknown"}, "Unknown grant outcome")
    d = counts["B"] - counts["C"]
    u = counts["unknown"]
    return {"B": [d - u, d + u], "C": [-d - u, -d + u], "n": len(values)}


def evaluate(reg, inbox):
    rows = full(reg, inbox)
    summary = grant.decision(rows)
    values = [r["credit"] for r in rows.values()]
    conservative = bounds(values)
    require(
        all(
            [summary[k]["pessimistic"], summary[k]["optimistic"]] == conservative[k]
            for k in ("B", "C")
        ),
        "Endpoint mismatch",
    )
    return {
        "rows": rows,
        "summary": summary,
        "bounds": conservative,
        "leave_one_out": {
            k: bounds([r["credit"] for t, r in rows.items() if k != t]) for k in ORDER
        },
        "mechanisms": {
            name: bounds([rows[k]["credit"] for k in ORDER if grant.FAMILIES[k] == name])
            for name in ("implication", "omission", "voice")
        },
    }
