"""Substantive source review by the authorized parent. No provider, preference, or automatic endorsement."""

from scripts.main4 import forms
from scripts.main4_e2a import writing
from scripts.main4_e2a import writing_outcome as assessment
from scripts.main4_redesign import judgment as j
from scripts.main4_w1.registry import ORDER, digest, encode, require, sha

PARENT = "W1 supervising Astra AI · source only · prior exposure"
POSITIVE = {"preserved", "rephrased", "elsewhere", "duplicate", "moved_verified"}
NEGATIVE = {
    "implicit",
    "lost",
    "texture",
    "wrong_holder",
    "invention",
    "contradiction",
    "hardened",
    "reveal",
    "changed_scope",
    "unresolved",
}


def source(w):
    return assessment.prepare(w, {})[0]


def baseline(w):
    return writing.render(w, "C", writing.rehearsal_wire(w, "C"))["body"]


def pack(w, text, review):
    """Require actual reviewer-supplied evidence. Spans are checked on both complete texts."""
    require(
        set(review) == {"bind", "claims", "other", "comment"}
        and review["bind"] == sha(text)
        and type(review["claims"]) is list
        and review["other"] in ("none", "harm", "unsure", "input_conflict")
        and forms.nonempty(review["comment"], 260),
        "Bad binding or missing review",
    )
    s = source(w)
    if text == s.draft:
        require(not review["claims"] and review["other"] == "none", "False KEEP")
        return None, {"status": "identity", "states": {}, "use": []}
    require(len(review["claims"]) == len(s.duties), "Missing obligations")
    packet = j.checks(s, text)
    rows = []
    for duty, claim in zip(s.duties, review["claims"], strict=True):
        require(
            type(claim) is list and len(claim) == 4, "Expected claim, preimage, survivor, reason"
        )
        status, old, new, cause = claim
        require(
            status in POSITIVE | NEGATIVE
            and forms.nonempty(cause, 260)
            and j.span(s.draft, old, 220)
            and j.span(text, new, 220),
            "Missing or ambiguous evidence",
        )
        rows.append(
            dict(item=duty.item, state=status, source_quote=old, new_quote=new, account=cause)
        )
    raw = encode(
        dict(
            ticket=forms.projected(packet)["ticket"],
            observations=rows,
            other_risk=review["other"],
            other_account=review["comment"],
        )
    )
    # This is a record of this parent review. No aspiration to independent truth.
    stamp = j.Attestation(
        j.token(packet, raw),
        PARENT,
        "supported",
        facts=tuple((v["item"], v["state"]) for v in rows),
        scope_verified=True,
    )
    decision = j.inspect(s, text, raw, stamp, "polish", {})
    return (j.token(packet), (raw, stamp)), decision


def capture(reg, n, reply):
    w = reg.works[ORDER[n - 1][0]]
    try:
        result = reg.render(n, reply)
    except (TypeError, ValueError, UnicodeError, RecursionError, KeyError) as e:
        reason = str(e)
        allow = {
            "Stale role ticket",
            "Invalid address",
            "Invalid replacement",
            "Malformed KEEP",
            "Address out of scope",
            "Empty or padded paragraph",
            "Echo",
            "Protected words, quote or join changed",
            "Non-reversible edit",
            "Oversized response",
            "Duplicate JSON key",
            "Unexpected fields",
        }
        return {"ok": False, "category": reason if reason in allow else "Invalid form"}
    text = result["body"]
    loc = result["position"]
    return {
        "ok": True,
        "proposal": sha(text),
        "action": result["action"],
        "position": loc,
        "landed_on_focus": result["hit"],
        "words_delta": len(text.split()) - len(w.draft.split()),
        "undo": result["undo"],
        "raw_bytes": len(reply.encode()),
        "lock": w.intent["lock"],
        "review_needed": text != w.draft,
    }


def review_role(reg, n, raw, body):
    require(
        set(body) == {"position", "receipt", "evidence"} and body["position"] == n,
        "Wrong review position",
    )
    w = reg.works[ORDER[n - 1][0]]
    rendered = reg.render(n, raw)
    _, decision = pack(w, rendered["body"], body["evidence"])
    return decision


def reference(reg):
    from scripts.main4_w1.registry import read

    marks = read("review/references.json")
    require(set(marks) == set(reg.works), "All references required")
    out = {}
    for key, w in reg.works.items():
        entry, code = pack(w, baseline(w), marks[key])
        require(code["status"] in ("identity", "review_pass"), "Unresolved reference")
        out[key] = {
            "binding": digest(marks[key]),
            "review": code,
            "source": sha(w.draft),
            "outcome": sha(baseline(w)),
        }
    return out
