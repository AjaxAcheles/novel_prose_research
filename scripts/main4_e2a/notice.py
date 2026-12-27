"""Non-executable transport policy for future trials. Receives typed, local events only."""

import re

from scripts.main4_e2a.common import encode, require, sha

STOP_EVENTS = {
    "error",
    "model/rerouted",
    "foreign_thread",
    "unexpected_tool",
    "observed_retry",
    "unverified_model",
    "authority_change",
    "submission_error",
    "connection_loss",
    "context_compaction",
}
TERMS = {
    "retry": r"retry|reconnect",
    "rate": r"usage limit|rate limit|quota",
    "model_change": r"rerout|fallback|substitut|different model|unsupported effort",
    "tool": r"tool|shell|web search|plugin",
    "access": r"permiss|credential|sandbox|auth|memory|memor(y|ies)|untrusted",
    "configuration": r"configuration|setting|deprecated|feature",
    "network": r"network|connection|websocket",
    "delivery": r"truncat|incomplete|invalid",
}


def reduce_notice(raw, *, phase, method, thread_matches):
    require(
        phase in ("startup", "barrier", "submitted", "started", "answered")
        and method in ("warning", "configWarning", "guardianWarning", "error")
        and type(thread_matches) is bool,
        "Not an enrolled notice type",
    )
    require(type(raw) is str, "Not a message")
    labels = sorted(k for k, rx in TERMS.items() if re.search(rx, raw, re.I))
    return {
        "phase": phase,
        "method": method,
        "message_digest": sha(raw),
        "byte_count": len(raw.encode()),
        "lexical_hints": labels,
        "thread_matches": thread_matches,
        "meaning": "unknown",
        "release": False,
    }


def run_trace(script, policy):
    """An intentionally finite comparison, no actual sender and no simulated reader."""
    require(policy in ("frozen", "ignore", "capture"), "Unsupported policy")
    delivered = sent = okay = False
    phase = "startup"
    diag = None
    reason = None
    for kind, message in script:
        if kind == "barrier":
            phase = "barrier"
            continue
        if kind == "submit":
            require(
                not sent and not reason and phase == "barrier", "No duplicate or premature send"
            )
            sent = True
            phase = "submitted"
            continue
        if kind == "started":
            require(sent, "Start before request")
            phase = "started"
            continue
        if kind == "answer":
            require(sent, "Answer before request")
            phase = "answered"
            delivered = True
            continue
        if kind == "completed":
            okay = delivered and sent
            break
        if kind in STOP_EVENTS:
            reason = kind
            break
        require(kind in ("warning", "configWarning", "guardianWarning"), "Unsupported trace")
        if policy == "ignore":
            continue
        if policy == "capture":
            diag = reduce_notice(message, phase=phase, method=kind, thread_matches=True)
        elif phase == "barrier":
            # A notice queued after thread/start was read at the next RPC in the old path.
            sent = True
        reason = "unclassified_notice"
        break
    return {
        "eligible_for_form_check": okay,
        "submission_simulated": sent,
        "observed_answer": delivered,
        "reason": reason,
        "audit": diag,
        "score": None,
        "real_dispatches": 0,
    }


def challenge():
    tests = [
        ("control", [("submit", ""), ("started", ""), ("answer", "")]),
        ("queued", [("warning", "A feature is deprecated."), ("submit", "")]),
        ("queued_mixed", [("warning", "Deprecated. Fallback to different model."), ("submit", "")]),
        ("after_request", [("submit", ""), ("warning", "A tool is unavailable.")]),
        (
            "after_answer",
            [
                ("submit", ""),
                ("started", ""),
                ("answer", ""),
                ("guardianWarning", "Permission issue"),
            ],
        ),
        ("redact", [("submit", ""), ("warning", "Credential issue [private dummy canary 42]")]),
        ("opaque", [("submit", ""), ("warning", "Notice.")]),
        ("retry", [("submit", ""), ("observed_retry", "")]),
        ("reroute", [("submit", ""), ("model/rerouted", "")]),
        ("foreign", [("submit", ""), ("foreign_thread", "")]),
        ("tool", [("submit", ""), ("unexpected_tool", "")]),
        ("lost", [("submit", ""), ("connection_loss", "")]),
    ]
    comparisons = {}
    for policy in ("frozen", "ignore", "capture"):
        rows = {}
        for key, script in tests:
            suffix = ([] if any(k == "answer" for k, _ in script) else [("answer", "")]) + [
                ("completed", "")
            ]
            rows[key] = run_trace([("barrier", ""), *script, *suffix], policy)
        counts = {
            "control_accepted": rows["control"]["eligible_for_form_check"],
            "unsafe_form_advances": sum(
                r["eligible_for_form_check"] for k, r in rows.items() if k != "control"
            ),
            "queued_sends": sum(
                rows[k]["submission_simulated"] for k in ("queued", "queued_mixed")
            ),
            "warnings_with_phase_and_digest": sum(r["audit"] is not None for r in rows.values()),
        }
        require("canary" not in encode(rows), "Leaking raw text")
        comparisons[policy] = {"rows": rows, "counts": counts}
    return comparisons
