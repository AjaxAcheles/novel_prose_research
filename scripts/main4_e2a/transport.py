"""Single-turn session only. The caller holds an exclusive, precharged reservation."""

import re
import time
from collections import Counter

from scripts import candidate_isolation as iso
from scripts.main4_e2a import route
from scripts.main4_e2a.common import require, sha, stamp


def user_turn(tid, packet):
    return {
        "threadId": tid,
        "model": route.MODEL,
        "effort": route.EFFORT,
        "input": [{"type": "text", "text": packet["prompt"], "text_elements": []}],
        "outputSchema": packet["schema"],
        "environments": [],
    }


ALLOWED = {"userMessage", "reasoning", "agentMessage"}
MODEL_EVENTS = {
    "turn/started",
    "turn/completed",
    "item/started",
    "item/completed",
    "thread/tokenUsage/updated",
}
BANNED = {
    "thread/environment/connected",
    "thread/compacted",
    "thread/reverted",
    "model/rerouted",
    "thread/closed",
    "modelProvider/authRecoveryStarted",
    "modelProvider/authRecoveryCompleted",
    "turn/diff/updated",
    "turn/plan/updated",
    "thread/attachment/updated",
    "thread/goal/updated",
    "thread/sample/textDelta",
    "warning",
    "guardianWarning",
    "configWarning",
}


def verify_items(text, prompt):
    require(
        type(text) is list
        and len(text) == 1
        and set(text[0]) <= {"type", "text", "text_elements"}
        and text[0]["type"] == "text"
        and text[0]["text"] == prompt
        and not text[0].get("text_elements"),
        "Changed user input",
    )


class Trace:
    def __init__(self, tid, packet):
        self.tid = tid
        self.packet = packet
        self.turn = None
        self.items = {}
        self.events = []
        self.usage = None
        self.done = False
        self.seen_start = False
        self.end_time = None

    def restrict_id(self, value):
        require(
            type(value) is str and value and (self.turn is None or value == self.turn),
            "Unexpected extra turn",
        )
        self.turn = value

    def item(self, message, completed):
        kind = message["type"]
        if kind not in ALLOWED:
            raise route.Failure("tool_or_extra_item")
        if kind == "userMessage":
            verify_items(message["content"], self.packet["prompt"])
        if kind == "agentMessage":
            require(
                not message.get("memoryCitation")
                and not message.get("questions")
                and not message.get("fileEnvironment"),
                "Nonisolated response",
            )
        if not completed:
            return
        code = message["id"]
        # Keep no reasoning, message metadata, ancillary payload or unfiltered CLI event.
        row = {"item": kind, "id_hash": sha(code)}
        if kind == "userMessage":
            row["binding"] = sha(self.packet["prompt"])
        if kind == "agentMessage":
            val = message["text"]
            if type(val) is not str or len(val) > 64000 or iso.redact(val) != val:
                raise route.Failure("unsafe_response")
            row["text"] = val
        if code in self.items:
            require(self.items[code] == row, "Conflicting completion")
        self.items[code] = row

    def update(self, method, p):
        if "threadId" in p:
            require(p["threadId"] == self.tid, "Cross-thread event")
        if method == "error" or method in BANNED:
            if method == "error" and p.get("willRetry"):
                raise route.Failure("attempted_retry")
            if method == "error":
                text = str(p.get("error", {}))
                if re.search(r"rate.limit|usage.limit|quota|\b429\b", text, re.I):
                    raise route.Failure("quota")
            raise route.Failure("event_" + method.replace("/", "_"))
        if method == "thread/started":
            require(route.validated_thread(p["thread"]) == self.tid, "Foreign session")
        if method == "thread/settings/updated":
            x = p["threadSettings"]
            require(
                x.get("model", route.MODEL) == route.MODEL
                and x.get("effort", route.EFFORT) == route.EFFORT
                and x.get("modelProvider", "openai") == "openai",
                "Role switched",
            )
        if method.startswith("item/") and method not in {
            "item/started",
            "item/completed",
            "item/agentMessage/delta",
            "item/reasoning/textDelta",
            "item/reasoning/summaryPartAdded",
            "item/reasoning/summaryTextDelta",
        }:
            raise route.Failure("unexpected_item_event")
        if method not in MODEL_EVENTS:
            return
        self.events.append(method)
        require(not self.done and p["threadId"] == self.tid, "Foreign or duplicate delivery")
        if "turnId" in p and p["turnId"]:
            self.restrict_id(p["turnId"])
        if method in ("turn/started", "turn/completed"):
            t = p["turn"]
            self.restrict_id(t["id"])
            if method == "turn/started":
                require(not self.seen_start, "Multiple starts")
                self.seen_start = True
            else:
                if t.get("error") or t["status"] != "completed":
                    if re.search("quota|rate.limit|usage.limit", str(t.get("error")), re.I):
                        raise route.Failure("quota")
                    raise route.Failure("turn_failed")
                for item in t["items"]:
                    self.item(item, True)
                self.done = True
                self.end_time = stamp()
        elif method in ("item/started", "item/completed"):
            self.item(p["item"], method == "item/completed")
        elif method == "thread/tokenUsage/updated":
            t = p["tokenUsage"]
            used = t["total"]
            require(
                all(type(val) is int and val >= 0 for val in used.values()), "Invalid usage record"
            )
            self.usage = {
                "window": t.get("modelContextWindow"),
                "usage": {
                    k: used[k]
                    for k in (
                        "inputTokens",
                        "outputTokens",
                        "reasoningOutputTokens",
                        "totalTokens",
                        "cachedInputTokens",
                    )
                    if k in used
                },
            }

    def result(self):
        require(self.done and self.seen_start and self.turn, "Incomplete delivery")
        amounts = Counter(v["item"] for v in self.items.values())
        require(
            amounts["agentMessage"] == amounts["userMessage"] == 1, "Unexpected number of messages"
        )
        answer = next(x["text"] for x in self.items.values() if x["item"] == "agentMessage")
        require(answer.strip(), "Empty response")
        if self.usage and self.usage["window"] is not None:
            require(self.usage["window"] >= 158786, "Reduced context")
        return {
            "raw": answer,
            "response_digest": sha(answer),
            "turn_hash": sha(self.turn),
            "completed_at": self.end_time,
            "kinds": dict(amounts),
            "usage": self.usage,
            "item_summary": [
                {k: v for k, v in item.items() if k != "text"} for item in self.items.values()
            ],
            "events": dict(Counter(self.events)),
        }


def send_once(log, receipt):
    """One approved turn only. The caller settles success and every failure identically."""
    from scripts.main4_e2a import book
    from scripts.main4_e2a.common import HERE, read, write

    n, reg, lock, previous, stopped = log.n, log.reg, log.policy["routing"], log.used, log.stopped
    require(
        log.root == HERE
        and log.phase == "launched"
        and log.head == receipt
        and read(f"state/issued/{n:02}.json") == {"position": n, "launch": receipt}
        and book.verified(reg) == log.policy
        and book.Journal(HERE, reg, log.policy).load().head == receipt
        and not stopped(),
        "A precharged launch is mandatory",
    )
    write(f"state/claims/{n:02}.json", {"position": n, "launch": receipt, "claimed_at": stamp()})
    packet = reg.fetch(n)
    request = reg.request(n)
    proof = {"time": stamp(), "rpc_submissions": 0}
    started = time.monotonic()
    try:
        require(route.route_signature() == lock and not stopped(), "Prelaunch mismatch")
        with route.startup(connected=True, seconds=lock["timeout_seconds"]) as session:
            tid, context = route.begin(session)
            proof["session"] = context
            require(context["thread_hash"] not in previous, "Reused session")
            observer = Trace(tid, packet)
            session.on_event = observer.update
            turn = user_turn(tid, packet)
            require(request == reg.request(n) and not stopped(), "Late change or STOP")
            proof["input_echo_expected"] = request["prompt"]
            proof["submitted_at"] = stamp()
            proof["rpc_submissions"] = 1
            result = session.ask("turn/start", turn)
            observer.restrict_id(result["turn"]["id"])
            while not observer.done:
                if stopped():
                    raise route.Failure("operator_stop")
                session.event(session.receive())
            proof["delivery"] = observer.result()
            proof["status"] = "received"
    except route.Failure as exc:
        reason = str(exc)
        proof["status"] = reason if re.fullmatch("[a-zA-Z0-9_/-]{1,110}", reason) else "rpc_failure"
    except (KeyboardInterrupt, SystemExit):
        proof["status"] = "operator_stop"
    except Exception as exc:
        proof["status"] = "transport_failed_" + type(exc).__name__
    proof["wall"] = time.monotonic() - started
    proof["end"] = stamp()
    return proof
