"""Spend-before-turn, single-writer append-only campaign log. Every prefix is verifiable."""

from dataclasses import dataclass, field

from scripts.main4_e2a import measure, route
from scripts.main4_e2a.common import (
    ADJUDICATOR,
    CAP,
    CODE,
    HERE,
    HEX,
    MANIFEST,
    ORDER,
    STUDY,
    digest,
    encode,
    file_pins,
    historical,
    local,
    read,
    require,
    sha,
    stamp,
    write,
)
from scripts.main4_redesign import grant

ROUTE = (route.MODEL, route.EFFORT)
NAMES = ("__init__.py", "common.py", "book.py", "measure.py", "route.py", "transport.py", "live.py")
PROTOCOLS = (
    "protocols/01-scope.md",
    "protocols/02-adjudication.md",
    "protocols/03-source-review.md",
    "protocols/04-transport.md",
    "state/initial.sha256",
    "state/scorer.sha256",
    "state/capacity.json",
    "state/preflight.json",
)


def contract(reg, lock):
    return {
        "campaign": STUDY,
        "manifest": MANIFEST,
        "version": "P2-embedded.2",
        "cap": CAP,
        "retry": 0,
        "subscription_only": True,
        "additional_writer_calls": 0,
        "additional_verifier_calls": 0,
        "adjudicator": ADJUDICATOR,
        "promote": False,
        "training": False,
        "order": list(ORDER),
        "routing": lock,
        "ordinary": historical(),
        "implementation": file_pins(NAMES, CODE),
        "policy": file_pins(PROTOCOLS, HERE),
        "requests": [reg.request(i) for i in range(1, CAP + 1)],
    }


def verified(reg):
    act = read("state/contract.json")
    require(
        digest(act) == local(HERE, "state/contract.id").read_text().strip(), "Wrong ledger root"
    )
    lock = act["routing"]
    require(
        (lock["model"], lock["effort"]) == ROUTE
        and lock["automatic_retries"] == 0
        and act == contract(reg, lock),
        "Authorization or implementation drift",
    )
    return act


def validation(reg, n, proof, used):
    """Only a complete single delivery can proceed to the manual review boundary."""
    require(
        type(proof.get("rpc_submissions")) is int
        and proof["rpc_submissions"] in (0, 1)
        and type(proof["wall"]) in (int, float)
        and proof["wall"] >= 0
        and proof["end"] >= proof["time"]
        and type(proof["status"]) is str,
        "Bad attempt receipt",
    )
    answer = proof.get("delivery")
    if proof["status"] != "received":
        require(not answer and proof["status"] != "", "Unbound answer")
        return {"ok": False, "error": proof["status"]}
    require(
        proof["rpc_submissions"] == 1
        and proof["input_echo_expected"] == reg.request(n)["prompt"]
        and proof["time"] <= proof["submitted_at"] <= answer["completed_at"] <= proof["end"],
        "Incomplete charge",
    )
    ctx = proof["session"]
    expect = {
        "model": ROUTE[0],
        "model_provider": "openai",
        "forced_login_method": "chatgpt",
        "model_reasoning_effort": ROUTE[1],
        "approval_policy": "never",
        "web_search": "disabled",
        "default_permissions": route.PROFILE,
    }
    require(
        ctx["version"] == route.VERSION
        and (ctx["model"], ctx["effort"]) == ROUTE == (ctx["thread_model"], ctx["thread_effort"])
        and ctx["effective"] == expect
        and ctx["isolated_dynamic_only"] is ctx["ephemeral"] is ctx["catalog_medium"] is True
        and ctx["turns_before"] == 0
        and ctx["environments"] == ctx["dynamic_tools"] == ctx["instruction_sources"] == []
        and ctx["network_for_tools"] is ctx["provider_fallback"] is False
        and ctx["sandbox"]["networkAccess"] is False
        and ctx["disabled"] == list(route.DISABLE)
        and ctx["quota_available"]
        and all(v is True for v in ctx["quota_available"].values()),
        "Route or isolation proof",
    )
    require(
        HEX.fullmatch(ctx["thread_hash"])
        and HEX.fullmatch(answer["turn_hash"])
        and not used & {ctx["thread_hash"], answer["turn_hash"]},
        "Repeated session or turn",
    )
    msg = answer["item_summary"]
    require(
        answer["response_digest"] == sha(answer["raw"])
        and answer["events"]["turn/started"] == answer["events"]["turn/completed"] == 1
        and [x.get("binding") for x in msg if x["item"] == "userMessage"]
        == [reg.request(n)["prompt"]]
        and sum(x["item"] == "agentMessage" for x in msg) == 1
        and all(x["item"] in ("agentMessage", "reasoning", "userMessage") for x in msg),
        "Wrong final message, input or tool use",
    )
    return measure.structural(reg, n, answer["raw"])


@dataclass
class Journal:
    root: object
    reg: object
    policy: dict
    events: list = field(default_factory=list)
    receipts: dict = field(default_factory=dict)
    reviews: dict = field(default_factory=dict)
    used: set = field(default_factory=set)
    inbox: dict = field(default_factory=dict)
    units: list = field(default_factory=list)
    phase: str = "ready"
    n: int = 0
    termination: str | None = None

    @property
    def head(self):
        return self.events[-1]["id"] if self.events else digest(self.policy)

    def load(self):
        folder = local(self.root, "state/log")
        require(not self.events, "Already loaded")
        if folder.exists():
            names = sorted(f.name for f in folder.iterdir())
            require(len(names) <= 4 * CAP + 1, "Oversized log")
            for index, name in enumerate(names, 1):
                require(name == f"{index:03}.json", "Missing or partial event")
                self.accept(read("state/log/" + name, self.root))
        return self

    def append(self, kind, payload):
        data = {
            "seq": len(self.events) + 1,
            "parent": self.head,
            "kind": kind,
            "at": stamp(),
            "payload": payload,
        }
        event = data | {"id": digest(data)}
        self.accept(event)
        write(f"state/log/{data['seq']:03}.json", event, base=self.root)
        return event["id"]

    def accept(self, event):
        require(
            set(event) == {"id", "parent", "kind", "at", "payload", "seq"}
            and event["seq"] == len(self.events) + 1
            and event["parent"] == self.head
            and event["id"] == digest({k: v for k, v in event.items() if k != "id"})
            and self.phase != "closed"
            and (not self.events or self.events[-1]["at"] <= event["at"]),
            "Changed chain",
        )
        x = event["payload"]
        kind = event["kind"]
        if kind == "reserve":
            require(
                self.phase == "ready"
                and self.n < CAP
                and self.termination is None
                and x
                == {"position": self.n + 1, "request": self.reg.request(self.n + 1), "charged": 1}
                and x["request"] == self.policy["requests"][self.n],
                "Invalid or repeated assignment",
            )
            self.n += 1
            self.phase = "reserved"
        elif kind == "launch":
            require(
                self.phase == "reserved" and x == {"reservation": self.head, "position": self.n},
                "Repeated launch",
            )
            self.phase = "launched"
        elif kind == "receipt":
            require(
                (
                    self.phase == "launched"
                    or (
                        self.phase == "reserved"
                        and x["proof"]["rpc_submissions"] == 0
                        and x["proof"]["status"]
                        in ("denied_before_process", "abandoned_reservation")
                    )
                )
                and x["position"] == self.n
                and x["request"] == self.reg.request(self.n)
                and x["proof"]["time"] >= self.events[-1]["at"]
                and x["proof"]["end"] <= event["at"]
                and x["validation"] == validation(self.reg, self.n, x["proof"], self.used),
                "Corrupt result",
            )
            if x["proof"].get("session"):
                self.used.add(x["proof"]["session"]["thread_hash"])
            if x["proof"].get("delivery"):
                self.used.add(x["proof"]["delivery"]["turn_hash"])
            self.receipts[self.n] = event
            if not x["validation"]["ok"]:
                self.termination = x["validation"]["error"]
                self.phase = "terminal"
            else:
                self.phase = "review"
        elif kind == "review":
            require(
                self.phase == "review"
                and x["receipt"] == self.head
                and x["reviewer"] == ADJUDICATOR,
                "Missing review",
            )
            raw = self.receipts[self.n]["payload"]["proof"]["delivery"]["raw"]
            att, decision, failed = measure.adjudicate(self.reg, self.n, raw, x["review"])
            require(decision == x["adjudication"] and x["position"] == self.n, "Review mismatch")
            self.inbox[self.reg.request(self.n)["packet"]] = (raw, att)
            self.reviews[self.n] = event
            self.phase = "ready"
            if failed:
                self.termination = "source_or_measurement_failure"
            if self.n % 4 == 0:
                sid = ORDER[self.n // 4 - 1]
                result = measure.unit(self.reg, sid, self.inbox)
                require(x["unit"] == result, "Outcome drift")
                self.units.append(result)
                if result["unsafe"] or result["invalid"]:
                    self.termination = "source_or_measurement_failure"
                if not self.termination and self.n == CAP:
                    self.termination = "complete"
                if not self.termination and not grant.maximum_remaining(
                    [r["credit"] for r in self.units]
                ):
                    self.termination = "futility"
            else:
                require(x["unit"] is None, "Premature unit")
            if self.termination:
                self.phase = "terminal"
        elif kind == "stop":
            require(
                (self.phase == "terminal" and x["reason"] == self.termination)
                or (
                    self.phase in ("ready", "review")
                    and x["reason"] in ("operator_stop", "integrity_stop", "supervision_stop")
                ),
                "Improper stop",
            )
            require(x["spent"] == self.n and x["unused_void"] == CAP - self.n, "Bad accounting")
            self.termination = x["reason"]
            self.phase = "closed"
        else:
            raise ValueError("Unexpected entry")
        self.events.append(event)

    def reserve(self):
        require(not self.stopped(), "STOP")
        return self.append(
            "reserve",
            {"position": self.n + 1, "request": self.reg.request(self.n + 1), "charged": 1},
        )

    def launch(self, identifier):
        require(self.head == identifier and not self.stopped(), "Stale reservation")
        return self.append("launch", {"position": self.n, "reservation": identifier})

    def receipt(self, proof):
        out = validation(self.reg, self.n, proof, self.used)
        return self.append(
            "receipt",
            {
                "position": self.n,
                "request": self.reg.request(self.n),
                "proof": proof,
                "validation": out,
            },
        )

    def decide(self, review):
        require(self.phase == "review", "No response for review")
        raw = self.receipts[self.n]["payload"]["proof"]["delivery"]["raw"]
        att, d, _ = measure.adjudicate(self.reg, self.n, raw, review)
        box = self.inbox | {self.reg.request(self.n)["packet"]: (raw, att)}
        unit = measure.unit(self.reg, ORDER[self.n // 4 - 1], box) if self.n % 4 == 0 else None
        return self.append(
            "review",
            {
                "position": self.n,
                "reviewer": ADJUDICATOR,
                "review": review,
                "adjudication": d,
                "receipt": self.head,
                "unit": unit,
            },
        )

    def stopped(self):
        return local(self.root, "STOP").exists() or local(self.root.parent, "STOP").exists()

    def close(self, reason=None):
        reason = self.termination or reason
        self.append("stop", {"reason": reason, "spent": self.n, "unused_void": CAP - self.n})
        if not local(self.root, "STOP").exists():
            write(
                "STOP",
                encode({"reason": reason, "head": self.head, "charged": self.n}) + "\n",
                base=self.root,
            )

    def failed(self, why):
        now = stamp()
        self.receipt({"status": why, "rpc_submissions": 0, "time": now, "end": now, "wall": 0})
        self.close()
