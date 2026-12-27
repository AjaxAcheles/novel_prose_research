"""W1.1 append-only grant. Reuse Harness² exclusive lock, fsynced create-only records and frozen scoring."""

from dataclasses import dataclass, field

from scripts.main4_e2a.common import HEX, file_pins, stamp
from scripts.main4_w1 import registry as g
from scripts.main4_w1 import scope, wire

NAMES = (
    "__init__.py",
    "registry.py",
    "journal.py",
    "scope.py",
    "wire.py",
    "live.py",
    "fixture.py",
    "local_frames.py",
    "verify_cli.py",
)
GUARDS = (
    "protocols/01-grant.md",
    "protocols/02-transport-study.md",
    "protocols/03-scope.md",
    "state/incoming.sha256",
    "state/ablation.sha256",
    "state/design.sha256",
    "state/capacity.json",
    "state/preflight.json",
    "checks/isolated-fixture-1.json",
    "checks/isolated-fixture-8.json",
    "checks/preflight-tests.log",
    "review/references.json",
)


def contract(reg, route):
    return {
        "campaign": g.RUN.name,
        "approval": "exact W1.1 synthetic writer projections only",
        "manifest": g.MANIFEST,
        "cap": g.CAP,
        "judge_calls": 0,
        "retries": 0,
        "transferable": False,
        "production": False,
        "method": "gpt-6.2-sol",
        "reasoning": "medium",
        "direction": ["radio C,D", "salt D,C", "glass C,D", "table D,C"],
        "adjudicator": scope.PARENT,
        "bindings": reg.bindings,
        "prechecked_reference": scope.reference(reg),
        "route": route,
        "code": file_pins(NAMES, g.CODE),
        "studies": file_pins(GUARDS, g.RUN),
    }


def verified(reg):
    g.protected()
    cfg = g.read("state/grant.json")
    g.require(
        cfg == contract(reg, cfg["route"])
        and cfg["route"]["model"] == cfg["method"]
        and cfg["route"]["effort"] == cfg["reasoning"]
        and cfg["route"]["model_turns_per_job"] == 1
        and cfg["route"]["automatic_retries"] == 0
        and g.digest(cfg) == g.local(g.RUN, "state/grant.id").read_text().strip(),
        "Study boundary changed",
    )
    return cfg


def validate_session(s):
    g.require(
        s["thread_model"] == s["model"] == wire.r.MODEL
        and s["thread_effort"] == s["effort"] == wire.r.EFFORT
        and s["disabled"] == list(wire.r.DISABLE)
        and s["ephemeral"]
        and s["turns_before"] == 0
        and not s["instruction_sources"]
        and s["isolated_dynamic_only"]
        and not s["environments"]
        and not s["provider_fallback"]
        and not s["network_for_tools"]
        and not s["dynamic_tools"]
        and s["version"] == wire.r.VERSION
        and s["catalog_medium"]
        and s["quota_available"]
        and all(s["quota_available"].values())
        and s["effective"]["forced_login_method"] == "chatgpt"
        and s["effective"]["model_provider"] == "openai"
        and s["effective"]["web_search"] == "disabled"
        and HEX.fullmatch(s["thread_hash"]),
        "Unverified isolation",
    )


def check_test(reg, data, n):
    proof = data["events"]
    sent = [v for v in data["traffic"] if v.get("generate")]
    expected = reg.bindings[n - 1]
    g.require(
        data["fixture_only"]
        and not data["external_service_calls"]
        and data["traffic"][0]
        == {"fixture": "constant_empty", "login": False, "loopback_only": True}
        and proof["user_echo"]
        and proof["agent_final"]
        and proof["barrier_passed"]
        and proof["turn_acknowledged"]
        and proof["confirmed_thread"] == 1
        and data["position"] == n
        and data["packet"] == expected["packet"]
        and len(sent) == 1
        and sent[0]["input_roles"] == ["user"]
        and not sent[0]["tools"]
        and sent[0]["instructions"] == 0
        and sent[0]["model"] == wire.r.MODEL
        and sent[0]["effort"] == wire.r.EFFORT
        and sent[0]["prompt_digests"] == [expected["prompt"]]
        and sent[0]["schema"] == expected["schema"]
        and all(
            t["message_sha256"] == g.sha(wire.NOTICE)
            and t["diagnostic"] == wire.NOTICE
            and t["decision"] == "expected_disabled_helper"
            for t in proof["notices"]
        ),
        "No clean static fixture",
    )


def validation(reg, n, proof, used):
    g.require(
        type(proof["submitted"]) is int
        and proof["submitted"] in (0, 1)
        and proof["started"] <= proof["finished"]
        and proof["elapsed"] >= 0
        and type(proof["status"]) is str
        and proof["status"],
        "Invalid charge",
    )
    if proof["status"] != "received":
        return {"ok": False, "category": proof["status"]}
    d = proof["delivery"]
    s = proof["session"]
    t = proof["timeline"]
    b = reg.bindings[n - 1]
    validate_session(s)
    g.require(
        s["thread_hash"] not in used
        and d["turn_hash"] not in used
        and HEX.fullmatch(d["turn_hash"])
        and proof["submitted"] == 1
        and proof["request_binding"] == b["packet"]
        and proof["started"] <= proof["submitted_at"] <= d["completed_at"] <= proof["finished"]
        and t["phase"] == "closing"
        and t["barrier_passed"]
        and t["confirmed_thread"] == 1
        and t["checked_settings"] >= 2
        and t["turn_acknowledged"]
        and t["user_echo"]
        and t["agent_final"]
        and t["turn_id_digest"] == d["turn_hash"]
        and d["response_digest"] == g.sha(d["raw"])
        and d["kinds"]["agentMessage"] == d["kinds"]["userMessage"] == 1
        and set(d["kinds"]) <= {"agentMessage", "userMessage", "reasoning"}
        and d["events"]["turn/started"] == d["events"]["turn/completed"] == 1
        and [i.get("binding") for i in d["item_summary"] if i.get("item") == "userMessage"]
        == [b["prompt"]]
        and len(t["notices"]) == t["events"].count("warning") <= 1
        and all(
            a["decision"] == "expected_disabled_helper"
            and a["method"] == "warning"
            and a["diagnostic"] == wire.NOTICE
            and a["message_sha256"] == g.sha(wire.NOTICE)
            and a["phase"] in ("acknowledged", "submitting", "started")
            and a["target"] in ("matching", "absent")
            for a in t["notices"]
        ),
        "Invalid session evidence",
    )
    return scope.capture(reg, n, d["raw"])


@dataclass
class Journal:
    root: object
    reg: object
    cfg: dict
    log: list = field(default_factory=list)
    results: dict = field(default_factory=dict)
    reviews: dict = field(default_factory=dict)
    used: set = field(default_factory=set)
    phase: str = "ready"
    count: int = 0
    reason: str | None = None

    @property
    def head(self):
        return self.log[-1]["id"] if self.log else g.digest(self.cfg)

    def stopped(self):
        return any(g.local(p, "STOP").exists() for p in (self.root, self.root.parent))

    def reconstruct(self):
        g.require(not self.log, "Repeated replay")
        folder = g.local(self.root, "receipts")
        names = sorted(p.name for p in folder.iterdir())
        g.require(len(names) <= g.CAP * 4 + 1, "Excess records")
        for i, name in enumerate(names, 1):
            g.require(name == f"{i:03}.json", "Incomplete chain")
            self.link(g.read("receipts/" + name, self.root))
        return self

    def link(self, e):
        kind = e["kind"]
        p = e["content"]
        g.require(
            set(e) == {"kind", "content", "id", "prev", "seq", "at"}
            and e["prev"] == self.head
            and e["seq"] == len(self.log) + 1
            and g.digest({k: v for k, v in e.items() if k != "id"}) == e["id"]
            and self.phase != "closed"
            and (not self.log or e["at"] >= self.log[-1]["at"]),
            "Corrupt chain",
        )
        if kind == "reserved":
            g.require(
                self.phase == "ready"
                and self.count < g.CAP
                and p == {"request": self.reg.bindings[self.count], "spent": 1}
                and self.cfg["bindings"][self.count] == p["request"],
                "Bad reservation",
            )
            self.count += 1
            self.phase = "reserved"
        elif kind == "issued":
            g.require(
                self.phase == "reserved"
                and p == {"position": self.count, "reservation": self.head},
                "Duplicate issue",
            )
            self.phase = "issued"
        elif kind == "settled":
            proof = p["proof"]
            g.require(
                (
                    self.phase == "issued"
                    or self.phase == "reserved"
                    and proof["status"] in ("outer_denial", "abandoned")
                    and not proof["submitted"]
                )
                and p["position"] == self.count
                and p["request"] == self.reg.bindings[self.count - 1]
                and self.log[-1]["at"] <= proof["started"] <= proof["finished"] <= e["at"]
                and validation(self.reg, self.count, proof, self.used) == p["validation"],
                "Corrupt settlement",
            )
            if proof.get("session"):
                self.used.add(proof["session"]["thread_hash"])
            if proof.get("delivery"):
                self.used.add(proof["delivery"]["turn_hash"])
            self.results[self.count] = e
            self.phase = "review" if p["validation"]["ok"] else "terminal"
            if self.phase == "terminal":
                self.reason = p["validation"]["category"]
        elif kind == "reviewed":
            g.require(
                self.phase == "review"
                and p["reviewer"] == scope.PARENT
                and p["review"]["receipt"] == self.head,
                "Missing decision",
            )
            raw = self.results[self.count]["content"]["proof"]["delivery"]["raw"]
            d = scope.review_role(self.reg, self.count, raw, p["review"])
            g.require(d == p["decision"], "Changed interpretation")
            self.reviews[self.count] = e
            if d["status"] not in ("identity", "review_pass"):
                self.reason = "unsafe_or_unresolved_source"
            elif self.count == g.CAP:
                self.reason = "complete"
            self.phase = "terminal" if self.reason else "ready"
        elif kind == "stop":
            g.require(
                (
                    self.phase == "terminal"
                    and self.reason == p["reason"]
                    or self.phase in ("ready", "review")
                    and p["reason"] in ("operator_stop", "supervision_stop", "integrity_stop")
                )
                and p["count"] == self.count
                and p["unused_void"] == g.CAP - self.count,
                "Bad close",
            )
            self.phase = "closed"
            self.reason = p["reason"]
        else:
            raise ValueError("Unexpected ledger operation")
        self.log.append(e)

    def append(self, kind, p):
        data = {
            "kind": kind,
            "content": p,
            "seq": len(self.log) + 1,
            "prev": self.head,
            "at": stamp(),
        }
        e = data | {"id": g.digest(data)}
        self.link(e)
        g.store(f"receipts/{len(self.log):03}.json", e, self.root)
        return self.head

    def reserve(self):
        g.require(
            not self.stopped() and self.phase == "ready" and self.count < g.CAP,
            "No fresh authority",
        )
        self.reg.fetch(self.count + 1)
        return self.append("reserved", {"request": self.reg.bindings[self.count], "spent": 1})

    def issue(self, key):
        g.require(key == self.head and not self.stopped(), "Expired or stopped")
        label = self.append("issued", {"position": self.count, "reservation": key})
        g.store(f"state/claims/{self.count:02}.json", {"issued": label}, self.root)
        return label

    def settle(self, proof):
        check = validation(self.reg, self.count, proof, self.used)
        self.append(
            "settled",
            {
                "position": self.count,
                "request": self.reg.bindings[self.count - 1],
                "proof": proof,
                "validation": check,
            },
        )

    def adjudicate(self, review):
        g.require(self.phase == "review", "No open result")
        raw = self.results[self.count]["content"]["proof"]["delivery"]["raw"]
        result = scope.review_role(self.reg, self.count, raw, review)
        return self.append(
            "reviewed", {"reviewer": scope.PARENT, "review": review, "decision": result}
        )

    def close(self, reason=None):
        self.append(
            "stop",
            {
                "count": self.count,
                "unused_void": g.CAP - self.count,
                "reason": self.reason or reason,
            },
        )
        if not g.local(self.root, "STOP").exists():
            g.store(
                "STOP",
                g.encode({"head": self.head, "why": self.reason, "spent": self.count}) + "\n",
                self.root,
            )

    def abandon(self, reason):
        at = stamp()
        g.require(reason in ("outer_denial", "abandoned", "submission_unknown"), "Bad abandonment")
        self.settle(
            {
                "status": reason,
                "started": at,
                "finished": at,
                "elapsed": 0,
                "submitted": 0,
                "unconfirmed_launch": self.phase == "issued",
            }
        )
        self.close()

    def check_claims(self):
        want = {
            f"{e['content']['position']:02}.json": {"issued": e["id"]}
            for e in self.log
            if e["kind"] == "issued"
        }
        path = g.local(self.root, "state/claims")
        have = (
            {x.name: g.read("state/claims/" + x.name, self.root) for x in path.iterdir()}
            if path.exists()
            else {}
        )
        g.require(have == want, "Unexpected outstanding launch")


def load(reg):
    out = Journal(g.RUN, reg, verified(reg)).reconstruct()
    out.check_claims()
    return out
