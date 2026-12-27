"""Opt-in, CPU-only observer and deterministic producer at Harness² branch boundaries."""

import json

from scripts import (
    prose_experience as memory,
)
from scripts import (
    research_branches as branches,
)
from scripts import (
    research_editor as editor,
)
from scripts import (
    research_evidence as evidence,
)
from scripts import (
    research_schedule as schedule,
)
from scripts import (
    research_systems as systems,
)
from scripts.main4_redesign import discover
from scripts.main4_redesign.common import ROOT, RUN, check, require
from scripts.research_cases import digest, local
from scripts.sealed_exclusion import Exclusion

# Limit the opt-in to the enrolled synthetic inputs. IDs prefixed "dev"
# alone would allow an unintended caller to pass a private pair.
PANEL = "7afae8ea79af0de2b83d9c40430cd43de930e869269d716f7cebbeccecfee5dd"
LABELS = discover.FAMILIES
MODES = ("largest", "all", "fallback", "exposed", "coarse", *LABELS)


def program(mode):
    """Bounded registry only. No raw data or recovered code can enter a program."""
    require(mode in MODES, "Unknown action")
    rule = {
        "largest": "not x[0]",
        "all": "not x[1]",
        "fallback": "False",
        "exposed": "True",
        "coarse": "not x[2]",
    }
    body = rule.get(mode, "x[3] != " + repr(mode))
    return (
        "def transform(view):\n    return [i for i,x in enumerate(view['items']) if " + body + "]"
    )


def permit(mode, row):
    require(mode in MODES, "Unknown selector")
    return {
        "largest": not row[0],
        "all": not row[1],
        "fallback": False,
        "exposed": True,
        "coarse": not row[2],
    }.get(mode, row[3] != mode)


def validate_lesson(rows):
    require(len(rows) <= 1, "One candidate only")
    if not rows:
        return "largest"
    component = rows[0]["component"]
    kind = component.removeprefix("candidate.")
    require(component == "candidate." + kind and kind in LABELS, "Unsupported lesson")
    return kind


class ProposalBus:
    """Implements only the deterministic proposal callback. No transport or completion API."""

    def __init__(self):
        self.round = 2
        self.config = {"writers": ["offline"], "first": "auto", "offline": True}
        self.seen = False

    def research(self, stage, prompt):
        require(stage == "propose" and not self.seen, "No repair or other role")
        self.seen = True
        view = json.loads(prompt.splitlines()[-1])
        choice = validate_lesson(view["lessons"])
        current = branches.initial("offline")["active"]
        return json.dumps(
            {
                "hypothesis": "Compare local rollback using "
                + choice
                + " against the unguarded proposal.",
                "proposals": {"program": program(choice)},
                "decision": current["decision"],
                "policy": current["policy"],
            }
        )


class Boundaries:
    """Fail-closed endpoints for an empty research adapter and pinned synthetic inputs."""

    def __init__(self, adapter, *, experimental_failure_memory):
        require(
            experimental_failure_memory is True
            and adapter.rewrite_research is True
            and adapter.root == ROOT
            and not adapter._catalog
            and not adapter._scenes,
            "Isolated research only",
        )
        check()
        self.index = Exclusion()
        self.store = local(RUN, "memory/local")
        self.cap = 0
        self._adapter = adapter
        self._observed = self._summary = self._retrieved = self._rows = None

    def isolated(self):
        check()
        require(
            self._adapter.root == ROOT
            and self._adapter.rewrite_research is True
            and self._adapter._catalog == {}
            and self._adapter._scenes == {}
            and self.store == local(RUN, "memory/local")
            and self.cap == 0,
            "Study context drift",
        )

    def retired(self):
        """A negative result survives reconstruction of the host, including older retrievals."""
        self.isolated()
        path = local(self.store, "verified.json")
        if not path.exists():
            require(not (RUN / "memory/cycle.json").exists(), "Missing decision history")
            return set()
        entries = json.loads(path.read_bytes())["entries"]
        evidence.verify(entries, self.index)
        outcomes = {
            item["component"].removeprefix("stress.")
            for row in entries
            for item in row["payload"]["lessons"]
            if item["verdict"] == "hurt" and item["component"].startswith("stress.")
        }
        if (RUN / "memory/cycle.json").exists():
            settled = json.loads(local(RUN, "memory/cycle.json").read_bytes())
            require(
                len(entries) == 2 and set(settled["decision"]["retire"]) == outcomes,
                "Retirement history drift",
            )
        return outcomes

    def next_research(self, events):
        """Only propose a new *test*. Never restore a program from an earlier retrieval."""
        return self.lesson(events, self.retired())

    def preview_next_question(self, events):
        """Build a parent-bound question without publishing or executing it."""
        from scripts.main4_redesign.succession import preview

        return preview(self, events)

    def _active(self, mode):
        require(mode not in self.retired(), "Retired component")
        require(not (RUN / "memory/cycle.json").exists(), "Completed exercise is replay only")

    def observe(self, n, arm, rows, source):
        """Capture paired evidence before the same existing summarizer consumes rows."""
        self.isolated()
        require(
            n == 1 and arm == "base" and digest([source, rows]) == PANEL,
            "Not an enrolled observation",
        )
        require(set(rows) == set(source) and len(rows) <= 72, "Mismatched records")
        events = []
        for k, r in rows.items():
            require(
                k.startswith("dev/invented-") and r["task"] == k and r["result"]["llm_calls"] == 0,
                "Synthetic event required",
            )
            record = discover.observation(source[k]["ai_draft"], r["result"]["rewritten_text"])
            status = {"fidelity": "failure", "fidelity_uncertain": "unknown", "passed": "benign"}[
                r["judge"]["gate"]
            ]
            observed = record | {
                "group": digest(source[k]["book"]),
                "status": status,
                "row_id": digest(r),
            }
            events.append(observed | {"receipt": digest(observed)})
        summary = branches.summarize(n, arm, rows)
        require(self.index.check(events) == events, "Unexportable observation")
        self._observed = digest(events)
        self._summary = digest(summary)
        self._rows = digest(rows)
        self._retrieved = None
        return summary, events

    def lesson(self, events, retired=()):
        self.isolated()
        require(self._observed == digest(events), "Unbound observations")
        require(
            all(
                e["receipt"] == digest({k: v for k, v in e.items() if k != "receipt"})
                for e in events
            ),
            "Broken evidence chain",
        )
        kind, counts = discover.infer(events, retired)
        if kind is None:
            return None, counts
        refs = [
            e["receipt"][:20] for e in events if e["inferred"] == kind and e["status"] == "failure"
        ]
        lesson = memory._lesson(
            "Test a repeated " + kind + " discrepancy",
            "Compare a narrowly addressed restoration with a simple baseline. Challenge unchanged cue inventories in different scopes.",
            refs,
            "no observed effect",
            "medium",
            "candidate." + kind,
        )
        return {
            "source": digest(events),
            "citations": [{"family": "algorithmic", "id": s} for s in refs],
            "lessons": [memory._checked_lesson(lesson, set(refs))],
        }, counts

    def retrieval(self, payload, *, persist=False):
        self.isolated()
        if not payload:
            return []
        registered = json.loads(local(RUN, "memory/registered-events.json").read_bytes())
        require(
            self._summary == digest(registered["coarse"])
            and payload == self.lesson(registered["rows"])[0],
            "Unregistered lesson or provenance",
        )
        if persist:
            self._active(validate_lesson(payload["lessons"]))
            # Exclusively the new local namespace. No publication to the shared store.
            evidence.publish(self.store, self.index, payload)
            readings = evidence.retrieve(self.store, self.index, "algorithmic", 1)
        else:
            entry = {"payload": payload, "receipt": digest([None, payload])}
            evidence.verify([entry], self.index)
            readings = self.index.check(
                memory.retrieve(
                    None, "algorithmic", 1, records=[payload | {"id": entry["receipt"]}]
                )
            )
        require(
            readings and readings[0]["component"] == payload["lessons"][0]["component"],
            "Different retrieval",
        )
        self._retrieved = digest(readings)
        return readings

    def design(self, summary, lessons):
        """Use real branch validation and the network-isolated decision and policy workers."""
        require(
            self._summary == digest(summary)
            and (lessons == [] or self._retrieved == digest(lessons)),
            "Design must use verified retrieval or withholding",
        )
        self._active(validate_lesson(lessons))
        active = branches.initial("offline")
        active["active"]["editor"] = systems.switch(
            active["active"]["editor"], "paradigm", "algorithmic"
        )
        active["history"] = [summary]
        bus = ProposalBus()
        arms, plan = branches.propose(bus, self.index, active, lessons)
        require(
            bus.seen
            and set(arms) == {"base", "challenger"}
            and plan["repairs"] == 0
            and plan["lever"] == "program"
            and arms["challenger"]["program"] == program(validate_lesson(lessons))
            and all(r["calls"] == 0 for r in arms.values()),
            "Unexpected candidate",
        )
        return {
            "lever": plan["lever"],
            "program": arms["challenger"]["program"],
            "choice": validate_lesson(lessons),
            "arm_ids": {a: digest(v) for a, v in arms.items()},
            "plan_hash": digest(plan),
            "hypothesis": plan["hypothesis"],
            "model_attempts": 0,
        }

    def select(self, proposal, items):
        mode = proposal["choice"]
        self._active(mode)
        src = program(mode)
        require(
            proposal["program"] == src
            and all(
                len(o) == 4 and all(type(b) is bool for b in o[:3]) and o[3] in (None, *LABELS)
                for o in items
            ),
            "Unexpected program or observation",
        )
        safe = self.index.check(items)
        selected = editor.choose(src + "\ndef decide(view):\n    return transform(view)", safe)
        require(selected == [i for i, x in enumerate(items) if permit(mode, x)], "Worker mismatch")
        return selected

    def scheduled(self, rows):
        self.isolated()
        require(
            self._rows == digest(rows)
            and len(rows) == 30
            and all(v["result"]["llm_calls"] == 0 for v in rows.values()),
            "Unobserved schedule",
        )
        slots = schedule.revision_schedule(slots=sum(schedule.INITIAL.values()), writer_cap=0)
        slot = next(x for x in slots["slots"] if x["approach"] == "fidelity-checker")
        scoped = {}
        schedule.record(
            scoped,
            [slot],
            [
                {
                    "stage": "synthetic_scope_check",
                    "rows": list(rows.values()),
                    "assigned_tasks": list(rows),
                    "metrics": {},
                }
            ],
            verified=False,
            research_only=True,
        )
        require(set(scoped) == {"exploratory_schedule"}, "Official schedule touched")
        res = scoped["exploratory_schedule"]["research_schedule"]["completed"][0]
        require(not res["scores"] and not res["safe"], "Measurement cannot receive literary credit")
        return {
            "slot": slot,
            "assigned": len(res["assigned_tasks"]),
            "record": digest(scoped),
            "official": False,
        }
