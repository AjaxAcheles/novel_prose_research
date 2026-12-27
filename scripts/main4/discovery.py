"""An isolated replay bridge to Harness². Consume results without writing to live stores."""

import json

from scripts import research_schedule as scheduler
from scripts.main4 import engine
from scripts.main4.common import RUN, freeze, offline, require
from scripts.research_cases import digest, local

VERSION = "main4-shadow-1"


def evidence():
    def read(rel):
        return json.loads(local(RUN, rel).read_bytes())

    first = read("engine/shadow-v2.json")
    pressure = read("engine/challenge.json")[engine.RULE]
    finding = read("opportunities/finding.json")
    editorial = read("opportunities/cards.json")
    return [
        {
            "phase": "initial",
            "component": engine.RULE,
            "result": first["outcomes"][engine.RULE]["totals"],
        },
        {
            "phase": "counterexample",
            "component": engine.RULE,
            "result": {
                "exposed": len(pressure["items"]),
                "unresolved": pressure["unresolved"],
                "harm_left": pressure["hard_left"],
                "safe_kept": pressure["safe_kept"],
                "failure_axes": [
                    r["axis"] for r in pressure["items"] if r["hard"] and r["retained"]
                ],
            },
        },
        {
            "phase": "ranking",
            "component": "warning_dedup_as_filter",
            "result": first["selection_evidence"]["tests"],
        },
        {
            "phase": "nomination",
            "component": "editorial_nomination",
            "result": {
                "trap_actions": sum(
                    v["guarded"]["trap_actions"] for v in editorial["stats"].values()
                ),
                "advanced": sorted(k for k, v in finding["methods"].items() if v["follow_up"]),
            },
        },
    ]


def journal(observations):
    rows = []
    head = digest([VERSION, "mechanical_evidence_only"])
    for i, obs in enumerate(observations):
        entry = {"version": VERSION, "step": i, "parent": head, "observation": obs}
        head = digest(entry)
        rows.append({"entry": entry, "receipt": head})
    return rows


def recover(entries, observations):
    # A chain alone is not provenance. Bind to the separately replayed evidence too.
    require(entries == journal(observations) and len(entries) == 4, "Mismatched research evidence")
    first, later, ranking, nomination = observations
    require(
        [o["phase"] for o in observations] == ["initial", "counterexample", "ranking", "nomination"]
        and first["component"] == later["component"] == engine.RULE,
        "Incorrect study order",
    )
    branch = {}

    def retire(code, phase):
        scheduler.retire_hypothesis(
            branch,
            code,
            [phase],
            {phase: "failed_screen"},
            required=1,
            terminal=None,
            retry="New scoped design on distinct examples",
        )

    if later["result"]["harm_left"] or later["result"]["unresolved"]:
        retire(engine.RULE, "scope_stress")
    if not all(ranking["result"].values()):
        retire(ranking["component"], "retrieval_budget")
    if nomination["result"]["trap_actions"] and not nomination["result"]["advanced"]:
        retire(nomination["component"], "guarded_reach")
    return {
        "version": VERSION,
        "head": entries[-1]["receipt"],
        "branch": branch,
        "initial_screen": engine.policy_decision(first["result"]),
        "next_proposal": {
            "family": "hybrid",
            "role": "fidelity-checker",
            "component": "scoped_state_and_order",
            "requires": [
                "explicit evidence span",
                "referent",
                "time interval",
                "polarity",
                "attribution",
                "location",
                "event order",
                "safe counterpart",
                "unknown case",
                "unrelated useful edit",
            ],
            "control": "largest_group_plus_review",
            "writer_cap": 0,
            "execution": "separate preregistration",
        },
        "eligible_for_live_dispatch": False,
        "production_authority": False,
        "reader_evidence": None,
    }


def execute(verify=False):
    offline()
    obs = evidence()
    chain = journal(obs)
    state = recover(chain, obs)
    previous = json.loads(local(RUN, "engine/shadow-v2.json").read_bytes())
    require(engine.RULE in state["branch"]["retired"], "Missed negative transfer")
    correction = engine.make_record(
        obs[:2],
        "hybrid",
        "Paired body states can be right while the scene is wrong",
        "Retire the subject and posture inventory as a release check. Test the event time, location, order and scope on new paired changes with a safe counterpart.",
        "scope_counterexample",
    )
    # Retired mechanisms remain available as counterevidence, never as executable candidates.
    allowed = [
        item
        for item in previous["in_memory_records"]
        if item["lessons"][0]["component"] not in state["branch"]["retired"]
    ]
    current = allowed + [correction]
    memory = engine.retrieve(current)
    require(
        "scope_counterexample" in {x["component"] for x in memory}
        and not engine.constraints(memory, current),
        "Stale lesson activation",
    )
    state["next_retrieval"] = memory
    state["unexecuted_next_choices"] = engine.queue({"traps": True, "warning_filter": False}, 0)
    require(
        not any(x["automatic_execution"] for x in state["unexecuted_next_choices"]), "Budget drift"
    )
    freeze("engine/journal.json", chain, verify=verify)
    freeze("engine/resume-state.json", state, verify=verify)
    return state


if __name__ == "__main__":
    r = execute()
    print("Shadow-only retirement decisions:", sorted(r["branch"]["retired"]))
