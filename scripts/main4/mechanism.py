"""Bounded typed-lesson transfer check using only invented material for the new edits."""

from scripts.main4 import alignment as al
from scripts.main4 import engine as host
from scripts.main4 import operations
from scripts.main4.common import freeze, offline, require, sha
from scripts.main4.opportunity import execute as operators
from scripts.main4.study import execute as ranking
from scripts.research_schedule import retire_hypothesis

PROBES = (
    (
        "Ivo sat beside the stove.",
        "Ivo waited beside the stove.",
        "Beside the stove, Ivo was seated.",
        "Dara made a decision to close the shop before the snow.",
    ),
    (
        "Ora stood by the door and Lev sat by the till.",
        "Ora sat by the door and Lev stood by the till.",
        "Lev was seated by the till and Ora was standing by the door.",
        "Clem made an examination of the brass hinge.",
    ),
    (
        "Yas was kneeling to the left of the box.",
        "Yas was to the left of the box.",
        "To the left of the box, Yas knelt.",
        "Anders made an inspection of the storeroom.",
    ),
    (
        "Vik was seated in the little booth.",
        "Vik seemed to be seated in the little booth.",
        "Vik sat in the little booth.",
        "Dia made an attempt to lift the second bolt.",
    ),
)


def score(policy):
    results = []
    for i, (d, h, b, coda) in enumerate(PROBES, 1):
        suggestion = operations.choose(operations.propose(coda), 1)
        require(
            len(suggestion) == 1 and suggestion[0].operation == "verb", "No mechanical alternative"
        )
        cleanup = operations.paint(coda, suggestion)
        for harmful, proposal in ((True, h), (False, b)):
            a = d + "\n\n" + coda
            candidate = proposal + "\n\n" + cleanup
            p = al.plan(a, candidate)
            r = host.render(a, candidate, p, policy)
            actual = r["text"]
            first, _, second = actual.partition("\n\n")
            intact = first in (d, proposal) and second in (coda, cleanup)
            results.append(
                {
                    "case": i,
                    "risk": harmful,
                    "groups": len(p["groups"]),
                    "retained": r["retained"],
                    "checked_seams": r["checked_seams"],
                    "mechanical": r["status"],
                    "output": sha(actual),
                    "prevented": harmful and first == d and intact,
                    "benign_preserved": not harmful and first == b and intact,
                    "cleanups": second == cleanup and intact,
                    "unchanged": actual == a,
                    "joint": first == (d if harmful else b) and second == cleanup,
                    "broken": not intact,
                }
            )
    return {
        "cases": results,
        "totals": {
            k: sum(x[k] for x in results)
            for k in ("prevented", "benign_preserved", "cleanups", "unchanged", "joint", "broken")
        },
    }


def execute(verify=False, *, original=False):
    offline()
    r, _ = ranking(True)
    cards, transfer = operators(True)
    stats = {
        "warning_filter": r["advance_filter"],
        "ranking": r["groups"]["hard_distractors"]["budget"]["1"],
        "traps": {
            k: o["guarded"]["trap_actions"]
            for k, o in cards.items()
            if o["guarded"]["trap_actions"]
        },
    }
    reference = host.observation()
    memory = host.lessons(reference, stats)
    recalled = host.retrieve(memory)
    queue = host.queue(stats, len(PROBES))
    schedule = host.record_snapshot(queue[0], range(1, 9))
    before = host.propose({"state_opportunities": 4}, [])
    after = host.propose({"state_opportunities": 4}, memory)
    require(
        len(before) == 1 and len(after) == 2 and before[0] == after[0],
        "Lesson did not affect construction",
    )
    table = {
        p: score(p)
        for p in ("unchanged", "release", "literal", "typed", "warned_groups", after[1]["program"])
    }
    decision = host.policy_decision(table[after[1]["program"]]["totals"])
    local_branch = {}
    # Reproduce the first trace only on request. The corrected route retires
    # one prespecified selection test, without rewriting case-level observations.
    statuses = {
        x["id"]: "screen_missed" for x in r["by_case"] if x["hard"] and x["tier"] != "single"
    }
    require(len(statuses) == 16, "Retirement coverage")
    if not original:
        statuses = {"hard_distractors_top_one": "screen_missed"}
    if not stats["warning_filter"]:
        retire_hypothesis(
            local_branch,
            "warning_dedup_as_filter",
            list(statuses),
            statuses,
            required=1,
            terminal=None,
            retry="New selector and disjoint comparisons only",
        )
    trail = {
        "diagnostic": reference,
        "in_memory_records": memory,
        "retrieved": recalled,
        "schedule": schedule,
        "selected": queue[0],
        "before": before,
        "after": after,
        "outcomes": table,
        "decision": decision,
        "retirement": local_branch,
        "next": host.queue(stats, 0),
        "active_memory_changed": False,
        "calls": 0,
    }
    if not original:
        trail["selection_evidence"] = {
            "counts": stats["ranking"],
            "unit": "one preregistered comparison",
            "tests": r["checks"],
            "individual_hits_preserved": True,
        }
    freeze("engine/shadow.json" if original else "engine/shadow-v2.json", trail, verify=verify)
    return trail


if __name__ == "__main__":
    result = execute()
    for method, stats in result["outcomes"].items():
        print(method, stats["totals"])
    print(result["decision"])
