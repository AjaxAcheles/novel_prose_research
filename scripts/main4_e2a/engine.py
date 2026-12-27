"""Opt-in ephemeral Harness² evidence and scheduling experiment. No new worker or shared write."""

import argparse

from scripts import (
    prose_experience as memory,
)
from scripts import (
    research_evidence as evidence,
)
from scripts import (
    research_schedule as schedule,
)
from scripts.main4_e2a import notice, report, writing
from scripts.main4_e2a.common import require, sha
from scripts.research_cases import digest
from scripts.sealed_exclusion import Exclusion


def observe(reg, log):
    r = log.receipts[1]
    proof = r["payload"]["proof"]
    observed = {
        "receipt": r["id"],
        "study": log.policy["manifest"],
        "component": digest(log.policy["implementation"]),
        "role": reg.request(1)["role"],
        "status": proof["status"],
        "submissions": proof["rpc_submissions"],
        "completed_deliveries": int("delivery" in proof),
        "configuration": log.policy["routing"]["command_digest"],
        "per_work_scores": 0,
        "editorial_effect": None,
        "use": None,
        "site": None,
        "human_preference": None,
    }
    return {"observation": observed, "binding": digest(observed)}


def attribute(card):
    facts = card["observation"]
    require(digest(facts) == card["binding"], "Changed facts")
    if (facts["status"], facts["completed_deliveries"]) == ("event_warning", 0):
        return {
            "subtype": "transport.warning_without_verified_completion",
            "cause": "unknown",
            "predicate": "observed warning and no complete response",
            "scope": digest([facts["component"], facts["configuration"]]),
            "editor_credit": None,
            "permission_lesson": None,
        }
    return {
        "subtype": "unclassified",
        "cause": "unknown",
        "editor_credit": None,
        "permission_lesson": None,
    }


def make_entry(card, diagnosis):
    require(
        attribute(card) == diagnosis
        and diagnosis["subtype"] == "transport.warning_without_verified_completion",
        "Cannot invent a lesson",
    )
    ref = card["binding"][:20]
    component = "acquisition." + diagnosis["scope"][:16]
    entry = memory._lesson(
        "Unresolved transport warning at the first delivery",
        "Preserve phase and a safe diagnostic before the next experiment. Do not infer a preference or an editing defect.",
        [ref],
        "hurt",
        "high",
        component,
    )
    body = {
        "source": digest([card["binding"], diagnosis]),
        "citations": [{"id": ref, "family": "hybrid"}],
        "lessons": [entry],
    }
    return {"payload": body, "receipt": digest([None, body])}


def retrieve(chain, index):
    evidence.verify(chain, index)
    return index.check(
        memory.retrieve(
            None, "hybrid", 3, records=[r["payload"] | {"id": r["receipt"]} for r in chain]
        )
    )


def proposals():
    choices = schedule.revision_schedule(slots=5, writer_cap=0)
    slots = {s["approach"]: s for s in choices["slots"]}
    require(not choices["official_transfers"], "No official allocation")
    return {
        "passage-selector": {
            "slot": slots["passage-selector"],
            "candidate": "shortlist_at_three",
            "competitor": "longest_at_three",
            "counterexample": "purposeful_repetition",
        },
        "routing": {
            "slot": slots["routing"],
            "candidate": "phase_digest_and_barrier",
            "competitor": "binary_warning_stop",
            "counterexample": "warning_after_answer",
        },
    }


def choose(offers, lessons, scope):
    # Proposals are from the registry, never executable content retrieved from memory.
    flag = any(
        t["component"] == "acquisition." + scope[:16] and t["verdict"] == "hurt" for t in lessons
    )
    return offers["routing" if flag else "passage-selector"]


def evaluate(proposal):
    if proposal["slot"]["approach"] == "routing":
        r = notice.challenge()
        safe = r["capture"]["counts"]
        require(
            not safe["unsafe_form_advances"]
            and safe["control_accepted"]
            and safe["warnings_with_phase_and_digest"]
            > r["frozen"]["counts"]["warnings_with_phase_and_digest"],
            "Challenger failed",
        )
        return {
            "kind": "local_protocol_review",
            "evidence": {k: v["counts"] for k, v in r.items()},
            "action": "retain_diagnostic_as_unvalidated_transport_candidate",
        }
    rows = [(work.intent["function"], writing.baselines(work)) for work in writing.works().values()]
    totals = {
        k: {
            "opportunities": sum(v["rank"][k]["three"] for t, v in rows if t != "restraint"),
            "intentional_nominated": sum(
                v["rank"][k]["first"] for t, v in rows if t == "restraint"
            ),
        }
        for k in ("combined", "longest")
    }
    return {
        "kind": "local_candidate_location",
        "evidence": totals,
        "action": "advisory_nominations_only",
    }


def execute(verify=False, *, experimental_e2a_shadow=False):
    if experimental_e2a_shadow is False:
        return None
    require(experimental_e2a_shadow is True, "Explicit opt-in only")
    reg, log = report.reconcile()
    card = observe(reg, log)
    diagnosed = attribute(card)
    index = Exclusion()
    require(index.check(card) == card, "Unexportable metadata")
    entry = make_entry(card, diagnosed)
    lessons = retrieve([entry], index)
    require(lessons and not retrieve([], index), "No memory isolation")
    opts = proposals()
    outcomes = {}
    for name, enabled, scope in (
        ("with", True, diagnosed["scope"]),
        ("without", False, diagnosed["scope"]),
        ("different_scope", True, sha("different implementation")),
    ):
        pick = choose(opts, lessons if enabled else [], scope)
        state = {}
        test = evaluate(pick)
        missing = [f"dev/controlled-{i:02}" for i in range(1, 7)]
        # Missing judgments, not failed editorial outcomes. Never grant an official score.
        schedule.record(
            state,
            [pick["slot"]],
            [
                {
                    "stage": "exploratory_unmeasured",
                    "rows": [],
                    "assigned_tasks": missing,
                    "metrics": {"incomplete": True},
                }
            ],
            verified=False,
            research_only=True,
        )
        slot = state["exploratory_schedule"]["research_schedule"]["completed"][0]
        require(
            set(state) == {"exploratory_schedule"}
            and not slot["scores"]
            and not slot["safe"]
            and all(w["status"] == "unjudged" for w in slot["outcomes"]),
            "Bad assignment evidence",
        )
        outcomes[name] = {"selection": pick, "operation": test, "record": slot, "dispatch": False}
    require(
        outcomes["without"] == outcomes["different_scope"]
        and outcomes["with"] != outcomes["without"],
        "Memory sensitivity",
    )
    state = {}
    schedule.retire_hypothesis(
        state,
        diagnosed["scope"],
        ["scope"],
        {"scope": "invalid"},
        required=1,
        terminal=None,
        retry="Require a new acquisition implementation, review and fresh grant. The spent position stays closed.",
    )
    scope_status = {
        "condition": "measurement transport only",
        "state": state,
        "prose_rule": None,
        "next_editorial_test": "W1 nomination compared with discovery after a usable transport",
        "production": False,
        "published": False,
        "training": False,
        "new_live_calls": 0,
        "personal_votes": 0,
    }
    result = {
        "card": card,
        "diagnosis": diagnosed,
        "lesson": entry,
        "retrieved": lessons,
        "conditions": outcomes,
        "limitations": scope_status,
    }
    report.artifact("shadow/notice-tests.json", notice.challenge(), verify)
    report.artifact("shadow/choice.json", result, verify)
    return result


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--experimental-e2a-shadow", action="store_true")
    args.add_argument("--verify", action="store_true")
    a = args.parse_args()
    out = execute(a.verify, experimental_e2a_shadow=a.experimental_e2a_shadow)
    if out:
        print({k: v["operation"] for k, v in out["conditions"].items()})
    else:
        print("E2a shadow disabled")
