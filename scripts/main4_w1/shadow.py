"""Post-run, opt-in Harness² scheduling check. No persistent memory, score or writer."""

from scripts import prose_experience as experience
from scripts import research_schedule as schedule
from scripts.main4_e2a.engine import retrieve
from scripts.main4_w1 import registry as g
from scripts.main4_w1.registry import require
from scripts.research_cases import digest
from scripts.sealed_exclusion import Exclusion


def observe(log):
    require(log.phase == "closed" and log.reason == "complete", "Only completed assignments")
    rows = []
    for work in log.reg.works.values():
        roles = {}
        for n, (name, arm) in enumerate(g.ORDER, 1):
            if name != work.name:
                continue
            receipt = log.results[n]
            review = log.reviews[n]
            v = receipt["content"]["validation"]
            state = review["content"]["decision"]["status"]
            require(
                v["ok"]
                and state in ("identity", "review_pass")
                and review["prev"] == receipt["id"]
                and (v["action"] == "keep") == (v["position"] is None),
                "Unreviewed action",
            )
            roles[arm] = {
                "receipt": receipt["id"],
                "review": review["id"],
                "state": state,
                "action": v["action"],
                "site": v["position"],
                "preference": None,
            }
        facts = {
            "work": work.key,
            "function": work.intent["function"],
            "nomination": work.focus,
            "roles": roles,
        }
        rows.append({"observation": facts, "id": digest(facts)[:20]})
    return rows


def condition(row):
    f = row["observation"]
    require(row["id"] == digest(f)[:20] and set(f["roles"]) == {"C", "D"}, "Unstable evidence")
    c, d = (f["roles"][t] for t in "CD")
    if f["function"] == "restraint":
        return "untouched_control" if c["action"] == d["action"] == "keep" else "changed_control"
    if c["action"] == "keep":
        if d["site"] is not None and d["site"] != f["nomination"]:
            return "marked_abstention_and_different_site"
        return "marked_abstention"
    return (
        "both_at_nomination" if c["site"] == d["site"] == f["nomination"] else "different_actions"
    )


def retirement(rows, scope):
    require(
        len(rows) == len(set(x["id"] for x in rows)) == 4
        and {x["observation"]["function"] for x in rows}
        == {"compression", "expansion", "rhythm", "restraint"},
        "Incomplete or repeated work",
    )
    assigned = [r["id"] for r in rows if "control" not in condition(r)]
    barred = {
        r["id"]: "unchanged_cannot_gain"
        for r in rows
        if condition(r).startswith("marked_abstention")
    }
    state = {}
    record = schedule.retire_hypothesis(
        state,
        scope,
        assigned,
        barred,
        required=2,
        terminal=None,
        retry="Closed set of delivered texts. A new editorial experiment would need new authority.",
    )
    # The slots here represent possible supported gains. No unjudged edit is treated as a loss.
    return {
        "required": 2,
        "possible": len(assigned) - len(barred),
        "no_change": sorted(barred),
        "unmeasured": sorted(set(assigned) - set(barred)),
        "reason": record["reason"] if record else None,
    }


def memory(rows, scope):
    decision = retirement(rows, scope)
    if decision["reason"] != "unreachable":
        return []
    refs = decision["no_change"]
    record = experience._lesson(
        "The exact marked slate cannot reach the required number of distinct gains",
        "Test whether describing a desired reading effect changes execution at the same location. Keep the restraint check and independent reading. This says nothing about preference.",
        refs,
        "hurt",
        "high",
        "feasibility." + scope[:18],
    )
    body = {
        "source": digest([scope, decision]),
        "citations": [{"id": k, "family": "hybrid"} for k in refs],
        "lessons": [record],
    }
    return [{"payload": body, "receipt": digest([None, body])}]


def choose(log, lessons, scope):
    options = schedule.revision_schedule(slots=8, writer_cap=0)
    require(not options["official_transfers"] and not options["writer_cap"], "Not isolated")
    has = any(
        lesson["component"] == "feasibility." + scope[:18] and lesson["verdict"] == "hurt"
        for lesson in lessons
    )
    name = "sentence-revision" if has else "passage-selector"
    slot = next(o for o in options["slots"] if o["approach"] == name)
    # Generate a concrete, non-dispatchable comparison queue. No answer or reference enters a prompt.
    workplan = []
    for w in log.reg.works.values():
        if has:
            ref = {
                "site": w.focus,
                "factor": "effect_instruction",
                "control": "address_only",
                "intervention": "name_desired_effect_without_solution",
                "keep_allowed": True,
            }
        else:
            from scripts.main4_e2a import writing

            rank = writing.baselines(w)["rank"]
            ref = {
                "control_sites": rank["longest"]["addresses"],
                "candidate_sites": rank["combined"]["addresses"],
                "factor": "location_shortlist",
                "keep_allowed": True,
            }
        workplan.append({"evidence_work": w.key, "for_design_only": True, **ref})
    scratch = {}
    schedule.record(
        scratch,
        [slot],
        [
            {
                "stage": "offline_design_challenge",
                "assigned_tasks": ["dev/" + p["evidence_work"][:16] for p in workplan],
                "rows": [],
                "metrics": {"incomplete": True},
            }
        ],
        verified=False,
        research_only=True,
    )
    record = scratch["exploratory_schedule"]["research_schedule"]["completed"][0]
    require(
        set(scratch) == {"exploratory_schedule"}
        and not record["scores"]
        and not record["safe"]
        and all(i["status"] == "unjudged" for i in record["outcomes"]),
        "Unwarranted score",
    )
    return {"choice": name, "design": workplan, "dispatch": False, "record": record}


def run(log, *, experimental_w1_shadow=False, verify=True):
    if experimental_w1_shadow is False:
        return None
    require(experimental_w1_shadow is True, "Opt in explicitly")
    index = Exclusion()
    rows = index.check(observe(log))
    tags = [condition(x) for x in rows]
    scope = digest([log.head, g.MANIFEST, "at least two marked deliveries better than the draft"])
    retirement_state = retirement(rows, scope)
    chain = memory(rows, scope)
    lesson = retrieve(chain, index)
    with_lesson = choose(log, lesson, scope)
    without = choose(log, retrieve([], index), scope)
    different = choose(log, lesson, digest(["changed cohort", scope]))
    require(
        with_lesson != without and different == without and len(lesson) == 1,
        "No proper scope change",
    )
    # Sensitivity changes only the logical set of fixed non-gains, never generates a response.
    blocked = retirement_state["no_change"]
    sensitivity = []
    for remove in blocked:
        branch = {}
        result = schedule.retire_hypothesis(
            branch,
            scope,
            blocked + retirement_state["unmeasured"],
            {k: "unchanged_cannot_gain" for k in blocked if k != remove},
            required=2,
            terminal=None,
            retry="Logical challenge only",
        )
        require(result is None, "One unresolved positive changes the bound")
        sensitivity.append({"withhold_no_change": remove, "still_unreachable": False})
    require(
        tags.count("untouched_control") == 1
        and tags.count("both_at_nomination") == 1
        and all(p["keep_allowed"] for p in with_lesson["design"]),
        "Missing counterexample",
    )
    answer = {
        "records": rows,
        "types": tags,
        "scope": scope,
        "retired_claim": retirement_state,
        "temporary_memory": chain,
        "retrieved": lesson,
        "with": with_lesson,
        "without": without,
        "different_scope": different,
        "counterfactuals": sensitivity,
        "additional_attempts": 0,
        "editorial_reward": None,
        "published": False,
        "promotion": False,
        "permanent_rule": None,
        "training": False,
    }
    g.matches("analysis/shadow.json", answer, verify)
    return answer
