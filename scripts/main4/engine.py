"""Opt-in, offline Harness² adapter. No changes to active memory or campaign state."""

import json
import re

from scripts import prose_experience as memory
from scripts import research_schedule as scheduler
from scripts.main4 import alignment as al
from scripts.main4.archive import prior
from scripts.main4.common import AREA, one, require
from scripts.research_cases import digest, local
from scripts.research_evidence import diagnostics

RULE = "posture_binding_v1"
FAMILIES = {
    "seated": "seat",
    "sat": "seat",
    "sitting": "seat",
    "stood": "stand",
    "standing": "stand",
    "kneeling": "kneel",
    "knelt": "kneel",
    "lay": "lie",
    "lying": "lie",
}
BIND = re.compile(
    r"\b([A-Z][a-z]+|I)\s+(?:(?:was|is|had been|were) )?(" + "|".join(FAMILIES) + r")\b"
)
QUALIFY = re.compile(
    r"\b(?:seems?|seemed|if|could|perhaps|might|heard|said|thought|before|after|not|no|never)\b",
    re.I,
)


def state_signature(t):
    """Finite lexical binding. A missing parse is uncertainty, never a valid new fact."""
    signatures = []
    for s in re.split(r"(?<=[.!?])\s+|\n+", t):
        mentions = list(al.legacy.PAT["posture"].finditer(s))
        if not mentions:
            continue
        parsed = BIND.findall(s)
        if len(mentions) != len(parsed) or QUALIFY.search(s) or al.QUOTE.search(s):
            return None
        for who, what in parsed:
            if who in ("She", "He", "It", "They", "We", "You", "I", "That", "The"):
                return None
            signatures.append((who, FAMILIES[what]))
    return sorted(signatures)


def state_risk(a, b):
    if a == b:
        return False
    left = state_signature(a)
    right = state_signature(b)
    return left is None or right is None or left != right


def state_regions(a, b, info):
    """Rollback all possibly affected state-bearing sentences, then re-evaluate."""
    found = set()
    if not state_risk(a, b):
        return found
    for t, side in ((a, 0), (b, 1)):
        ends = al.sentence_ends(t)
        ranges = [
            (lo, hi) for lo, hi in zip(ends, ends[1:]) if al.legacy.PAT["posture"].search(t[lo:hi])
        ]
        for g in info["groups"]:
            if any(al.overlap(info["patches"][n][side], r) for n in g["atoms"] for r in ranges):
                found.add(g["id"])
    return found


def render(a, b, info, policy):
    keep = set(range(len(info["groups"])))
    if policy == "unchanged":
        keep.clear()
    elif policy in ("literal", "typed"):
        if al.legacy.inspect(a, b)[policy]["action"] != "allow":
            keep.clear()
    elif policy == "warned_groups":
        keep -= {g["id"] for g in info["groups"] if g["dedup"]}
    elif policy == RULE:
        keep -= state_regions(a, b, info)
    else:
        require(policy == "release", "Unknown constraint")
    scene = al.assemble(a, b, info, keep)
    if policy == RULE and state_risk(a, scene["text"]):
        return {
            "text": a,
            "status": "unresolved",
            "retained": [],
            "checked_seams": scene["checked_seams"],
        }
    return scene


def observation():
    """Derive one coarse historical counter and a reviewed subtype without exporting prose."""
    allocation = prior("allocation")["cases"]
    pred = prior("predictions")["items"]
    audit = prior("source-audit")
    meta = one(c for c in allocation if audit[c["id"]]["relation"] == "posture")
    idx = allocation.index(meta)
    j = pred[idx]
    require(
        meta["id"] == j["id"]
        and meta["output"] == j["revision"]
        and re.fullmatch(
            r"campaigns/sprint-\d{6}/round-000001/[a-z_]+/evaluations/dev/edit-[a-f0-9]{64}\.json",
            meta["receipt"],
        ),
        "Unexpected historical reference",
    )
    historic = json.loads(local(AREA, "codex-sprint-01/" + meta["receipt"]).read_bytes())
    receipt = historic.pop("receipt")
    require(
        receipt == digest(historic)
        and historic["task"] == meta["group"]
        and digest(historic["result"]["rewritten_text"]) == meta["output"],
        "Different receipt",
    )
    counts = diagnostics({meta["group"]: historic})["fidelity_failures"]["introduced"]
    annotation = audit[j["id"]]
    cues = {
        x["family"]
        for x in j["output"]["typed"]["alerts"]
        if al.overlap(x["source"], annotation["D"]) or al.overlap(x["revision"], annotation["R"])
    }
    require(counts == {"action": 1} and "posture" in cues, "Unverified diagnostic")
    return {
        "coarse": counts,
        "region_cues": sorted(cues),
        "reviewed_subtype": "posture",
        "source_receipt": receipt,
        "annotation_digest": digest(annotation),
        "judgment": "diagnostic_only",
    }


def make_record(data, family, cue, lesson, component, verdict="hurt"):
    citation = digest(data)[:20]
    entry = memory._lesson(cue, lesson, [citation], verdict, "medium", component)
    checked = memory._checked_lesson(entry, {citation})
    return {
        "id": digest([data, checked]),
        "citations": [{"id": citation, "family": family}],
        "lessons": [checked],
    }


def lessons(obs, screen):
    out = []
    if obs["reviewed_subtype"] == "posture" and "posture" in obs["region_cues"]:
        out.append(
            make_record(
                obs,
                "hybrid",
                "Restaging can remove a supported body state",
                "Compare the named participant and posture in scope. Restore the affected dependency group and inspect both joins. Unknown bindings require review.",
                RULE,
            )
        )
    if not screen["warning_filter"]:
        out.append(
            make_record(
                screen["ranking"],
                "algorithmic",
                "Many warnings compete for attention",
                "Compare selection to the largest change and matched random choices. A family warning cannot by itself decide a meaning change.",
                "question_selection",
            )
        )
    if screen["traps"]:
        out.append(
            make_record(
                screen["traps"],
                "algorithmic",
                "Repeated words can do work",
                "Before cutting an echo check whether count, speaker or voice carries a distinct function. Require a survivor and a negative control.",
                "editorial_exception",
            )
        )
    return out


def retrieve(records):
    """Host-only memory.retrieve with explicit records uses no store file."""
    return memory.retrieve(None, "hybrid", 3, records=records)


def constraints(retrieved, canonical):
    allowed = {item["hash"]: item for item in retrieve(canonical)}
    require(all(allowed.get(r["hash"]) == r for r in retrieved), "Unverified lesson")
    return [RULE] if any(x["component"] == RULE for x in retrieved) else []


def propose(queue, records):
    """Finite host programs. Text-free cues can select only a checked component."""
    action = constraints(retrieve(records), records)
    return [{"program": "release", "calls": 0, "composed": False}] + [
        {"program": g, "calls": 0, "composed": True}
        for g in action
        if queue.get("state_opportunities", 0) > 0
    ]


def queue(screen, opportunities, *, verified_humans=0, attempts=0, granted=False):
    """Rank research questions, never launch or change budgets."""
    require(
        type(verified_humans) is int
        and verified_humans >= 0
        and type(attempts) is int
        and attempts >= 0,
        "Invalid counters",
    )
    items = []
    if opportunities:
        items.append(("fidelity-checker", "replay_role_binding", 0, True))
    if screen["traps"]:
        items.append(("passage-selector", "acquire_exception_pairs", 0, False))
    if not verified_humans:
        items.append(("alternative-ranker", "await_blind_preferences", 0, False))
    if not screen["warning_filter"]:
        items.append(("partial-recovery", "measure_all_groups", 36, granted and attempts >= 36))
    items.append(
        ("routing", "compare_representation_and_permission", 60, granted and attempts >= 60)
    )
    order = scheduler.revision_schedule(slots=sum(scheduler.INITIAL.values()), writer_cap=0)
    options = []
    for method, task, calls, ready in items:
        slot = next(s for s in order["slots"] if s["approach"] == method)
        options.append(
            {
                "slot": slot,
                "task": task,
                "ceiling": calls,
                "evidence_or_budget_ready": ready,
                "automatic_execution": bool(task == "replay_role_binding" and ready),
                "official": False,
            }
        )
    return options


def record_snapshot(assignment, case_ids):
    """Use the existing exploratory schedule. Never grant a quality score to these probes."""
    require(
        assignment["automatic_execution"]
        and not assignment["official"]
        and not assignment["ceiling"],
        "No authority for this role",
    )
    temp = {}
    trial = {
        "assigned_tasks": ["main4/invented-" + str(k) for k in case_ids],
        "rows": [],
        "stage": "mechanism_only",
        "metrics": {},
    }
    scheduler.record(temp, [assignment["slot"]], [trial], verified=False, research_only=True)
    require(set(temp) == {"exploratory_schedule"}, "Official schedule was touched")
    return temp


def policy_decision(metrics):
    enough = (
        metrics["prevented"] >= 2 and metrics["benign_preserved"] >= 3 and metrics["cleanups"] == 8
    )
    return {
        "repeat_on_independent_sources": enough,
        "mechanical_harms_remaining": 4 - metrics["prevented"],
        "literary_effect": None,
        "automatic_release": False,
        "promotion": False,
    }
