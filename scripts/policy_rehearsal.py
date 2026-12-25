"""Offline Phase 3 integration exercise. Only synthetic bodies and simulated votes."""

import json
import re
import tempfile
from collections import Counter
from pathlib import Path

from sandbox.edit_policy import select_edits, source_id
from scripts import research_policy as policy
from scripts import research_schedule, story_contract
from scripts.prose_common import read_json, write_json
from scripts.prose_reward import DIMENSIONS, independent_result
from scripts.provisional_seed import revision
from scripts.research_cases import (
    ZERO,
    digest,
    inventory,
    local,
    prior_exposure,
    reserve_panels,
)
from scripts.research_ledger import transaction

CAPS = {"writer": 5, "judge": 25, "repair": 0, "research": 0}
SETTINGS = {
    "writer": "synthetic",
    "judge": "synthetic-x2",
    "template": revision.VERSION,
    "seed": 0,
    "temperature": 0.9,
    "cache": "none",
    "editor": "baseline",
    "calls": 1,
}
NAMES = [
    "Ada",
    "Bea",
    "Cleo",
    "Dana",
    "Eve",
    "Fran",
    "Gia",
    "Hana",
    "Isa",
    "Jade",
    "Kira",
    "Lana",
    "May",
    "Nina",
    "Opal",
    "Pia",
    "Quinn",
    "Rosa",
    "Sara",
    "Tess",
    "Uma",
    "Val",
    "Wren",
    "Xia",
    "Yara",
    "Zoe",
]
OBJECTS = [
    "crane",
    "kite",
    "gull",
    "sail",
    "cloud",
    "eagle",
    "moon",
    "balloon",
    "plane",
    "star",
    "drone",
    "hawk",
]


def fixture(index):
    name = NAMES[index % len(NAMES)]
    subject = OBJECTS[index % len(OBJECTS)]
    return (
        f"{name} watched the {subject} moving slowly over the narrow strip of yellow sand.",
        f"{name} watched as the {subject} drifted slowly above the thin ribbon of yellow sand.",
    )


def probe(editor, index):
    from scripts.evolution import _edit_ratio

    draft, body = fixture(index)
    spans, prompt, _ = revision.request(draft, selection=editor)
    row = {
        "status": "no_target",
        "gate": None,
        "edit": 0.0,
        "copied": False,
        "delta": None,
        "win": None,
        "protected": False,
        "cost": dict.fromkeys(policy.RESOURCES, 0),
    }
    if not spans:
        return row
    assert json.loads(prompt.split("\n\n")[-1])["ai_draft"] == draft
    row["cost"]["writer"] = 1
    answer = "[P1] " + body
    assert revision.parse(answer, spans)[0] == "complete"
    edits = [
        {
            "start": a,
            "end": b,
            "text": t,
            "source_id": source_id(draft, a, b),
            "weakness": 0.8,
            "gain": 0.8,
            "risk": 0.1,
            "origin": "writer",
            "call_index": 1,
        }
        for (a, b), t in zip(spans, revision.parse(answer, spans)[1], strict=True)
    ]
    output = select_edits(draft, edits, policy="revision")["rewritten_text"]
    row.update(edit=_edit_ratio(draft, output), status="veto")
    if row["edit"] >= 0.03 and output == body:
        # Fixed mock fidelity pass and identical two-vote means. No literary gain.
        score = independent_result(dict.fromkeys(DIMENSIONS, 4), dict.fromkeys(DIMENSIONS, 4))
        row.update(status="judged", gate="passed", delta=score["delta"], win=score["material_win"])
        row["cost"]["judge"] = 5
    return row


def freeze(path, value):
    if not path.exists():
        write_json(path, value)
    if digest(read_json(path)) != digest(value):
        raise ValueError("Frozen experiment changed")


def simulate(root):
    active = policy.BASE
    observation = {"reason": "copy", "count": 6, "origin": "synthetic prior"}
    observations = [observation]
    trace = []
    retired = set()
    # Bind every panel before either arm runs. Replaying cannot move cases between stages.
    reserve = [digest(fixture(i)) for i in range(10, 13)]
    freeze(root / "panels.json", {"reserve": reserve, "order": [digest(fixture(i)) for i in range(25)]})
    for index, stage in enumerate(("screen", "screen", "confirm", "monitor", "monitor")):
        if stage == "screen":
            decision = policy.propose_successor(active, observations, CAPS, retired=retired)
        n = decision["confirm"] if stage == "confirm" else 5
        panel = list(range(5 * index, 5 * index + n))
        keys = [digest(fixture(i)) for i in panel]
        snapshot = {
            "settings": SETTINGS,
            "caps": CAPS,
            "memory": policy.filtered(observations),
            "panel": keys,
            "reserve": reserve,
        }
        branches = policy.fork_trial(active, decision, snapshot)
        trial = f"trial-{index}"
        folder = root / trial
        freeze(
            folder / "prediction.json",
            {
                "decision": decision,
                "snapshot": snapshot,
                "editors": {k: v["policy"] for k, v in branches.items()},
            },
        )
        for arm, branch in branches.items():
            selector = branch["policy"]["selection"]
            control = revision.request("Quiet.", selection=selector)[0]
            branch.update(
                rows={},
                control="unavailable" if control else "local_abstention",
                verified=True,
                unsafe=False,
            )
            outcomes = {}
            for key, i in zip(keys, panel):
                if branch["retired"]:
                    row = {
                        "status": "skipped",
                        "delta": None,
                        "win": None,
                        "protected": False,
                        "cost": dict.fromkeys(policy.RESOURCES, 0),
                    }
                else:
                    row = probe(selector, i)
                    outcomes[key] = "useful" if row["status"] == "judged" else row["status"]
                branch["rows"][key] = row
                if arm == "challenger" and stage == "screen":
                    research_schedule.retire_hypothesis(
                        branch,
                        digest(decision),
                        keys,
                        outcomes,
                        required=decision["gain"],
                        terminal=None,
                        retry="new target selection evidence",
                    )
            freeze(folder / (arm + ".json"), branch)
        result = policy.compare(branches, keys, decision, stage)
        action = policy.commit_or_restore(
            root, trial, decision, result, fresh=stage == "confirm" and keys == snapshot["reserve"]
        )
        trace.append(
            {
                "trial": trial,
                "stage": stage,
                "action": action,
                "reason": observation["reason"],
                "outcome": read_json(root / "policy.json")["history"][trial]["reason"],
                "citation": decision["citation"],
                "selection": decision["selection"],
                "version": digest(branches["challenger"]["policy"])[:12],
                "assigned": n,
                "base": len(result["base"]["useful"]),
                "challenger": len(result["challenger"]["useful"]),
                "remaining": decision["confirm"] if action == "confirm" else 0,
                "costs": {arm: result[arm]["costs"] for arm in branches},
            }
        )
        if branches["challenger"]["retired"]:
            retired.add(decision["selection"])
            rejected = branches["challenger"]["retired"][digest(decision)]
            failures = Counter(
                value for value in rejected["counterevidence"].values() if value in policy.FAILURES
            )
            reason, count = failures.most_common(1)[0]
            observation = {"reason": reason, "count": count, "origin": digest(result)}
            observations.append(observation)
    state = read_json(root / "policy.json")
    descendant = policy.propose_successor(state["current"], observations, CAPS, retired=retired)
    freeze(root / "descendant.json", descendant)
    if [t["action"] for t in trace] != ["keep", "confirm", "provisional", "monitor", "retain"] or (
        not descendant
        or descendant["baseline"] != digest(state["current"])
        or descendant["selection"] in retired
    ):
        raise ValueError("Synthetic policy gate failed")
    return {
        "trace": trace,
        "descendant": descendant["selection"],
        "rollback": digest(active)[:12],
        "simulation": True,
        "active": digest(state["current"])[:12],
        "budget": CAPS,
    }


def campaign(adapter, args, dev):
    from scripts import evolution

    name = args.campaign_id or ""
    if (
        not re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", name)
        or not adapter.rewrite_research
        or args.rounds != 1
        or args.workers != 1
        or args.split != "dev"
        or args.continuous
        or not dev
        or adapter.catalog() != dev
    ):
        raise ValueError("Invalid simulation")
    if args.cost_manifest:
        path = args.cost_manifest.absolute()
        if "test" in path.parts or digest(
            read_json(local(Path(path.anchor), path.relative_to(path.anchor)))
        ) != digest(dict(campaign_id=name, **ZERO)):
            raise ValueError("Only zero cost simulation allowed")
    elif not args.dry_run:
        raise ValueError("Missing zero manifest")
    rows = inventory(adapter._scenes, prior_exposure(adapter.root, adapter._scenes))
    panels = reserve_panels(rows)
    path = local(adapter.root, "runs/novel_prose/rewrite-research/" + name)
    code = [
        Path(__file__).parent / (x + ".py")
        for x in (
            "policy_rehearsal",
            "research_policy",
            "research_policy_worker",
            "research_schedule",
            "research_ledger",
            "evolution",
            "provisional_seed/revision",
            "provisional_seed/craft",
        )
    ]
    manifest = {
        "campaign": name,
        "version": "offline-policy-v1",
        "rubric": story_contract.STORY_RUBRIC,
        "identity": story_contract.evaluation_id(dev),
        "code": digest([p.read_text() for p in code]),
        "heldout": [],
        "heldout_status": "unavailable",
        "adoption_allowed": False,
        "exposure": digest(rows),
        "reserved": len(panels["confirmation"]),
        "physical": ZERO,
        "logical": ZERO,
        "exposure_counts": dict(Counter(r["status"] for r in rows.values())),
    }
    if args.resume != path.exists() or args.resume and read_json(local(path, "state.json")) != manifest:
        raise ValueError("Missing or incompatible campaign")
    with tempfile.TemporaryDirectory() as tmp:
        if args.dry_run:
            path = Path(tmp)
        if not args.dry_run and not args.resume:
            path.mkdir(mode=0o700, parents=True, exist_ok=False)
        with transaction(path, "state", manifest) as saved:
            if saved != manifest:
                raise ValueError("Campaign changed")
        folder = local(path, "round-000001")
        import fcntl

        with local(path, "campaign.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            result = evolution.run_round(
                adapter, args, dev, [], folder, {}, "parallel", log_rows=None, queue_review=None
            )
            report = dict(**manifest, policy=result)
            freeze(folder / "report.json", report)
        print(json.dumps(report, sort_keys=True))
    return 0
