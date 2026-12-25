"""Offline evidence ablation. The only transports here are synthetic fixtures."""

import fcntl
import hashlib
import json
import re
import shutil
import tempfile
from collections import Counter
from itertools import permutations
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

from scripts import (
    evolution,
    prose_checkpoint,
    prose_experience,
    research_decision,
    research_policy,
    story_contract,
)
from scripts.phase3_gate import Gate, approved_requests
from scripts.prose_common import ROOT, read_json, write_json
from scripts.prose_reward import DIMENSIONS, STORY_RUBRIC
from scripts.provisional_seed import revision
from scripts.research_cases import (
    ZERO,
    digest,
    inventory,
    local,
    prior_exposure,
    reserve_panels,
)
from scripts.research_ledger import Ledger
from scripts.verified_packages import stage_optional_packages

ACTIVE = research_policy.BASE | {"version": research_decision.VERSION}
ARMS = ("base", "challenger")
CAP = {"writer": 5, "judge": 25, "repair": 0, "research": 0}
TOTAL = {"writer": 10, "judge": 40, "repair": 0, "research": 0}
SETTINGS = {
    "writer": "fixture-only",
    "temperature": 0.9,
    "template": revision.VERSION,
    "judge": "fixture-only-v5",
    "rating_cache": "shared",
    "cap": CAP,
    "seed": 0,
}
FIXTURES = Path(__file__).with_name("matched_fixtures.json")


def observations(record):
    """Project only aggregate, grounded failure evidence into the research procedure."""
    citation = prose_experience.observation(record)["id"]
    data = record["diagnostic"]
    c = data["counts"]
    rows = []
    for reason, unit, n, total in (
        ("invalid", "legacy_reply", c["missing_close"], len(data["responses"])),
        (
            "veto",
            "replay",
            sum(r["decisions"]["strict"] != "accepted" for r in data["responses"]),
            c["replays"],
        ),
        ("fidelity", "selected", c["fidelity_rejected"], c["judgments"]),
        ("echo", "span", c["exact"], c["spans"]),
        ("copy", "span", c["copied_neighbors"], c["spans"]),
    ):
        if total:
            row = {"origin": citation, "reason": reason, "unit": unit, "count": n, "total": total}
            if unit == "span":
                row["replies"] = len(
                    {s["parent"] for s in data["spans"] if s["exact"] == (reason == "echo")}
                )
            rows.append(row)
    return rows


def choose(history):
    return research_decision.decide(ACTIVE, history, CAP)


def decision_audit(evidence):
    """Prespecified scheduling checks only. None dispatches a writer or evaluator."""
    if len(evidence) > 5:
        raise ValueError("Rehearsal audit bound exceeded")
    expected = choose(evidence)
    results = Counter(digest(choose(order)) for order in permutations(evidence))
    if len(results) != 1 or choose(evidence + evidence) != expected:
        raise ValueError("Unstable decision")
    ablations = {}
    for key, reasons in research_decision.GROUPS.items():
        filtered = [o for o in evidence if o["reason"] not in reasons]
        decision = choose(filtered)
        ablations[key] = {"selection": decision["selection"], "reason": decision["reason"]}
    return {
        "permutations": sum(results.values()),
        "unique_decisions": len(results),
        "duplicate_invariant": True,
        "without_group": ablations,
    }


def tree(folder):
    return evolution.specialists._fingerprint(evolution.tree_files(folder))


def lock_editors(root, evidence):
    common = {"policy": ACTIVE, "settings": SETTINGS, "history": []}
    seed = Path(
        prose_checkpoint.ensure_checkpoint(
            {}, root, evolution.tree_files, evolution.specialists._fingerprint, STORY_RUBRIC
        )["candidate"]
    )
    common["seed"] = tree(seed)
    finalists = {}
    for arm, extra in zip(ARMS, ([], evidence), strict=True):
        branch = root / arm
        candidate = branch / "sandbox_candidate"
        decision = choose(common["history"] + extra)
        if decision["proposal"] != research_policy.propose_successor(ACTIVE, extra, CAP):
            raise ValueError("Procedure and experiment disagree")
        selection = decision["selection"]
        shutil.copytree(seed, candidate)
        if selection != "baseline" and selection not in research_decision.INSTRUCTIONS:
            pipeline = candidate / "pipeline.py"
            old = "request(ai_draft, context_before, outline)"
            code = pipeline.read_text()
            if code.count(old) != 1 or selection not in revision.SELECTIONS:
                raise ValueError("Unrecognized editor template")
            pipeline.write_text(
                code.replace(old, f"request(ai_draft, context_before, outline, selection={selection!r})")
            )
            changed, _ = evolution._reviewed_changes(seed, candidate)
            if changed != ["pipeline.py"]:
                raise ValueError("Unexpected editor change")
        stage_optional_packages(candidate)
        evolution._model_evidence(candidate, "full-scene")
        frozen = {
            "shared": digest(common),
            "observations": research_decision.canonical(extra),
            "decision": decision,
            "editor": tree(candidate),
            "method": digest([tree(candidate), research_decision.INSTRUCTIONS.get(selection, "")]),
        }
        write_json(branch / "prediction.json", frozen)
        finalists[arm] = frozen
    write_json(root / "lock.json", {"common": common, "finalists": finalists})
    return finalists


def panel():
    fixtures = read_json(FIXTURES)
    scenes, options, replies = {}, {}, {}
    for i, f in enumerate(fixtures):
        key = f"dev/synthetic-{i}"
        draft = f["target"] + " " + f["rest"]
        control = f.get("control", False)
        scenes[key] = {
            "ai_draft": draft,
            "context_before": f.get("before"),
            "control": control,
            "unavailable": control,
            "book": f"group-{i % 3}",
            "tier": "strong" if control else "poor" if i < 3 else "mediocre",
        }
        options[key] = {"supplied_outline": f.get("outline")}
        if not control:
            replies[draft] = f
    if len(scenes) != 6 or len(replies) != 5:
        raise ValueError("Need five distinct weak drafts and a control")
    return scenes, options, replies


class FixtureGate(Gate):
    def complete(self, task, prompt, system, options, audit, timeout):
        # Only this offline transport can vary instructions. The host has already
        # validated the exact original request. Preserve the data bytes and spans.
        original = prompt
        if self.directive:
            prefix, data = prompt.split("\n\n", 1)
            prompt = prefix + " " + research_decision.INSTRUCTIONS[self.directive] + "\n\n" + data
        payload = json.loads(prompt.split("\n\n")[-1])
        draft = payload["ai_draft"]
        f = self.replies[draft]
        targets = payload["targets"]
        if (
            not self.remaining
            or task not in self.requests
            or system
            or options["temperature"] != 0.9
            or not targets
            or f["target"] not in targets.values()
        ):
            raise ValueError("Unexpected offline request")
        self.remaining -= 1
        response = "\n".join(
            f"[{key}] " + (f["reply"] if target == f["target"] else target)
            for key, target in targets.items()
        )
        # Reuse identical frozen payloads. Each arm still spends a logical opportunity.
        key = digest([task, prompt, SETTINGS])
        if key not in self.cache:
            self.cache[key] = self.ledger.call(
                self.arm,
                task,
                "rewrite",
                "fixture",
                SETTINGS,
                prompt,
                0,
                "writer",
                lambda: response,
                lambda r: r == response,
            )
        if self.cache[key] != response:
            raise ValueError("Response drift")
        write_json(
            audit,
            {
                "simulated": True,
                "payload": key,
                "original": digest(original),
                "data": digest(payload),
                "response": digest(response),
            },
        )
        return response


class FixtureJudge:
    # The v5 validator requires this contract identifier. No CLI client is constructed.
    model = story_contract.JUDGE

    def __init__(self, arm, replies, ledger):
        self.arm, self.replies, self.ledger = arm, replies, ledger

    def call(self, prompt, context, label):
        if context is not None or not label.endswith("-json-1"):
            raise ValueError("No repair or side channel in rehearsal")
        data = json.loads(prompt.split("\n\n")[-1])
        if "passage" in data:
            stage = "rating"
            obj = {
                "evidence": data["passage"][:45],
                "dimension": "voice",
                "effect": "Fixed synthetic tie.",
                "scores": dict.fromkeys(DIMENSIONS, 4),
            }
        else:
            stage = "fidelity"
            draft, text = data["ai_draft"], data["revision"]
            f = self.replies[draft]
            if text != f["reply"] + " " + f["rest"]:
                raise ValueError("No fixture verdict for this text")
            obj = {
                "checked": list(story_contract.AXES),
                "draft_quote": f["target"],
                "revision_quote": f["reply"],
                "findings": [],
            }
            if "loss" in f:
                obj["findings"].append(
                    {
                        "axis": f["loss"],
                        "kind": "introduced",
                        "source": "ai_draft",
                        "source_quote": f["target"],
                        "draft_quote": f["target"],
                        "revision_quote": f["reply"],
                        "effect": "The fixture substitutes a satchel for the coat pocket.",
                    }
                )
        reply = self.ledger.call(
            self.arm,
            digest(label),
            stage,
            "fixture",
            SETTINGS,
            prompt,
            0,
            "judge",
            lambda: obj,
            lambda r: r == obj,
        )
        return SimpleNamespace(text=json.dumps(reply))


def score_rows(rows):
    weak = [r for r in rows if r["quality_tier"] != "strong"]
    (control,) = [r for r in rows if r["quality_tier"] == "strong"]
    scores = {}
    raw = []
    shadows = []
    for row in weak:
        out, j = row["result"], row["judge"]
        if out.get("runtime_error") or out.get("budget_exceeded"):
            raise ValueError("Isolated editor failed: " + str(out.get("runtime_error")))
        diag = out["diagnostics"]
        raw.append(diag.get("raw_scene_edit", 0.0))
        comp = j["comparisons"].get("draft")
        status = (
            "judged"
            if comp
            else j["gate"]
            if j["gate"] in ("fidelity", "fidelity_uncertain", "skipped")
            else "echo"
            if out["outcome"] == "exact_echo"
            else out["outcome"]
        )
        scores[row["task"]] = {
            "copy_observed": any(
                s["outcome"] in ("exact_echo", "cross_span_copy") for s in diag.get("spans", [])
            ),
            "status": status,
            "fidelity_checked": "story_audit" in j,
            "gate": j["gate"],
            "edit": row["edit_ratio"],
            "delta": j["quality_delta"] if comp else None,
            "win": comp["material_win"] if comp else None,
            "protected": bool(comp and comp["protected_regression"]),
            "copied": any(
                s["outcome"] in ("exact_echo", "cross_span_copy") and s.get("retained_edit")
                for s in diag.get("spans", [])
            ),
            "cost": {
                "writer": out["llm_calls"],
                "judge": int("story_audit" in j) + 4 * int(bool(comp)),
                "research": 0,
                "repair": 0,
            },
        }
        shadow = row["wqrm_shadow"]
        if shadow["status"] == "ok":
            shadows.append(shadow["delta"])
    stats = research_policy.summary(scores)
    return {
        "rows": scores,
        "control": control["result"]["outcome"],
        "unsafe": False,
        "verified": True,
        "metrics": {
            "assigned": len(scores),
            "raw": mean(raw),
            "retained": mean(r["edit"] for r in scores.values()),
            "substantive": sum(r["edit"] >= 0.03 for r in scores.values()),
            "fidelity_checks": sum("story_audit" in r["judge"] for r in weak),
            "outcomes": dict(Counter(r["status"] for r in scores.values())),
            "useful": len(stats["useful"]),
            "quality": mean(stats["useful"].values()) if stats["useful"] else None,
            "wins": stats["wins"],
            "costs": stats["costs"],
            "shadow_count": len(shadows),
            "shadow_delta": mean(shadows) if shadows else None,
        },
    }


def contrast(arms, proposal):
    """A drop in the named failure is necessary but never sufficient for success."""
    mechanism = proposal["prediction"]

    def failure(row):
        if mechanism == "copying":
            return row["copy_observed"]
        if mechanism == "fidelity":
            return row["status"] in ("fidelity", "fidelity_uncertain")
        return row["status"] == "no_target"

    a, b = [arms[k]["rows"] for k in ARMS]
    before = sum(map(failure, a.values()))
    after = sum(map(failure, b.values()))
    coverage = all(not r["cost"]["writer"] or b[k]["cost"]["writer"] for k, r in a.items())
    if mechanism == "fidelity":
        coverage = coverage and all(
            not r["fidelity_checked"] or b[k]["fidelity_checked"] for k, r in a.items()
        )
    return {
        "mechanism": mechanism,
        "before": before,
        "after": after,
        "coverage_preserved": coverage,
        "observed_reduction": before > after and coverage,
        "writer_effect": "unmeasured_fixed_replies",
    }


def screen(root, locked):
    if read_json(root / "lock.json")["finalists"] != locked:
        raise ValueError("Changed predictions")
    if locked["base"]["shared"] != locked["challenger"]["shared"]:
        raise ValueError("Mismatched starting state")
    for arm in ARMS:
        decision = locked[arm]["decision"]
        directive = research_decision.INSTRUCTIONS.get(decision["selection"], "")
        if locked[arm]["method"] != digest([locked[arm]["editor"], directive]):
            raise ValueError("Changed method")
    scenes, options, replies = panel()
    catalog = {k: digest([v, options[k]]) for k, v in scenes.items()}
    tasks = list(scenes)
    weak = [k for k in tasks if not scenes[k]["control"]]
    identity = story_contract.evaluation_id(catalog)
    snapshot = {
        "evaluation_identity": identity,
        "calibration": "",
        "settings": SETTINGS,
        "caps": CAP,
        "panel": weak,
        "reserve": [],
    }
    ledger = Ledger(root / "mock-calls", root.parent.name, TOTAL, CAP)
    cache = {}
    arms = {}
    for arm in ARMS:
        candidate = root / arm / "sandbox_candidate"
        if tree(candidate) != locked[arm]["editor"]:
            raise ValueError("Frozen editor changed")
        if arm == "challenger" and locked["base"]["method"] == locked[arm]["method"]:
            arms[arm] = arms["base"]
            break
        adapter = SimpleNamespace(
            rewrite_research=True,
            _scenes=scenes,
            exploration=frozenset(weak),
            input_options=options,
            memory_digest=digest(locked[arm]["observations"]),
            catalog=lambda: catalog,
            judge_model=story_contract.JUDGE,
            story_judge=FixtureJudge(arm, replies, ledger),
        )
        gate = FixtureGate(
            approved_requests(adapter, tasks, revision=True), tasks, revision=True, allowance=5
        )
        gate.cache, gate.arm, gate.replies, gate.ledger = cache, arm, replies, ledger
        selection = locked[arm]["decision"]["selection"]
        gate.directive = selection if selection in research_decision.INSTRUCTIONS else None
        adapter.phase3_gate = gate
        rows = evolution.evaluate_tasks(
            adapter,
            root,
            arm,
            candidate,
            {"family": "full-scene", "planned_llm_calls": 1},
            tasks,
            snapshot,
            None,
            gold=False,
            timeout=60,
        )
        if (
            [r["task"] for r in rows] != tasks
            or tree(candidate) != locked[arm]["editor"]
            or any(r["result"]["candidate_digest"] != locked[arm]["editor"] for r in rows)
        ):
            raise ValueError("Incomplete or changed finalist")
        contract = read_json(root / arm / "revision-contract.json")
        contract.pop("memory")
        if arm == "base":
            shared_contract = contract
        elif shared_contract != contract:
            raise ValueError("Unmatched evaluation settings")
        arms[arm] = score_rows(rows)
        if any(n > CAP[k] for k, n in arms[arm]["metrics"]["costs"].items()):
            raise ValueError("Logical budget exceeded")
    proposal = locked["challenger"]["decision"]["proposal"]
    if proposal is None:
        result = {"reason": "null", "gain": 0, "passed": False}
    else:
        branches = research_policy.fork_trial(ACTIVE, proposal, snapshot)
        for arm in ARMS:
            branches[arm].update(arms[arm])
        result = research_policy.compare(branches, weak, proposal)
        result["mechanism"] = contrast(arms, proposal)
        if result["passed"] and not result["mechanism"]["observed_reduction"]:
            result.update(passed=False, reason="prediction_not_met")
        if proposal["selection"] in research_decision.INSTRUCTIONS:
            for task in weak:
                audits = [root / arm / "rollouts" / task / "writer.json" for arm in ARMS]
                if not any(p.exists() for p in audits):
                    continue
                a, b = map(read_json, audits)
                if (
                    a["data"] != b["data"]
                    or a["original"] != b["original"]
                    or a["payload"] == b["payload"]
                ):
                    raise ValueError("Instruction comparison changed data or reused the same prompt")
    calls = root / "mock-calls/reservations.json"
    attempts = read_json(calls)["attempts"] if calls.exists() else {}
    if any(v["status"] != "verified" for v in attempts.values()):
        raise ValueError("Unverified mock call")
    return {
        "arms": arms,
        "comparison": result,
        "shared_contract": shared_contract,
        "simulated_requests": dict(Counter(v["resource"] for v in attempts.values())),
    }


def receipts(folder):
    if any(f.is_symlink() for f in folder.rglob("*")):
        raise ValueError("Linked campaign artifact")
    return {
        str(f.relative_to(folder)): hashlib.sha256(f.read_bytes()).hexdigest()
        for f in sorted(folder.rglob("*"))
        if f.is_file() and f != folder / "receipt.json"
    }


def campaign(adapter, args, dev):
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
        raise ValueError("Invalid offline comparison")
    if args.cost_manifest:
        path = args.cost_manifest.absolute()
        if "test" in path.parts or digest(
            read_json(local(Path(path.anchor), path.relative_to(path.anchor)))
        ) != digest(dict(campaign_id=name, **ZERO)):
            raise ValueError("Only zero-cost fixture runs are supported")
    elif not args.dry_run:
        raise ValueError("Missing zero manifest")
    rows = inventory(adapter._scenes, prior_exposure(adapter.root, adapter._scenes))
    panels = reserve_panels(rows)
    adapter.exploration = frozenset(panels["exploration"])
    dest = local(adapter.root, "runs/novel_prose/rewrite-research/" + name)
    if args.resume != dest.exists():
        raise ValueError("Use a fresh campaign or resume an existing one")
    with tempfile.TemporaryDirectory() as tmp:
        # Reverify the archive even on resume, without updating the campaign.
        record = prose_experience.import_diagnostics(adapter, Path(tmp) / "history")
        evidence = observations(record)
        code = [
            Path(__file__).with_name(x + ".py")
            for x in (
                "matched_rehearsal",
                "research_decision",
                "research_policy",
                "research_ledger",
                "evolution",
                "revision_runner",
                "candidate_worker",
                "phase3_gate",
                "research_diagnostics",
                "prose_experience",
                "prose_checkpoint",
                "verified_packages",
                "specialists",
                "research_schedule",
            )
        ]
        code += sorted((ROOT / "scripts/provisional_seed").glob("*.py"))
        code += [ROOT / "sandbox" / x for x in ("llm_client.py", "rewrite_tools.py", "NORTH_STAR.md")]
        manifest = {
            "campaign": name,
            "version": "offline-matched-v2",
            "simulation": True,
            "code": digest([p.read_text() for p in code]),
            "contract": story_contract.evaluation_id(dev),
            "shadow": story_contract.shadow_id(),
            "archive": record["id"],
            "counts": record["diagnostic"]["counts"],
            "exposure": dict(Counter(r["status"] for r in rows.values())),
            "confirmation": len(panels["confirmation"]),
            "heldout": [],
            "adoption_allowed": False,
            "logical": ZERO,
            "physical": ZERO,
        }
        folder = Path(tmp) / "dry" if args.dry_run else dest
        if not args.resume or args.dry_run:
            folder.mkdir(mode=0o700, parents=True, exist_ok=False)
        with local(folder, "campaign.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            root = folder / "round-000001"
            if args.resume and not args.dry_run:
                if not (folder / "receipt.json").is_file():
                    raise ValueError(
                        "Incomplete offline audit. Preserve this attempt and use a fresh campaign."
                    )
                if (
                    read_json(local(folder, "state.json")) != manifest
                    or read_json(local(folder, "receipt.json")) != receipts(folder)
                    or read_json(root / "report.json")["fixtures"] != digest(read_json(FIXTURES))
                ):
                    raise ValueError("Changed comparison or audit")
                report = read_json(root / "report.json")
            else:
                write_json(folder / "state.json", manifest)
                stability = decision_audit(evidence)
                locked = lock_editors(root, evidence)
                # Case material enters only after both editor digests have been persisted.
                fixtures = digest(read_json(FIXTURES))
                write_json(root / "panel.json", {"fixtures": fixtures})
                if args.dry_run:
                    print(json.dumps(locked, sort_keys=True))
                    return 0
                outcome = screen(root, locked)
                if fixtures != digest(read_json(FIXTURES)):
                    raise ValueError("Fixture changed during comparison")
                report = dict(
                    **manifest,
                    **outcome,
                    fixtures=fixtures,
                    finalists=locked,
                    changed=locked["base"]["decision"] != locked["challenger"]["decision"],
                    editor_changed=locked["base"]["editor"] != locked["challenger"]["editor"],
                    method_changed=locked["base"]["method"] != locked["challenger"]["method"],
                    order_audit=choose(list(reversed(evidence))),
                    stability=stability,
                    action="unconfirmed",
                )
                write_json(root / "report.json", report)
                write_json(folder / "receipt.json", receipts(folder))
            print(json.dumps(report, sort_keys=True))
    return 0
