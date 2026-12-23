"""Dev-only evidence, scheduled compositions and matched component removal trials."""
import hashlib
import itertools
import shutil
from pathlib import Path

from scripts.prose_common import SANDBOX, read_json, write_json
from scripts.prose_reward import RUBRIC_VERSION


def _fingerprint(files):
    digest = hashlib.sha256()
    for name, path in sorted(files.items()):
        digest.update(name.encode() + b"\0")
        with path.open("rb") as stream:
            digest.update(hashlib.file_digest(stream, "sha256").digest())
    return digest.hexdigest()


def _evidence(row, draft=None):
    """Only credit a quoted difference that intersects the actual changed span."""
    comparison = row["judge"].get("comparisons", {}).get("draft", {})
    if not comparison.get("wins") or comparison.get("protected_regression") or comparison.get("tradeoff_acceptable") is False or (comparison.get("losses") and "tradeoff_acceptable" not in comparison):
        return []
    text = row["result"]["rewritten_text"]
    matches = []
    for vote in comparison["votes"]:
        side = vote["candidate_side"]
        for item in vote["evidence"]:
            axis = item["dimension"]
            if axis not in comparison["wins"] or vote["dimensions"][axis] * (1 if side == "A" else -1) <= 0:
                continue
            quote = item[side]
            if text.count(quote) != 1 or (draft is not None and quote in draft):
                continue
            offset = text.index(quote)
            shift = 0
            for span in row["result"].get("spans", []):
                start = span["start"] + shift
                end = start + span["replacement_length"]
                if offset < end and offset + len(quote) > start:
                    matches.append({"dimension": axis, "start": span["start"], "end": span["end"]})
                shift = end - span["end"]
    return matches


def retain(state, trial, namespace, tree_files, *, scene=None):
    spec = trial["spec"]
    if not spec.get("specialist") or not trial.get("candidate") or not trial["metrics"]["diversity_passed"]:
        return
    if spec.get("support_role") and not (trial["metrics"].get("support_pairs", 0)
                                          and trial["metrics"].get("support_paired_delta", 0) > 0):
        return
    if trial["metrics"].get("incomplete") or any(
            r["judge"]["gate"] in ("skipped", "unjudged") for r in trial["rows"]):
        return
    wins, failures = [], []
    for row in trial["rows"]:
        if not row["task"].startswith("dev/"):
            continue
        verdict = row["judge"]
        if verdict["gate"] != "passed" or verdict.get("quality_delta", 0) < 0:
            failures.append({"task": row["task"], "gate": verdict["gate"],
                             "delta": verdict.get("quality_delta")})
            continue
        evidence = _evidence(row, scene(row["task"])["ai_draft"] if scene else None)
        if evidence and row["quality_tier"] != "strong":
            wins.append({"task": row["task"], "tier": row["quality_tier"], "evidence": evidence,
                         "delta": verdict["quality_delta"]})
    if not wins:
        return
    candidate = trial["candidate"].resolve()
    files = tree_files(candidate)
    key = f"{namespace}/{trial['key']}"
    state.setdefault("specialists", {})[key] = {
        "id": key, "status": "provisional", "candidate": str(candidate), "digest": _fingerprint(files),
        "bytes": sum(path.stat().st_size for path in files.values()), "family": spec["family"],
        "budget": spec["planned_llm_calls"], "target": spec["target_defect"], "wins": wins,
        "failures": failures, "metrics": trial["metrics"], "rubric": RUBRIC_VERSION,
    }
    trial["spec"]["provisional_id"] = key


def schedule(state, max_bytes):
    """Use one existing refinement slot. Follow a combination with a matched ablation."""
    if state.get("pending_ablation"):
        return state["pending_ablation"]
    library = state.get("specialists", {})
    available = [item for item in library.values() if item["rubric"] == RUBRIC_VERSION
                 and not item["metrics"]["fidelity_failures"] and not item["metrics"]["severe_voice_losses"]
                 and not item["metrics"].get("strong_control_losses")
                 and not item["metrics"].get("protected_regressions")
                 and not item["metrics"].get("fidelity_uncertain")]
    available.sort(key=lambda r: (len(r["failures"]), -len(r["wins"]), r["budget"], r["id"]))
    history = state.get("combinations", {})
    for left, right in itertools.combinations(available, 2):
        if left["digest"] == right["digest"] or left["target"] == right["target"]:
            continue
        if left["budget"] + right["budget"] > 2:
            continue
        if left["bytes"] + right["bytes"] + 65536 > max_bytes:
            continue
        pair = sorted((left["id"], right["id"]))
        if any(entry["pair"] == pair for entry in history.values()):
            continue
        # Retain the stronger or cheaper standalone editor for the matched comparison.
        return {"kind": "combination", "pair": pair, "members": [left["id"], right["id"]]}
    return None


def assemble(folder, plan, library, tree_files):
    candidate = folder / "sandbox_candidate"
    proposal = folder / "proposal.json"
    if proposal.exists():
        spec = read_json(proposal)
        if spec.get("experiment") != plan or _fingerprint(tree_files(candidate)) != spec["digest"]:
            raise ValueError("Saved combination changed")
        return candidate, spec
    if candidate.exists():
        shutil.rmtree(candidate)
    candidate.mkdir(parents=True)
    manifest = {}
    for slot, key in zip(("left", "right"), plan["members"]):
        member = library[key]
        files = tree_files(Path(member["candidate"]))
        if _fingerprint(files) != member["digest"]:
            raise ValueError("Specialist files changed since the qualifying trial")
        manifest[slot] = member["budget"]
        for name, source in files.items():
            if name in {"NORTH_STAR.md", "RESEARCH_LOG.md", "EXPERIMENTS.tsv"}:
                continue
            dest = candidate / slot / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, dest)
    shutil.copy2(SANDBOX / "edit_policy.py", candidate / "edit_policy.py")
    shutil.copy2(Path(__file__).with_name("specialist_pipeline.py"), candidate / "pipeline.py")
    write_json(candidate / "components.json", manifest)
    write_json(candidate / "composition_mode.json", {"mode": "sequential"})
    budget = sum(manifest.values())
    spec = {"experiment": plan, "planned_llm_calls": budget, "edit_policy": RUBRIC_VERSION,
            "family": "prompt" if budget == 2 else "hybrid" if budget else "algorithmic",
            "hypothesis": plan["kind"] + " of " + " + ".join(library[k]["target"] for k in plan["members"]),
            "digest": _fingerprint(tree_files(candidate))}
    write_json(proposal, spec)
    return candidate, spec


def record_experiment(state, plan, trial, namespace, mini):
    if not plan:
        return
    history = state.setdefault("combinations", {})
    if trial.get("proposal_error"):
        # A missing or modified artifact must not monopolize future refinement slots.
        history.setdefault(plan.get("original", namespace), {"pair": plan["pair"]})[
            plan["kind"] + "_error"] = trial["proposal_error"]
        state.pop("pending_ablation", None)
        return
    rows = [r for r in trial["rows"] if r["task"] in mini]
    scores = {r["task"]: 0.0 if r["judge"].get("gate") == "noop" and r.get("edit_ratio") == 0
              else r["judge"].get("quality_delta") for r in rows}
    snapshot = {"id": namespace, "scores": scores,
                "calls": sum(r["result"]["llm_calls"] for r in rows) / len(rows) if rows else 0}
    if plan["kind"] == "combination":
        history[namespace] = {"pair": plan["pair"], "combined": snapshot}
        state["pending_ablation"] = {**plan, "kind": "ablation", "members": plan["members"][:1],
                                    "all_members": plan["members"], "component_index": 0,
                                    "mini": mini, "original": namespace}
    else:
        original = history[plan["original"]]
        index = plan.get("component_index", 0)
        original[f"ablation_{index+1}"] = snapshot
        original["ablation"] = snapshot
        original["paired_gains"] = {
            task: value - snapshot["scores"][task]
            for task, value in original["combined"]["scores"].items()
            if value is not None and snapshot["scores"].get(task) is not None
        }
        original[f"paired_gains_{index+1}"] = original["paired_gains"]
        if index == 0 and len(plan.get("all_members", [])) == 2:
            state["pending_ablation"] = {**plan, "members": plan["all_members"][1:], "component_index": 1}
        else:
            del state["pending_ablation"]

