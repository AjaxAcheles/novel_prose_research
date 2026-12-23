"""Matched development checkpoints and a read-only composition evidence export."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import re

from harness2.core.context import assert_no_leak_paths
from scripts import prose_experience
from scripts.prose_common import SANDBOX, write_json

SEED = Path(__file__).with_name("provisional_seed")


def _record(candidate, spec, label, tree_files, fingerprint):
    return {"candidate": str(candidate.resolve()), "digest": fingerprint(tree_files(candidate)),
            "spec": {k: spec[k] for k in ("family", "planned_llm_calls", "edit_policy")},
            "id": label}


def valid(record, run_root, tree_files, fingerprint):
    if not isinstance(record, dict):
        return False
    try:
        path = Path(record["candidate"])
        return (path.resolve().is_relative_to(run_root.resolve())
                and fingerprint(tree_files(path)) == record["digest"])
    except (OSError, ValueError, KeyError):
        return False


def ensure_checkpoint(state, run_root, tree_files, fingerprint, rubric):
    """Restore a verified predecessor or initialise the Phase 1 mechanism."""
    current = state.get("provisional_checkpoint")
    if valid(current, run_root, tree_files, fingerprint):
        return current
    previous = state.get("previous_checkpoint")
    if valid(previous, run_root, tree_files, fingerprint):
        state["provisional_checkpoint"] = previous
        state.pop("previous_checkpoint", None)
        state["checkpoint_rollback"] = "invalid_current_restored_previous"
        return previous
    seed = run_root / "phase1-seed"
    if seed.exists():
        # Never overwrite a prior version that may have been used for judging.
        import tempfile
        run_root.mkdir(parents=True, exist_ok=True)
        seed = Path(tempfile.mkdtemp(prefix="phase1-seed-recovery-", dir=run_root))
    shutil.copytree(SEED, seed, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
    for filename in ("edit_policy.py", "rewrite_tools.py", "llm_client.py", "NORTH_STAR.md"):
        shutil.copy2(SANDBOX / filename, seed / filename)
    spec = {"family": "full-scene", "planned_llm_calls": 1, "edit_policy": rubric}
    record = _record(seed, spec, "phase1-source-bound-seed", tree_files, fingerprint)
    state["provisional_checkpoint"] = record
    state.pop("previous_checkpoint", None)
    if current is not None:
        state["checkpoint_rollback"] = "invalid_checkpoints_restored_seed"
    return record


def _panel(rows, tasks, *, require_safe):
    if len(rows) != len(tasks) or {row["task"] for row in rows} != set(tasks):
        return None
    quality, coverage = {}, 0
    controls = 0
    for row in rows:
        result = row["result"]
        judge = row["judge"]
        tier = row.get("quality_tier")
        if tier not in ("poor", "mediocre", "strong"):
            return None
        if (result.get("runtime_error") or result.get("budget_exceeded")
                or judge["gate"] in ("skipped", "unjudged", "noop")):
            return None
        if not row.get("diversity", {}).get("passed", False):
            if require_safe:
                return None
        if judge["gate"] == "passed":
            delta = judge.get("quality_delta")
            comparison = judge.get("comparisons", {}).get("draft", {})
            if type(delta) not in (int, float):
                return None
            if require_safe and (comparison.get("protected_regression") or comparison.get("tradeoff_acceptable") is False):
                return None
            if tier == "strong":
                controls += 1
                if require_safe and (delta < 0 or comparison.get("losses")):
                    return None
            elif row.get("edit_ratio",0) >= .03 and comparison.get("votes"):
                coverage += 1
        elif judge["gate"] in ("constraints","fidelity","fidelity_uncertain","diversity"):
            if require_safe:
                return None
            delta = -1.0
        else:
            return None
        if tier != "strong":
            quality[row["task"]] = delta
    if require_safe and not controls:
        return None
    return {"coverage":coverage,"quality":quality}


def advance(state, baseline, trials, tasks, run_root, tree_files, fingerprint):
    """Only development evidence can advance this independent checkpoint."""
    current = state["provisional_checkpoint"]
    before = _panel(baseline, tasks, require_safe=False)
    candidates = []
    if before:
        for trial in trials:
            if not trial.get("candidate"):
                continue
            if trial["spec"].get("planned_llm_calls") != current["spec"]["planned_llm_calls"]:
                continue
            try:
                files = tree_files(trial["candidate"])
                if not {"craft.py", "mechanics.py"} <= files.keys():
                    continue
                expected = trial["spec"].get("candidate_digest", trial["spec"].get("digest"))
                if expected != fingerprint(files):
                    continue
            except (OSError,ValueError):
                continue
            sampling = {r["task"]: r["result"].get("sampling") for r in baseline}
            if any(r["result"].get("sampling") != sampling.get(r["task"]) for r in trial["rows"]):
                continue
            after = _panel(trial["rows"], tasks, require_safe=True)
            if not after or set(after["quality"]) != set(before["quality"]) or not after["quality"]:
                continue
            paired = sum(after["quality"][task]-before["quality"][task] for task in before["quality"])/len(before["quality"])
            if (after["coverage"] > before["coverage"] and paired >= 0
                    or after["coverage"] == before["coverage"] and paired > 0):
                candidates.append((after["coverage"],paired,trial))
    if not candidates:
        return {"decision":"KEEP_BASE","id":current["id"]}
    coverage, paired, trial = max(candidates,key=lambda item:(item[0],item[1],item[2]["key"]))
    next_record = _record(trial["candidate"], trial["spec"], trial["key"], tree_files, fingerprint)
    if not valid(next_record, run_root, tree_files, fingerprint):
        return {"decision":"KEEP_BASE","id":current["id"],"reason":"invalid_candidate"}
    state["previous_checkpoint"] = current
    state["provisional_checkpoint"] = next_record
    return {"decision":"advance","id":next_record["id"],"coverage":coverage,"paired_delta":paired}


def export_composition(adapter, root, trials, directory, tree_files, fingerprint, protected):
    """Export only reviewable code, typed dev evidence and opaque branch aliases."""
    citations = prose_experience.build_dev_evidence(adapter, root)
    evidence = prose_experience._public_evidence(citations)
    # Host-only checks against the current catalog. Nothing from these scenes is exported.
    allowed = prose_experience._allowed_tasks(adapter)
    denied = [task for task in adapter.tasks("dev") + adapter.tasks("test") if task not in allowed]
    hidden_ids = {name for task in denied for name in (task,task.split("/")[-1])}
    protected_shingles = set()
    for task in denied:
        scene = adapter.scene(task)
        for key in ("ai_draft","human_gold","context_before","context_after"):
            words = re.findall(r"\w+", scene.get(key) or "", re.I)
            protected_shingles.update(tuple(w.casefold() for w in words[i:i+8]) for i in range(max(0,len(words)-7)))
    def safe(value):
        if any(name in value for name in hidden_ids):
            return False
        tokens = re.findall(r"\w+",value,re.I)
        return not any(tuple(w.casefold() for w in tokens[i:i+8]) in protected_shingles
                       for i in range(max(0,len(tokens)-7)))
    exported = []
    for trial in trials:
        candidate = trial.get("candidate")
        if not candidate:
            exported.append({"alias":prose_experience.digest([str(root.resolve()), trial["key"]])[:12],
                             "family":trial["spec"]["family"],"status":"proposal-rejected","files":[]})
            continue
        files = tree_files(candidate)
        if trial["spec"].get("candidate_digest") != fingerprint(files):
            continue
        # Match Phase 2 aliases without revealing task IDs or candidate paths.
        alias = prose_experience.digest([str(root.resolve()), trial["key"]])[:12]
        names = []
        for name, path in files.items():
            if not name.endswith(".py") or name in protected or name.startswith("artifacts/") or not safe(name):
                continue
            source = path.read_text(errors="replace")
            if not safe(source):
                continue
            dest = directory / "candidates" / alias / name
            dest.parent.mkdir(parents=True,exist_ok=True)
            dest.write_text(source)
            names.append(name)
        exported.append({"alias":alias,"family":trial["spec"]["family"],"files":names})
    write_json(directory/"evidence.json",{"observations":evidence,"reviewed_candidates":exported})
    assert_no_leak_paths(directory,("**/test/**","**/*human_gold*","**/*human_control*","**/*audit*"))
    return exported
