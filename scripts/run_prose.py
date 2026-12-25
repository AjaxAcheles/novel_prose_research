"""Checkpointed Harness2 research rounds and blind-review exports."""
from __future__ import annotations

import csv
import fcntl
import hashlib
import json
import sys
import time
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path

from harness2.core.proposer import ProposerError

from scripts.prose_reward import RUBRIC_VERSION
from scripts import evolution
from scripts.candidate_isolation import CodexJudge, probe_isolation
from scripts.evaluate_prose import bind_ratings, evaluate, preferences
from scripts.prose_common import (
    RUNS, SANDBOX, InvalidModelReply, read_json, write_json, words,
)

FIELDS = (
    "timestamp", "experiment", "mode", "split", "scene_id", "gate", "fidelity", "blind_win_rate",
    "style", "efficiency", "composite", "llm_calls", "local_cpu_seconds", "decision",
)


def evaluation_identity(adapter):
    from scripts.reference_expansion import reference_identity
    root = Path(__file__).resolve().parent
    names = ("evolution.py", "evaluate_prose.py", "diversity.py", "prose_reward.py", "local_rewriter.py",
             "candidate_worker.py", "candidate_isolation.py", "writer_providers.py", "verified_packages.py", "research_schedule.py", "specialists.py",
             "specialist_pipeline.py", "prose_calibration.py", "reference_expansion.py", "stylometrics.py", "prose_checkpoint.py")
    digest = hashlib.sha256()
    for path in [*(root / name for name in names), *sorted((root / "provisional_seed").glob("*.py")), SANDBOX / "edit_policy.py", SANDBOX / "rewrite_tools.py"]:
        if path.exists():
            digest.update(path.name.encode())
            digest.update(path.read_bytes())
    version = getattr(adapter, "benchmark_version", "original")
    manifest = getattr(adapter, "derived_directory", None)
    if isinstance(manifest, Path) and (manifest / "manifest.json").is_file():
        digest.update((manifest / "manifest.json").read_bytes())
    return hashlib.sha256(json.dumps([RUBRIC_VERSION, str(version), digest.hexdigest(),
                                     reference_identity(), getattr(adapter, "writer_digests", {}) if isinstance(getattr(adapter, "writer_digests", {}), dict) else {}, adapter.executor_model, adapter.judge_model,
                                     adapter.proposer_model]).encode()).hexdigest()


def research_root(adapter, *, k, seed, mini=False):
    # Keep model configuration and separate seeds from sharing a champion or cached verdicts.
    version = getattr(adapter, "benchmark_version", "original")
    identity = [RUBRIC_VERSION, version if isinstance(version, str) else "original",
                adapter.executor_model, adapter.judge_model, adapter.proposer_model, k, seed, evaluation_identity(adapter)]
    token = hashlib.sha256(json.dumps(identity).encode()).hexdigest()[:12]
    return adapter.spec.runs_root / (f"{adapter.substrate.name}-{token}" + ("-mini" if mini else ""))


def _scene_identity(adapter, dev, heldout):
    """Bind saved evaluations to the exact ordered inputs they were scored against."""
    digest = hashlib.sha256()
    for task in [*dev, *heldout]:
        record = json.dumps([task, adapter.scene(task)], ensure_ascii=False, sort_keys=True)
        digest.update(record.encode())
        digest.update(b"\n")
    return digest.hexdigest()


def _log_rows(rows, *, round_root: Path, mode: str, decision: str, destination=None) -> None:
    path = destination or SANDBOX / "EXPERIMENTS.tsv"
    with path.open("a+", newline="", encoding="utf-8") as log:
        fcntl.flock(log, fcntl.LOCK_EX)
        log.seek(0)
        current = list(csv.DictReader(log, delimiter="\t"))
        seen = {(r["experiment"], r["scene_id"], r["decision"]) for r in current}
        log.seek(0, 2)
        writer = csv.DictWriter(log, fieldnames=FIELDS, delimiter="\t", lineterminator="\n")
        if not log.tell():
            writer.writeheader()
        for row in rows:
            task, key, result, judge = row["task"], row["candidate"], row["result"], row["judge"]
            named = f"{round_root.parent.name}/{round_root.name}/{key}"
            if (named, task, decision) in seen:
                continue
            split, _ = task.split("/", 1)
            writer.writerow({
                "timestamp": datetime.now(timezone.utc).isoformat(), "experiment": named,
                "mode": mode, "split": split, "scene_id": task,
                "gate": judge["gate"], "fidelity": judge.get("fidelity"),
                "blind_win_rate": judge.get("blind_win_rate"), "style": judge.get("style", {}).get("score"),
                "efficiency": judge.get("efficiency"), "composite": judge.get("composite"),
                "llm_calls": result["llm_calls"], "local_cpu_seconds": result["local_cpu_seconds"],
                "decision": decision,
            })


def _evaluate_candidate(adapter, recipe, key, tasks, state, snapshot, round_root, seed):
    rows = []
    for task in tasks:
        path = round_root / "evaluations" / key / (task + ".json")
        if path.exists():
            rows.append(read_json(path))
            continue
        run_id = f"{round_root.parent.name}/{round_root.name}/{key}"
        run = adapter.execute_recipe(task, recipe, run_id)
        result = read_json(run / "result.json")
        scene = adapter.scene(task)
        champion = state.get("champion")
        champion_text = scene["ai_draft"]
        if champion is not None:
            champ_run = adapter.execute_recipe(task, champion["recipe"], champion["run_id"])
            champion_text = read_json(champ_run / "result.json")["rewritten_text"]
        judge = CodexJudge(adapter.judge_model, audit=round_root / "judge_audit" / str(snapshot.get("retry", 0)))
        bind_ratings(judge, round_root.parent / "ratings" / task.split("/")[0], evaluation_identity(adapter))
        verdict = evaluate(scene, result, champion_text, judge, label=f"{key}-{task}",
                           seed=f"{seed}:{round_root.name}:{key}:{task}", calibration=snapshot["calibration"])
        row = {"task": task, "candidate": key, "result": result, "judge": verdict,
               "run_id": run_id, "champion_text": champion_text,
               "champion_id": champion["run_id"] if champion else "ai_draft"}
        write_json(path, row)
        rows.append(row)
    return rows


def _queue_review(adapter, root, candidate, rows, promoted, *, include_gold=False):
    eligible = [row for row in rows if row["judge"]["gate"] == "passed" and not row["judge"].get("abstained")]
    eligible = [row for row in eligible if row["result"]["rewritten_text"] != row["champion_text"]
                and 500 <= len(words(row["champion_text"])) <= 2500]
    eligible.sort(key=lambda row: -row["judge"]["comparisons"]["champion"]["score"])
    # Sample judge disagreements and different books within the existing human-review budget.
    selected = eligible[:1]
    if len(eligible) > 1:
        selected.append(eligible[-1])
    book = lambda row: adapter.scene(row["task"]).get("metadata", {}).get("book_id", row["task"])
    seen_books = {book(row) for row in selected}
    for row in eligible:
        if len(selected) >= 5:
            break
        if book(row) not in seen_books:
            selected.append(row)
            seen_books.add(book(row))
    for row in eligible:
        if len(selected) >= 5:
            break
        if row not in selected:
            selected.append(row)
    paths = []
    lineup = [(row, "champion") for row in selected]
    if include_gold:
        lineup.extend((row, "gold") for row in selected if "gold" in row["judge"]["comparisons"])
    for row, compare in lineup:
        scene = adapter.scene(row["task"])
        review_key = f"{root.parent.name}/{root.name}/{row['task']}"
        if compare == "gold":
            review_key += "/gold"
        review_id = hashlib.sha256(review_key.encode()).hexdigest()[:20]
        path = RUNS / "hitl_queue" / f"{review_id}.json"
        write_json(path, {
            "id": review_id, "scene_id": scene["scene_id"], "candidate_id": row["run_id"],
            "comparison_id": "human_gold" if compare == "gold" else row["champion_id"],
            "candidate": row["result"]["rewritten_text"],
            "comparison": scene["human_gold"] if compare == "gold" else row["champion_text"],
            "judge_preference": row["judge"]["comparisons"][compare]["decision"],
            "context_before": scene["context_before"], "context_after": scene["context_after"],
            "outline": scene["outline"], "promoted": promoted, "recipe_name": candidate["name"], "split": row["task"].split("/", 1)[0],
        })
        paths.append(path)
    return paths


def run_baseline_pilot(adapter, args, task):
    adapter.preflight()
    if task not in adapter.tasks("dev"):
        raise ValueError("--baseline-pilot requires a usable frozen dev task")
    recipe = read_json(adapter.base_harness() / "recipe.json")
    if recipe["family"] != "baseline":
        raise ValueError("Expected the baseline recipe in sandbox/recipe.json")
    recipe.setdefault("name", "baseline")
    scene = adapter.scene(task)
    snapshot = {"calibration": preferences()}
    cell = research_root(adapter, k=args.k, seed=args.seed)
    inputs = [_scene_identity(adapter, [task], []), recipe, snapshot]
    digest = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()[:12]
    root = cell.with_name(f"{cell.name}-pilot") / f"{scene['scene_id']}-{digest}"
    root.mkdir(parents=True, exist_ok=True)
    with (root / "runner.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError(f"A baseline pilot already owns {root}") from None
        rows = _evaluate_candidate(adapter, recipe, "baseline", [task], {}, snapshot, root, args.seed)
        _log_rows(rows, round_root=root, mode="baseline-pilot", decision="pilot")
        row, = rows
        verdict = row["judge"]
        if verdict["gate"] != "passed":
            raise ValueError(f"Baseline pilot failed {verdict['gate']}: {verdict.get('errors', [])}")
        style = verdict["style"]
        if style["score"] is None or style["reference_match"] != "era-and-genre":
            raise ValueError("Baseline pilot has no era-and-genre style calibration")
        gold = verdict["comparisons"]["gold"]
        if not gold["votes"]:
            raise ValueError("Baseline pilot did not receive a blind judge vote")
        # The default baseline may equal the draft. Pair it with this dev scene's gold
        # using the blind vote already collected by evaluate().
        review = row | {
            "champion_text": scene["human_gold"], "champion_id": "human_gold",
            "judge": verdict | {"abstained": False, "comparisons": {"champion": gold}},
        }
        paths = _queue_review(adapter, root, recipe, [review], promoted=False)
        if not paths:
            raise ValueError("Baseline pilot did not produce a distinct blind review pair")
    print(root / "evaluations" / "baseline" / (task + ".json"))
    print(paths[0])
    return 0


def run_research(adapter, args, modes, dev):
    if getattr(args, "continuous", False) and not getattr(args, "rewrite_research", False):
        raise ValueError("Continuous novel_prose requires sealed --rewrite-research")
    if getattr(args, "rewrite_research", False):
        if args.continuous:
            from scripts.research_loop import campaign
            return campaign(adapter, args, dev)
        if getattr(args, "live_matched", False):
            from scripts.live_matched import campaign
            return campaign(adapter, args, dev)
        if getattr(args, "rehearse_matched", False):
            from scripts.matched_rehearsal import campaign
            return campaign(adapter, args, dev)
        if getattr(args, "verify_policy", False):
            from scripts.policy_rehearsal import campaign
            return campaign(adapter,args,dev)
        from scripts.research_cases import rehearse
        return rehearse(adapter, args, dev)

    probe_isolation()
    if any(not model.startswith("codex_cli/") for model in
           (adapter.proposer_model, adapter.judge_model)):
        raise ValueError("Code evolution requires Codex for proposing and judging")
    from scripts.writer_providers import model_names

    model_names(adapter.executor_model)
    if args.split not in ("all", "train", "dev"):
        raise ValueError("Research develops on dev and reserves test for automatic promotion checks")
    adapter.preflight()
    heldout = adapter.tasks("test")
    if not dev:
        raise ValueError("No dev scenes matched the request")
    if args.rounds < 1 or args.interval_seconds < 0:
        raise ValueError("Use positive rounds and nonnegative interval seconds")
    print(f"Research: proposer={adapter.proposer_model}; rewriter={adapter.executor_model}; "
          f"judge={adapter.judge_model}; workers={args.workers}", flush=True)
    scene_identity = _scene_identity(adapter, dev, heldout)
    root = research_root(adapter, k=args.k, seed=args.seed, mini=args.mini_dev_only)
    root.mkdir(parents=True, exist_ok=True)
    current_identity = evaluation_identity(adapter)
    from scripts.prose_calibration import prepare_editor_verification, prepare_verification, refresh_verification
    with ExitStack() as locks:
        paths = [root / "runner.lock"]
        if not args.mini_dev_only:
            paths.append(root.parent / "live-sandbox.lock")
        for path in paths:
            lock = locks.enter_context(path.open("a"))
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise ValueError(f"A research process already owns {path}") from None
        if not args.mini_dev_only:
            prepare_verification()
        state_file = root / "state.json"
        if state_file.exists():
            state = read_json(state_file)
            if state.get("scene_identity") != scene_identity:
                raise ValueError("Frozen scenes or task selection changed. Use a new --seed for this run.")
        else:
            state = {"round": 0, "scene_identity": scene_identity, "evaluation_identity": current_identity}
            write_json(state_file, state)
        if args.continuous and len(modes) > 1 and state.get("mode_order", modes) != modes:
            raise ValueError("Keep the existing mode order for this continuous run")
        done = 0
        while args.continuous or done < args.rounds:
            prior = state.get("last_reflection", {})
            if prior.get("status") == "pending" and state["round"] > 0:
                from scripts.prose_experience import reflect_round
                previous = root / f"round-{state['round']:06d}"
                reflection = reflect_round(adapter, previous, timeout=getattr(args, "proposer_timeout", 120))
                state["last_reflection"] = {"id": reflection["id"], "status": reflection["status"]}
                write_json(state_file, state)
            index = state["round"]
            target = root / f"round-{index + 1:06d}"
            mode = modes[index % len(modes)]
            selection = "6 mini-dev scenes" if args.mini_dev_only else f"{len(dev)} dev scenes"
            print(f"Novel prose round {index + 1} ({mode}), {selection}", flush=True)
            try:
                if not args.mini_dev_only:
                    report = refresh_verification(adapter.judge_model, preferences(), identity=current_identity)
                    if report.get("status") == "pending":
                        prepare_verification()
                        if args.continuous and index > 0 and index % 5 == 0:
                            prepare_editor_verification(adapter.executor_model, limit=1, timeout=args.proposer_timeout)
                    elif report.get("passed") and index % 10 == 0:
                        prepare_verification(purpose="drift")
                log = _log_rows
                queue = _queue_review
                if args.mini_dev_only:
                    from functools import partial
                    log = partial(_log_rows, destination=root / "EXPERIMENTS.tsv")
                    queue = lambda *args, **kwargs: []
                state = evolution.run_round(adapter, args, dev, heldout, target, state, mode,
                                            log_rows=log, queue_review=queue)
            except (InvalidModelReply, ProposerError) as exc:
                if not args.continuous:
                    raise
                if isinstance(exc, InvalidModelReply):
                    path = target / "snapshot.json"
                    snapshot = read_json(path)
                    snapshot["retry"] = snapshot.get("retry", 0) + 1
                    write_json(path, snapshot)
                print(f"Provider error. Round is checkpointed and will retry: {exc}", file=sys.stderr, flush=True)
                time.sleep(max(60, args.interval_seconds))
                continue
            state["round"] += 1
            state["mode_order"] = modes
            write_json(state_file, state)
            if state.get("last_reflection", {}).get("status") == "pending":
                from scripts.prose_experience import reflect_round
                reflection = reflect_round(adapter, target, timeout=getattr(args, "proposer_timeout", 120))
                state["last_reflection"] = {"id": reflection["id"], "status": reflection["status"]}
                write_json(state_file, state)
            done += 1
            print(f"Round {index + 1} complete. {target / 'summary.json'}", flush=True)
            if args.continuous or done < args.rounds:
                time.sleep(args.interval_seconds)
    return 0


def report(adapter, ks, seed, modes):
    total = 0
    for k in ks:
        root = research_root(adapter, k=k, seed=seed)
        for path in sorted(root.glob("round-*/summary.json")):
            row = read_json(path)
            if row["mode"] in modes:
                print(f"{path.parent.name} {row['mode']} promoted={row['promoted']} held-out={row['held_out']}")
                total += 1
    if not total:
        print("No completed novel-prose rounds match this run.")
    return 0 if total else 1
