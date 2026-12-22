"""A bounded, resumable reconstruction comparison. No live research outputs are written."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

from scripts.prose_common import ROOT, RUNS, SANDBOX, read_json, words, write_json

ARMS = {"offline": 0, "short-span": 1, "whole-beat": 1,
        "whole-scene": 1, "larger-scene": 1, "plan-reconstruct": 2}

PIPELINE = '''from .edit_policy import select_edits, source_id
import re
from pathlib import Path
ARM = {arm!r}
CONTEXT_WORDS = {context_words!r}

def rewrite_scene(ai_draft, context_before=None, context_after=None, metadata=None, llm_client=None):
    if ARM == "offline":
        pattern = r"\\b(I|He|She|We|They|[A-Z][a-z]+)\\s+([^.!?\\n]+)\\.\\s+\\1\\s+([^.!?\\n]+)\\."
        match = re.search(pattern, ai_draft)
        if not match:
            return select_edits(ai_draft, [])
        start, end = match.span()
        replacement = match[1] + " " + match[2] + ", and " + match[3] + "."
        return select_edits(ai_draft, [dict(start=start, end=end, text=replacement,
             source_id=source_id(ai_draft,start,end), weakness=.8,gain=.8,risk=.1,origin="fallback")])
    spans = [(m.start(),m.end()) for m in re.finditer(r"[^\\n]+(?:\\n(?!\\n)[^\\n]+)*",ai_draft)]
    start,end = 0,len(ai_draft)
    if ARM in ("short-span","whole-beat") and spans:
        start,end = max(spans,key=lambda p: min(p[1]-p[0],900)-abs(p[1]-p[0]-900))
        if ARM == "whole-beat":
            index = spans.index((start,end))
            if index+1 < len(spans): end=spans[index+1][1]
    passage=ai_draft[start:end]
    brief=("Reconstruct this moment through what the character notices, does or leaves unsaid. Preserve "
       "actors, facts, knowledge, uncertainty, causal order and dialogue intent. Preserve distinctive diction. "
       "Use existing concrete evidence and surrounding prose. Reshape paragraphs and dialogue if helpful. "
       "Return only the complete revised passage. Preserve it if it already works.")
    before=context_before or ""
    after=context_after or ""
    if CONTEXT_WORDS:
        before=" ".join(before.split()[-CONTEXT_WORDS:])
        after=" ".join(after.split()[:CONTEXT_WORDS])
    context=("Before: "+before+"\\nAfter: "+after+
             "\\nMetadata: "+str(metadata or {{}})+"\\nDraft: "+passage)
    if ARM == "plan-reconstruct":
        plan=llm_client.complete("Identify dramatic beats, character intent, evidence and a craft opportunity. "
           "Do not invent events. Return a short plan.\\n"+context, response_format="plain",target_words=250)
        context += "\\nProposed plan (check against original): "+plan[:1600]
    if ARM == "short-span":
        from .edit_policy import tagged_blocks
        target={{"P1":(start,end)}}
        response=llm_client.complete(brief+"\\n[P1]"+passage+"[/P1]\\n"+context,
                                   response_format="structured",target_words=len(passage.split()))
        blocks=list(tagged_blocks(response,target))
        if not blocks: return select_edits(ai_draft,[])
        (_,replacement),=blocks
    else:
        replacement=llm_client.complete(brief+"\\n"+context,response_format="plain",
                                        target_words=len(passage.split()))
    if not replacement.strip(): return select_edits(ai_draft,[])
    return select_edits(ai_draft,[dict(start=start,end=end,text=replacement,
        source_id=source_id(ai_draft,start,end),weakness=.8,gain=.8,risk=.1,origin="writer",
        call_index=llm_client.calls)])
'''


def private_directory(path):
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    if path.is_symlink() or path.stat().st_uid != os.getuid() or path.stat().st_mode & 0o077:
        raise ValueError("Use a private owner-only pilot directory")
    if path.resolve().is_relative_to(ROOT):
        raise ValueError("Pilot text must stay outside the shared workspace")
    return path


def candidate_for(folder, arm, context_words=None):
    candidate = folder / "sandbox_candidate"
    candidate.mkdir(mode=0o700, parents=True, exist_ok=True)
    (candidate / "__init__.py").touch()
    (candidate / "pipeline.py").write_text(PIPELINE.format(arm=arm, context_words=context_words))
    shutil.copyfile(SANDBOX / "edit_policy.py", candidate / "edit_policy.py")
    return candidate


def run(args):
    from harness2.benchmarks.novel_prose import NovelProseAdapter
    from scripts import evolution
    from scripts.evaluate_prose import evaluate, preferences
    from scripts.candidate_isolation import CodexJudge
    from scripts.prose_reward import RUBRIC_VERSION
    from sandbox.edit_policy import select_edits
    adapter = NovelProseAdapter()
    tasks = evolution.stratified(adapter, adapter.tasks("dev"), 0)[:args.scenes]
    # Follow the original six-scene selection when it remains available.
    prior = RUNS / "novel_prose" / "craft-pilot-v2" / "round-000001" / "snapshot.json"
    if prior.is_file():
        picked = read_json(prior).get("mini", [])
        if len(picked) == 6 and set(picked) <= set(adapter.tasks("dev")):
            tasks = picked[:args.scenes]
    from scripts import local_rewriter
    transport_digest = hashlib.sha256(Path(local_rewriter.__file__).read_bytes()).hexdigest()
    if args.existing and not args.resume_missing:
        # Judging saved rollouts does not execute the local writer. Bind the
        # comparison to its recorded model digests, even if Ollama is stopped.
        if not __import__("re").fullmatch(r"[a-f0-9]{16}", args.existing):
            raise ValueError("Invalid pilot run ID")
        saved = read_json(RUNS / "reconstruction-pilots" / args.existing / "manifest.json")
        adapter.writer_digests = saved["model_digests"]
        transport_digest = saved.get("writer_transport")
    else:
        adapter.writer_digests = local_rewriter.model_digests(",".join(dict.fromkeys([args.small, args.large])))
    prior_candidate = RUNS / "novel_prose" / "cx-2f9586667db8" / "round-000001" / "prompt-1" / "sandbox_candidate"
    prior_digest = hashlib.sha256((prior_candidate / "pipeline.py").read_bytes()).hexdigest() if (prior_candidate / "pipeline.py").is_file() else None
    calibration = preferences()
    from scripts.run_prose import evaluation_identity
    identity = {"rubric": RUBRIC_VERSION, "evaluation": evaluation_identity(adapter),
                "tasks": tasks, "scene_hashes": {t: hashlib.sha256(json.dumps(adapter.scene(t),sort_keys=True).encode()).hexdigest() for t in tasks},
                "pipeline": hashlib.sha256(PIPELINE.encode()).hexdigest(), "small": args.small,
                "large": args.large, "calibration_sha256": hashlib.sha256(calibration.encode()).hexdigest(),
                "arms": args.arms, "model_digests": adapter.writer_digests, "context_words": args.context_words,
                "short_span_baseline": prior_digest or "bounded beat control", "writer_transport": transport_digest}
    token = hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:16]
    generation_fields = ("tasks", "scene_hashes", "small", "large", "model_digests", "arms",
                         "context_words", "pipeline", "short_span_baseline", "writer_transport")
    if not args.existing and not args.rollout_only:
        # A reader note or scoring-only change may arrive during the generation phase.
        # Reuse a complete compatible generation run rather than issuing the writer calls again.
        candidates = sorted((RUNS / "reconstruction-pilots").glob("*/manifest.json"),
                            key=lambda path: path.stat().st_mtime, reverse=True)
        for manifest in candidates:
            saved = read_json(manifest)
            if any(identity.get(key) != saved.get(key) for key in generation_fields):
                continue
            candidate_root = Path(args.private) / manifest.parent.name
            if all((candidate_root / arm / task.replace("/", "-") / "result.json").is_file()
                   for arm in args.arms for task in tasks):
                args.existing = manifest.parent.name
                break
    if args.existing:
        if not __import__("re").fullmatch(r"[a-f0-9]{16}", args.existing):
            raise ValueError("Invalid pilot run ID")
        token = args.existing
        previous = read_json(RUNS / "reconstruction-pilots" / token / "manifest.json")
        for key in generation_fields:
            if identity.get(key) != previous.get(key):
                raise ValueError(f"Existing pilot differs in {key}")
    private = private_directory(Path(args.private))
    root = private_directory(private / token)
    public = RUNS / "reconstruction-pilots" / token
    if not args.existing:
        write_json(public / "manifest.json", identity)
    else:
        judging_manifest = public / "judging-manifest.json"
        if judging_manifest.is_file() and read_json(judging_manifest) != identity:
            # Preserve the provenance of the original verdicts when a later
            # code or corpus update replays the already completed comparison.
            write_json(public / "replay-manifest.json", identity)
        else:
            write_json(judging_manifest, identity)
    judge = CodexJudge(adapter.judge_model, audit=root / "judge", timeout=args.timeout)
    summary = {}
    for arm in args.arms:
        folder = private_directory(root / arm)
        candidate = folder / "sandbox_candidate"
        initialize = not candidate.is_dir() or not (candidate / "pipeline.py").is_file()
        if not args.existing or (args.resume_missing and initialize):
            candidate = candidate_for(folder, arm, args.context_words)
        if (not args.existing or (args.resume_missing and initialize)) and arm == "short-span" and prior_digest:
            for name, path in evolution.tree_files(prior_candidate).items():
                if name in {"NORTH_STAR.md", "RESEARCH_LOG.md", "EXPERIMENTS.tsv"}:
                    continue
                destination = candidate / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, destination)
        budget = ARMS[arm]
        family = "algorithmic" if budget == 0 else "prompt"
        spec = {"family": family, "planned_llm_calls": budget, "edit_policy": RUBRIC_VERSION,
                "legacy_transport": bool(arm == "short-span" and prior_digest)}
        summary[arm] = []
        for task in tasks:
            scene = adapter.scene(task)
            out = private_directory(folder / task.replace("/", "-"))
            if args.existing and (out / "result.json").is_file():
                result = read_json(out / "result.json")
            elif args.existing and not args.resume_missing:
                raise ValueError("Existing pilot has incomplete rollouts")
            else:
                result = evolution._run_result(adapter, candidate, spec, task, out / "result.json", args.timeout,
                           model=args.large if arm in {"larger-scene", "plan-reconstruct"} else args.small,
                           diagnostic_text=True)
            ratio = evolution._edit_ratio(scene["ai_draft"], result["rewritten_text"]) if not result.get("runtime_error") else 0.0
            # Use an independent contextual judge only for actual changed text. Cache it privately.
            verdict_file = out / "verdict.json"
            if verdict_file.exists():
                verdict = read_json(verdict_file)
            elif result.get("runtime_error"):
                verdict = {"gate": "execution-failed", "quality_delta": None}
            elif args.rollout_only:
                verdict = {"gate": "unjudged", "quality_delta": None}
            elif ratio == 0 and not result.get("runtime_error"):
                verdict = {"gate": "unchanged", "quality_delta": 0.0}
            else:
                verdict = evaluate(scene, result, scene["ai_draft"], judge, label=f"{arm}:{task}",
                                   seed=task, calibration=calibration, include_gold=False,
                                   reference_profile="original")
                write_json(verdict_file, verdict)
            row = {"task":task,"tier":scene.get("quality_tier"),"edit_ratio":ratio,
                   "gate":verdict["gate"],"quality_delta":verdict.get("quality_delta"),
                   "writer_calls":result["llm_calls"],"edit_stats":result.get("edit_stats"),
                   "runtime_failed":bool(result.get("runtime_error")),
                   "failure_category": ("context limit" if "context" in result.get("runtime_error","").lower()
                     else "truncation or empty response" if any(t in result.get("runtime_error","").lower() for t in ("truncated","empty"))
                     else "local execution or provider error" if result.get("runtime_error") else None),
                   "provider_wall_seconds":result.get("provider_wall_seconds")}
            # Reconstruct the same alternatives with both policies. Never publish sampled prose.
            alternatives=result.get("attribution",{}).get("alternatives",[])
            replay=[]
            for item in alternatives:
                if all(k in item for k in ("start","end","replacement","source_id")) and all(
                        k in item.get("selection_scores", {}) for k in ("weakness","gain","risk")):
                    replay.append({"start":item["start"],"end":item["end"],"source_id":item["source_id"],
                                   "text":item["replacement"],**item["selection_scores"],
                                   "origin":item.get("reported_origin"),"conflict":item.get("reported_conflict")})
            if replay:
                row["replay"]={}
                for policy in ("legacy","semantic"):
                    try:
                        choice=select_edits(scene["ai_draft"],replay,policy=policy)
                        row["replay"][policy]={"edit_stats":choice["edit_stats"],
                          "edit_ratio":evolution._edit_ratio(scene["ai_draft"],choice["rewritten_text"])}
                    except (TypeError,ValueError,KeyError):
                        row["replay"][policy]={"reconstructable":False}
            # Select at most the first source-bound rejected alternative in each
            # arm for independent comparison, including its safety verdict.
            if not args.rollout_only and not any("rejected_sample" in r for r in summary[arm]):
                rejected = next((a for a in alternatives if a.get("status") == "rejected"
                    and a.get("replacement") and a.get("reason") != "alignment"), None)
                if rejected:
                    draft = scene["ai_draft"]
                    proposed = draft[:rejected["start"]] + rejected["replacement"] + draft[rejected["end"]:]
                    if proposed not in (draft, result["rewritten_text"]):
                        diagnostic_file = out / "rejected-verdict.json"
                        if diagnostic_file.exists():
                            diagnostic = read_json(diagnostic_file)
                        else:
                            diagnostic = evaluate(scene, {**result, "rewritten_text": proposed, "runtime_error": "",
                                "editor_warnings": {}}, result["rewritten_text"] or draft, judge,
                                label=f"{arm}:{task}:rejected", seed=task, calibration=calibration,
                                include_gold=False, reference_profile="original")
                            write_json(diagnostic_file, diagnostic)
                        row["rejected_sample"] = {"reason": rejected.get("reason"), "gate": diagnostic["gate"],
                            "quality_delta": diagnostic.get("quality_delta")}
            summary[arm].append(row)
            write_json(public / "summary.json", summary)
            print(f"{arm} {task}: {row['gate']}, edits={ratio:.1%}, calls={row['writer_calls']}",flush=True)
    return 0


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private",required=True,help="Owner-only directory outside the synced workspace")
    parser.add_argument("--small",default="ollama/Tohur/natsumura-storytelling-rp-llama-3.1:8b-Q4_K_M")
    parser.add_argument("--large",default="ollama/gemma4:26b-a4b-it-qat")
    parser.add_argument("--scenes",type=int,choices=range(1,7),default=6)
    parser.add_argument("--arms",nargs="+",choices=ARMS,default=list(ARMS))
    parser.add_argument("--timeout",type=int,default=900)
    parser.add_argument("--rollout-only",action="store_true")
    parser.add_argument("--existing", help="Judge completed private rollouts without invoking the writers again")
    parser.add_argument("--context-words", type=int, default=None, help="Matched context limit on each side for a separate budget ablation")
    parser.add_argument("--resume-missing", action="store_true", help="Resume missing rollouts in an existing pilot with the same input/model identity")
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
