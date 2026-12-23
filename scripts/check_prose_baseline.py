"""Bounded, resumable six-scene reconstruction check with the independent judge."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

from harness2.benchmarks.novel_prose import NovelProseAdapter
from scripts import evolution
from scripts.evaluate_prose import preferences
from scripts.prose_common import RUNS, SANDBOX, write_json, read_json
from scripts.run_prose import evaluation_identity
from scripts.local_rewriter import model_digests

PIPELINE = '''from .edit_policy import select_edits, source_id
from .rewrite_tools import beat_span, reconstruction_request

def rewrite_scene(ai_draft, context_before=None, context_after=None, metadata=None, llm_client=None):
    start, end = beat_span(ai_draft)
    prompt, target_words = reconstruction_request(ai_draft, [start,end], context_before, context_after, metadata)
    answer = llm_client.complete(prompt, response_format="plain", target_words=target_words, source_span=[start,end])
    return select_edits(ai_draft, [dict(start=start,end=end,text=answer,source_id=source_id(ai_draft,start,end),
        weakness=.8,gain=.8,risk=.1,origin="writer",call_index=llm_client.calls)])
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--timeout", type=int, default=180)
    args = parser.parse_args()
    adapter = NovelProseAdapter()
    adapter.executor_model = args.model
    adapter.writer_digests = model_digests(args.model)
    tasks = evolution.stratified(adapter, adapter.tasks("dev"), 0)
    identity = dict(evaluation=evaluation_identity(adapter), tasks=tasks, model=args.model,
                    pipeline=hashlib.sha256(PIPELINE.encode()).hexdigest(), calibration=preferences())
    root = RUNS / "reconstruction-pilots" / ("baseline-" + hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16])
    key = "beat"
    candidate = root / key / "sandbox_candidate"
    candidate.mkdir(parents=True, exist_ok=True)
    for name in ("edit_policy.py", "rewrite_tools.py"):
        shutil.copy2(SANDBOX / name, candidate / name)
    (candidate / "__init__.py").touch()
    (candidate / "pipeline.py").write_text(PIPELINE)
    write_json(root / "manifest.json", identity)
    spec = dict(family="prompt", planned_llm_calls=1, edit_policy=evolution.EDIT_POLICY)
    snapshot = dict(calibration=identity["calibration"], writers=dict.fromkeys(tasks,args.model))
    print(f"Baseline: {root}", flush=True)
    rows = evolution.evaluate_tasks(adapter, root, key, candidate, spec, tasks, snapshot, None,
                                    gold=False, timeout=args.timeout, screen_noop=True)
    qualifying = [r for r in rows if r["quality_tier"] != "strong" and r["edit_ratio"] >= .03
                  and r["judge"]["gate"] == "passed" and len(r["judge"].get("comparisons", {}).get("draft", {}).get("votes", [])) == 2]
    metrics = evolution.metrics(rows)
    passed = (len(rows) == 6 and all(not r["result"]["runtime_error"] and not r["result"]["budget_exceeded"] for r in rows)
              and len(qualifying) >= 2 and metrics["diversity_passed"]
              and all(r["judge"]["gate"] == "passed" and r["judge"].get("quality_delta", 0) >= 0
                      for r in rows if r["quality_tier"] == "strong"))
    report = dict(passed=passed, qualifying=len(qualifying), metrics=metrics)
    write_json(root / "acceptance.json", report)
    print(json.dumps(report, indent=2), flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
