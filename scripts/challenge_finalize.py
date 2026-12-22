"""Verify human calibration and a bounded challenge run before activating continuous research."""
from __future__ import annotations

import argparse
import subprocess
import time
from types import SimpleNamespace

from scripts.challenge_benchmark import DIRECTORY, VERSION, source_hash
from scripts.prose_calibration import MIN_VOTES, ready, verify
from scripts.prose_common import ROOT, read_json, write_json, write_atomic


def active(unit):
    return subprocess.run(["systemctl", "--user", "is-active", "--quiet", unit], capture_output=True).returncode == 0


def wait_for_inputs(wait):
    manifest = DIRECTORY / "manifest.json"
    while not manifest.is_file():
        if not wait or not active("prose-challenge-pipeline.service"):
            raise ValueError("Challenge benchmark has not been independently verified and frozen")
        time.sleep(30)
    while ready() < MIN_VOTES:
        if not wait or not active("prose-bot.service"):
            raise ValueError(f"Awaiting initial human calibration: {ready()}/{MIN_VOTES}")
        time.sleep(30)


def pilot():
    from harness2.benchmarks.novel_prose import NovelProseAdapter
    from scripts.run_prose import run_research, research_root
    adapter = NovelProseAdapter(benchmark_version=VERSION)
    args = SimpleNamespace(split="dev", rounds=1, interval_seconds=0, k=1, seed=6218,
                           workers=1, continuous=False, mini_dev_only=True, proposer_timeout=900)
    root = research_root(adapter, k=args.k, seed=args.seed, mini=True)
    summary = root / "round-000001" / "summary.json"
    if not summary.is_file():
        run_research(adapter, args, ["parallel"], adapter.tasks("dev"))
    record = read_json(summary)
    judgments = []
    for path in summary.parent.glob("*/evaluations/dev/*.json"):
        row = read_json(path)
        if row["judge"]["gate"] == "passed" and "delta" in row["judge"]["comparisons"]["draft"]:
            judgments.append(row)
    passed = bool(judgments) and all(0 <= row["result"]["llm_calls"] <= 2 and row.get("diversity") for row in judgments)
    report = {"passed": passed, "run": str(root), "judged_scenes": len(judgments),
              "manifest_sha256": source_hash(DIRECTORY / "manifest.json"),
              "candidates": record.get("dev", {})}
    write_json(DIRECTORY / "pilot-verification.json", report)
    if not passed:
        raise ValueError("Bounded pilot produced no valid calibrated, diversity-audited judgments")
    return report


def activate():
    report = read_json(DIRECTORY / "pilot-verification.json")
    if not report["passed"] or report["manifest_sha256"] != source_hash(DIRECTORY / "manifest.json"):
        raise ValueError("Pilot verification does not match the frozen challenge corpus")
    if active("prose-harness.service"):
        raise ValueError("Research service is already active; refusing a duplicate launch")
    env_path = ROOT / ".env"
    lines = env_path.read_text().splitlines()
    lines = [line for line in lines if not line.startswith("NOVEL_PROSE_BENCHMARK_VERSION=")]
    lines.append("NOVEL_PROSE_BENCHMARK_VERSION=" + VERSION)
    write_atomic(env_path, "\n".join(lines) + "\n")
    command = (f'exec systemd-inhibit --what=idle:sleep --who=prose-harness '
               '--why="Continuous novel prose research" "harness2/.venv/bin/harness2" '
               '--bench novel_prose --substrate cx --mode parallel,sequential --workers 1 --continuous '
               '>> "runs/logs/prose-harness.log" 2>&1')
    subprocess.run(["systemd-run", "--user", "--unit=prose-harness", "--description=Continuous novel prose research",
                    f"--working-directory={ROOT}", "/bin/bash", "-c", command], check=True)
    time.sleep(20)
    if not active("prose-harness.service"):
        raise RuntimeError("Continuous research service failed startup")
    print("Verified continuous challenge research is active", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    wait_for_inputs(args.wait)
    assessment = DIRECTORY / "calibration-verification.json"
    if assessment.is_file() and read_json(assessment).get("passed"):
        report = read_json(assessment)
    else:
        report = verify()
    if not report["passed"]:
        raise ValueError("Judge disagreed excessively with held-out human calibration decisions")
    print(f"Calibration verified: {report['agreement']:.1%} agreement", flush=True)
    pilot()
    print("Bounded challenge pilot passed", flush=True)
    if args.resume:
        activate()


if __name__ == "__main__":
    main()
