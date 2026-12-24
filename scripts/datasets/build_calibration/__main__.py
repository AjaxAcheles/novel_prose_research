"""Bounded smoke run only. No full-corpus switch or writer transport."""
import argparse
import fcntl
import os
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from scripts.datasets.ingest import digest, private_store
from scripts.datasets.fetch import budget
from scripts.datasets.registry import ROOT, canonical, require
from scripts.datasets.isolation import fingerprint
from scripts.prose_common import RUNS, write_json
from scripts.prose_reward import RUBRIC_VERSION
from . import load, select, RELEASE, MODEL
from .checkpoints import Ledger, Stop, InvalidVotes, compare

SEED = 17
CAP = 96


def configuration(sample):
    paths = [Path(__file__).with_name(name) for name in ("__init__.py", "checkpoints.py", "__main__.py")]
    paths += [Path("scripts")/name for name in ("evaluate_prose.py", "prose_common.py", "prose_reward.py", "candidate_isolation.py")]
    return dict(release=RELEASE, model=MODEL, reasoning="medium", profile="empty",
                profile_sha256=fingerprint(""), rubric=RUBRIC_VERSION, seed=SEED,
                cli=subprocess.check_output(["codex","--version"], text=True).strip(),
                code={p.name:digest(p) for p in paths}, cap=CAP,
                selection=fingerprint(canonical([r["id"] for r in sample])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", choices=["lamp,wpb"], default="lamp,wpb")
    parser.add_argument("--per-source", type=int, choices=[20], default=20)
    parser.add_argument("--orders", choices=["both"], default="both")
    parser.add_argument("--seed", type=int, choices=[SEED], default=SEED)
    parser.add_argument("--max-requests", type=int, choices=[CAP], default=CAP)
    parser.add_argument("--resume", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    with private_store(ROOT):
        budget(ROOT, 30_000_000)
        rows, excluded = load()
        sample = select(rows)
        require(len(sample)==40 and len({r["group"] for r in sample})==40, "smoke coverage shortfall")
        config = configuration(sample)
        version = fingerprint(canonical(config))
        print(version, Counter((r["source"], r["length"]) for r in sample), flush=True)
        if not args.execute:
            return
        require(args.resume, "execution requires --resume")
        folder = ROOT / "public_calibration"
        folder.mkdir(exist_ok=True)
    with (folder/"smoke.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pin = folder/"version"
        if pin.exists():
            require(pin.read_text() == version, "new namespace requires budget review")
        else:
            pin.write_text(version)
        ledger = Ledger(folder/"smoke.sqlite", CAP)
        results, errors = {}, Counter()
        def run(row):
            return compare(row, ledger, version, SEED)
        with ThreadPoolExecutor(max_workers=4) as pool:
            jobs = {pool.submit(run, row):row for row in sample}
            for job in as_completed(jobs):
                row = jobs[job]
                try:
                    results[row["id"]] = job.result()
                except InvalidVotes:
                    errors["invalid"] += 1
                except Stop as exc:
                    errors[str(exc)] += 1
                except Exception:
                    ledger.stop.set()
                    errors["unexpected"] += 1
                    raise
                finally:
                    print("complete", len(results), "attempts", ledger.counts(), "errors", errors, flush=True)
                    write_json(folder/"results.json", dict(config=config, results=results, errors=errors,
                                                          attempts=ledger.counts()))
        from .report import publish
        publish(rows, excluded, sample, config, results, errors, ledger.counts())
        if len(results) != 40:
            raise SystemExit("partial smoke test")


if __name__ == "__main__":
    main()
