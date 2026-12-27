"""T. CPU-only end-to-end host measurements. No model service or scoring calls."""

# Record the interpreter-side setup cost before importing the study.
# ruff: noqa: E402
import sys
import time

START_WALL = time.perf_counter()
START_CPU = time.process_time()
import json
import math
import os
import resource
import statistics
import subprocess

from scripts.main4 import alignment, editorial, nomination, operations, scenes
from scripts.main4.common import RUN, encode, freeze, offline, require, sha

MODES = ("identity", "automatic", "assisted")
SIDS = tuple(f"{n:02d}" for n in range(1, 7))


def request(sid, mode, clock=time.monotonic, seconds=55.0):
    require(mode in MODES and sid in SIDS, "Unknown test input")
    begin = clock()
    cpu = time.process_time()
    last = begin
    stages = {}

    def step(name):
        nonlocal last
        now = clock()
        stages[name] = now - last
        last = now
        if now >= begin + seconds:
            raise TimeoutError

    sc = scenes.sources()[sid]
    a = sc["draft"]
    offered = []
    candidate = a
    reason = "identity"
    final = a
    questions = 0
    count = 0
    raw_status = "none"
    try:
        step("read_verify_all_sources")
        if mode != "identity":
            # Whole input is present, including the real prefix and supplied outline.
            target = nomination.shortlist(nomination.rank(a), "combined", 3)
            projection = scenes.project(sc)
            require(len(encode(projection)) <= 35000 and target, "Missing evidence")
            proposed = operations.propose(a, sc["prefix"], tuple(sc["contract"]["locks"]))
            offered = operations.choose(proposed, 3)
            step("locate")
            if mode == "automatic":
                candidate = operations.paint(a, offered)
                count = len(offered)
            else:
                candidate, edits = scenes.apply(a, editorial.PATCH[sid])
                count = len(edits)
            step("construct")
            prediction = alignment.legacy.inspect(
                a, candidate, context_before=sc["prefix"], outline=" ".join(projection["outline"])
            )
            info = alignment.plan(a, candidate, prediction["typed"]["alerts"])
            questions = len(alignment.select(info, "largest", 3))
            raw_status = prediction["typed"]["action"]
            step("check_and_align")
            # This is a conservative *mechanical* shadow policy. No human or v5 verdict.
            keep = (
                []
                if raw_status != "allow" or not scenes.locks_ok(sc, candidate)
                else range(len(info["groups"]))
            )
            result = alignment.assemble(a, candidate, info, keep)
            if result["status"] != "assembled" or not scenes.locks_ok(sc, result["text"]):
                reason = "invalid"
            elif candidate == a:
                reason = "no_candidate"
            elif result["text"] == a:
                reason = "review"
            else:
                final = result["text"]
                reason = "uncertified_shadow_comparison"
            step("assemble_both_joins")
        wire = encode({"text": final, "status": reason})
        step("serialize")
    except (TimeoutError, ValueError) as exc:
        reason = "timeout" if isinstance(exc, TimeoutError) else "review_unsupported"
        final = a
        wire = encode({"text": a, "status": reason})
    result = {
        "sid": sid,
        "mode": mode,
        "stages": stages,
        "words": len(a.split()),
        "slots": len(offered),
        "operations": count,
        "questions": questions,
        "proposal_words": len(candidate.split()),
        "typed": raw_status,
        "decision": reason,
        "changed_return": a != final,
        "output_hash": sha(final),
        "response_bytes": len(wire.encode()),
        "proposal_hash": sha(candidate),
        "process_cpu": time.process_time() - cpu,
        "wall": clock() - begin,
    }
    result["max_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return result


def sample(rows, field):
    xs = sorted(r[field] for r in rows)
    return {
        k: round(v, 7)
        for k, v in (
            ("n", len(xs)),
            ("median", statistics.median(xs)),
            ("p95", xs[math.ceil(0.95 * len(xs)) - 1]),
            ("max", xs[-1]),
            ("total", sum(xs)),
        )
    }


def validate(data):
    require(set(data["summary"]) == set(MODES), "Incomplete benchmark")
    for mode in MODES:
        cold = [r for r in data["cold"] if r["mode"] == mode]
        warm = [r for r in data["warm"] if r["mode"] == mode]
        require(len(cold) == 6 and len(warm) == 30, "Missing timing repetitions")
        require(
            all({r["sid"] for r in group} == set(SIDS) for group in (cold, warm)), "Case coverage"
        )
        for r in cold + warm:
            require(0 <= r["wall"] < 60 and 0 <= r["process_cpu"] < 60, "CPU host deadline")
            require(
                any(
                    r["sid"] == x["sid"]
                    and r["output_hash"] == x["output_hash"]
                    and r["proposal_hash"] == x["proposal_hash"]
                    and r["decision"] == x["decision"]
                    for x in cold
                ),
                "Nonrepeatable result",
            )
        for name, rr in (("cold", cold), ("warm", warm)):
            for key in ("wall", "process_cpu", "max_rss_kib"):
                require(
                    sample(rr, key) == data["summary"][mode][name][key], "Timing summary mismatch"
                )
    require(data["injected_timeout"] == "timeout" and data["inference"] == 0, "Deadline exercise")


def benchmark():
    offline()
    require(not (RUN / "timing/host.json").exists(), "Refusing to overwrite measurements")
    cold = []
    warm = []
    summary = {}
    for mode in MODES:
        for sid in SIDS:
            start = time.perf_counter()
            c = resource.getrusage(resource.RUSAGE_CHILDREN)
            result = subprocess.run(
                [sys.executable, "-B", "-m", "scripts.main4.timing", "child", sid, mode],
                check=True,
                capture_output=True,
                text=True,
                timeout=59,
                env={
                    "HARNESS2_NO_DOTENV": "1",
                    "PYTHONDONTWRITEBYTECODE": "1",
                    "PYTHONPATH": os.environ["PYTHONPATH"],
                    "PATH": "/usr/bin:/bin",
                    "LANG": "C.UTF-8",
                },
            )
            after = resource.getrusage(resource.RUSAGE_CHILDREN)
            elapsed = time.perf_counter() - start
            r = json.loads(result.stdout)
            r["stage_wall"] = r["wall"]
            r["wall"] = elapsed
            r["process_cpu"] = (after.ru_utime + after.ru_stime) - (c.ru_utime + c.ru_stime)
            cold.append(r)
    for j in range(5):
        for sid in SIDS:
            for mode in MODES[j % 3 :] + MODES[: j % 3]:
                warm.append(request(sid, mode))
    for mode in MODES:
        summary[mode] = {
            name: {
                key: sample([r for r in rows if r["mode"] == mode], key)
                for key in ("wall", "process_cpu", "max_rss_kib")
            }
            for name, rows in (("cold", cold), ("warm", warm))
        }
    ticks = iter([0.0, 0.01, 0.02, 55.1, 55.101])
    fail = request("06", "assisted", clock=lambda: next(ticks))
    require(not fail["changed_return"] and fail["decision"] == "timeout", "Late fallback")
    report = {
        "cold": cold,
        "warm": warm,
        "summary": summary,
        "inference": 0,
        "injected_timeout": fail["decision"],
        "hardware": {
            "cpu": "AMD Ryzen AI 9 365",
            "visible_logical_cpus": os.cpu_count(),
            "visible_mem_bytes": os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"),
            "python": sys.version.split()[0],
            "worker_threads": 1,
        },
        "scope": "Local deterministic and fallback work only. All six source files verified per request. No charged calls.",
    }
    validate(report)
    freeze("timing/host.json", report)
    return summary


if __name__ == "__main__":
    if sys.argv[1:2] == ["child"]:
        row = request(sys.argv[2], sys.argv[3])
        row["including_imports"] = time.perf_counter() - START_WALL
        row["cpu_including_imports"] = time.process_time() - START_CPU
        print(encode(row))
    else:
        print(benchmark())
