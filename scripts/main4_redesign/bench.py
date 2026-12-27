"""H. Uncertified host previews. Never a production route or endorsement."""

# ruff: noqa: E402
import sys
import time

START = time.perf_counter()
CPU = time.process_time()

import math
import os
import resource
from statistics import median

from scripts.main4 import alignment, forms, scenes
from scripts.main4_redesign import codec, opportunity
from scripts.main4_redesign.common import (
    RUN,
    check,
    controls,
    data,
    encode,
    freeze,
    require,
    sha,
    size,
)
from scripts.research_cases import digest
from scripts.research_markers import compare

FORMATS = ("compact", "broad", "subset")
SCHEDULE = [(f"{i:02}", style) for i in range(1, 7) for style in FORMATS]


def plan(verify=False):
    check()
    for sid, scene, compact, broad, _ in controls():
        idx = data(f"representation/case-{sid}.json")
        for name in FORMATS:
            candidate = {
                "compact": compact,
                "broad": broad,
                "subset": (RUN / f"representation/subset-{sid}.txt").read_text().removesuffix("\n"),
            }[name]
            payload = {"source": sha(scene["draft"]), "expected": sha(candidate)}
            if name == "subset":
                slots = next(
                    x["ranges"]
                    for x in data("representation/slots.json")["rows"]
                    if x["source"] == sid and x["goal"] == name
                )
                from scripts.main4_redesign.represent import subset

                parts = subset(sid, scene, broad)[1]
                payload.update(
                    ranges=slots,
                    request=digest(opportunity.packet(scene, slots)),
                    response=encode({"text": [p[2] for p in parts]}),
                )
            else:
                wire = idx["variants"][name]["methods"]["attached"]["best_wire"]
                payload.update(response=encode({"text": wire}))
            freeze(f"timing/inputs/{sid}-{name}.json", payload, verify)


def request(sid, name):
    require((sid, name) in SCHEDULE, "Unknown timing job")
    check()
    scene = scenes.sources()[sid]
    text = scene["draft"]
    package = data(f"timing/inputs/{sid}-{name}.json")
    require(sha(text) == package["source"], "Stale draft")
    choices = opportunity.pick(opportunity.rank(scene["prefix"], text), "combined", 3)
    if name == "subset":
        rendered, receipt = opportunity.compose(
            scene, package["ranges"], package["response"], package["request"]
        )
        count = len(package["ranges"])
    else:
        ops = codec.parse(
            forms.parse(forms.obj(text=forms.TXT), package["response"], 65536)["text"]
        )
        rendered, receipt = codec.transaction(text, "attached", ops)
        count = len(ops)
    require(
        sha(rendered) == package["expected"]
        and rendered != text
        and codec.undo(rendered, receipt) == text
        and scenes.locks_ok(scene, rendered),
        "Wrong host output",
    )
    changes = compare(text, rendered)
    report = alignment.legacy.inspect(
        text,
        rendered,
        context_before=scene["prefix"],
        outline=" ".join(scene["contract"]["requirements"]),
    )
    info = alignment.plan(text, rendered, report["typed"]["alerts"])
    fresh = alignment.assemble(text, rendered, info, set(range(len(info["groups"]))))
    require(fresh["text"] == rendered and not fresh["bad_seams"], "Union mismatch")
    output = encode({"preview": rendered, "status": "unreviewed", "undo": receipt})
    return {
        "sid": sid,
        "mode": name,
        "word_count": len(text.split()),
        "candidate": sha(rendered),
        "preview_hash": sha(output),
        "output_bytes": size(output),
        "eligible_for_delivery": False,
        "operations": count,
        "nominated": [e["paragraph"] for e in choices],
        "alert_count": len(report["typed"]["alerts"]),
        "marker_alarm": bool(changes["veto"]),
        "groups": len(info["groups"]),
        "atoms": len(info["patches"]),
        "checks": fresh["checked_seams"],
    }


def worker(sid, name):
    require(
        os.environ.get("OPENBLAS_NUM_THREADS") == "1" and os.environ.get("OMP_NUM_THREADS") == "1",
        "Thread budget",
    )
    from scripts.main4_redesign.replay import guard

    # Enable the replay guard for all candidate work. Store metrics only after
    # successful completion in the invoking shell, never in the guarded worker.
    rejected = guard()
    trials = []
    start, process = START, CPU
    for i in range(3):
        result = request(sid, name)
        trials.append(
            dict(
                outcome=result,
                cold=i == 0,
                wall=time.perf_counter() - start,
                cpu=time.process_time() - process,
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            )
        )
        start, process = time.perf_counter(), time.process_time()
    require(not rejected, "Restricted read")
    print(encode(trials))


def execute(verify=False):
    plan(verify)
    log = []
    for sid, name in SCHEDULE:
        r = data(f"timing/traces/{sid}-{name}.json")
        require([v["cold"] for v in r] == [True, False, False], "Wrong temperature")
        expect = request(sid, name)
        require(
            all(
                v["outcome"] == expect
                and all(math.isfinite(v[k]) and v[k] > 0 for k in ("wall", "cpu", "peak_kib"))
                for v in r
            ),
            "Unstable outcome",
        )
        log.extend(r)
    out = {}
    for name in (*FORMATS, "all"):
        for cold in (True, False):
            rows = [x for x in log if x["cold"] == cold and name in ("all", x["outcome"]["mode"])]
            out[name + ("_cold" if cold else "_warm")] = {
                "n": len(rows),
                "all_within_5s": all(x["wall"] < 5 for x in rows),
                **{
                    k: {"max": max(r[k] for r in rows), "median": median(r[k] for r in rows)}
                    for k in ("wall", "cpu", "peak_kib")
                },
            }
    freeze("timing/summary.json", out, verify)
    return out


if __name__ == "__main__":
    if sys.argv[1:] == ["--plan"]:
        plan()
    elif sys.argv[1:] == ["--summary"]:
        print(execute())
    elif len(sys.argv) == 3:
        worker(*sys.argv[1:])
    else:
        raise ValueError("Specify a controlled task")
