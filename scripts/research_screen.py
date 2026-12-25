"""Matched Track A screens. No writer, literary judge, promotion or retries."""

import argparse
import json
import random
import time
from collections import Counter
from pathlib import Path
from statistics import mean

from scripts import prose_experience as memory
from scripts import research_cpu_portfolio as cpu
from scripts import research_evidence as evidence
from scripts.evolution import _edit_ratio
from scripts.prose_common import read_json, write_json
from scripts.research_cases import digest
from scripts.research_data import checked_file, pairs
from scripts.research_signals import signals
from scripts.research_split import sha
from scripts.sealed_exclusion import Exclusion
from scripts.wqrm_shadow import SHADOW

ROOT = cpu.ROOT
SOURCES = ("lamp", "helpsteer3", "iterater-doc", "iterater-sent")
JOURNAL = ROOT.parent / "track-a-journal.jsonl"


def panel(role):
    seen = set()
    for source in SOURCES:
        for row in pairs(role, source):
            if row["component"] in seen or not 50 <= len(row["before"].split()) <= 1400:
                continue
            seen.add(row["component"])
            yield row


def summarize(rows):
    def group(members):
        return dict(
            n=len(members),
            changed=sum(r["changed"] for r in members),
            substantial=sum(r["retained"] >= 0.03 for r in members),
            no_target=sum(not r["targets"] for r in members),
            no_proposal=sum(not r["available"] for r in members),
            max_seconds=max(r["seconds"] for r in members),
            rules=Counter(k for r in members for k in r["rules"]),
            **{
                k: mean(x[k] for x in members)
                for k in (
                    "retained",
                    "wqrm",
                    "density",
                    "antislop",
                    "style",
                    "distance",
                    "seconds",
                    "observed",
                )
            },
        )

    result = {}
    for name in sorted({r["method"] for r in rows}):
        sub = [r for r in rows if r["method"] == name]
        result[name] = {
            "all": group(sub),
            "lamp": group([r for r in sub if r["source"] == "lamp"]),
            "high": group([r for r in sub if r["original_density"] >= 20]),
        }
    return result


def freeze_inputs():
    code = Path(__file__).parent
    files = [
        "research_screen",
        "research_cpu_portfolio",
        "research_polish",
        "research_cpu_worker",
        "research_fit",
        "research_signals",
        "research_cpu",
        "wqrm_shadow",
        "evolution",
    ]
    return dict(
        model=sha(cpu.MODEL),
        fit=sha(checked_file("fit.json")),
        code={name: sha(code / (name + ".py")) for name in files},
        design=sha(ROOT / "DESIGN.md"),
    )


def report_edit(row, name, opt):
    a, b, ref = row["before"], opt["text"], row["after"]
    if opt["seconds"] >= 60 or not 0.75 <= len(b.split()) / len(a.split()) <= 1.30:
        raise ValueError("Runtime or length")
    w = SHADOW.score(a, b)
    if w["status"] != "ok":
        raise ValueError("Missing WQRM")
    s = signals(a, b, genre="literary-fiction" if row["source"] == "lamp" else "")
    return dict(
        component=row["component"],
        source=row["source"],
        id=row["id"],
        method=name,
        changed=a != b,
        retained=_edit_ratio(a, b),
        wqrm=w["delta"],
        original_density=s["draft_slop"],
        density=s["draft_slop"] - s["candidate_slop"],
        antislop=s["antislop_delta"],
        style=s["style_continuity_delta"],
        distance=_edit_ratio(a, ref) - _edit_ratio(b, ref) if a != b else 0.0,
        observed=cpu.contribution(w["delta"], s),
        peak_mib=w["peak_rss_mib"],
        calls=0,
        literary="unjudged",
        output_digest=digest(b),
        **{k: v for k, v in opt.items() if k != "text"},
    )


def baseline(text):
    from scripts import research_cpu

    start = time.monotonic()
    alt = research_cpu.run(
        "",
        dict(
            draft=text,
            method="algorithmic",
            action="rewrite",
            context_before="",
            items=[],
        ),
    )
    if text != alt:
        research_cpu.clean_output(text, alt)
    return dict(
        text=alt,
        seconds=time.monotonic() - start,
        targets=int(text != alt),
        available=int(text != alt),
        veto={},
        rules=["starter"] if text != alt else [],
    )


def save_lesson(folder, summary):
    # No scores or prose are exported to shared memory.
    citations = []
    lessons = []
    for method, r in summary.items():
        if method not in ("classifier", "search", "diction"):
            continue
        family = {"search": "hybrid", "diction": "algorithmic"}.get(method, method)
        obs = dict(
            method=method,
            assigned=r["all"]["n"],
            skips=r["all"]["n"] - r["all"]["substantial"],
            fidelity=0,
            uncertain=0,
            errors=0,
            validator_vetoes={},
            echo_targets=0,
            malformed_or_truncated_replies=0,
            fidelity_failures={"introduced": {}},
            lever=method,
            changed=r["all"]["changed"],
            literary=0,
        )
        key = digest(obs)[:20]
        citations.append(dict(id=key, observation=obs, family=family))
        if not r["lamp"]["substantial"]:
            message = "Limited coverage. Compare editing a connected beat with isolated substitutions. Keep unchanged inputs in the denominator."
        elif method == "search":
            message = "Selection and measurement share a reward. Examine changes against independent evidence before trusting a score increase."
        else:
            message = "Editing volume alone has no fidelity evidence. Check clause alignment and agency before increasing scope."
        lessons.append(
            memory._lesson(
                "CPU screen of " + method,
                message,
                [key],
                "no observed effect",
                "high",
                method,
            )
        )
    if citations:
        record = memory._record(folder, citations, lessons, kind="track-a-screen")
        index = Exclusion()
        store = ROOT / "memory"
        if memory._store_record(store, record) != record:
            raise ValueError("Memory conflict")
        evidence.remember(
            ROOT / "_procedures", index, record, dict(memory=digest(record))
        )
        if not evidence.retrieve(ROOT / "_procedures", index, "hybrid"):
            raise ValueError("Missing lesson")


def history():
    return (
        [json.loads(line) for line in JOURNAL.read_text().splitlines()]
        if JOURNAL.exists()
        else []
    )


def append(record):
    with JOURNAL.open("a") as f:
        f.write(json.dumps(record, allow_nan=False) + "\n")


def eligible(r):
    return (
        r["all"]["observed"] > 0
        and r["lamp"]["observed"] > 0
        and r["lamp"]["changed"]
        and (r["lamp"]["substantial"] > 0 or r["lamp"]["density"] > 0)
    )


def freeze(methods):
    past = history()
    if (
        not past
        or past[-1]["status"] != "screened"
        or not 1 <= len(methods) <= 2
        or len(set(methods)) != len(methods)
    ):
        raise ValueError("Invalid finalists")
    row = past[-1]
    if row["binding"] != freeze_inputs():
        raise ValueError("Candidate changed after screen")
    folder = ROOT / row["name"]
    review = read_json(folder / "review.json")
    outputs = set()
    records = read_json(folder / "rows.json")
    if digest(records) != row["receipt"]:
        raise ValueError("Changed screen")
    for method in methods:
        if method not in review["safe"] or not eligible(row["summary"][method]):
            raise ValueError("No safe exploratory evidence")
        outputs.add(
            digest([x["output_digest"] for x in records if x["method"] == method])
        )
    if len(outputs) != len(methods):
        raise ValueError("Duplicate methods")
    data = dict(
        methods=methods,
        baseline="rd-v1",
        binding=freeze_inputs(),
        review=sha(folder / "review.json"),
        journal=sha(JOURNAL),
        explore=row["receipt"],
    )
    with (ROOT / "frozen.json").open("x") as f:
        json.dump(data, f, indent=2)
    print("Frozen", digest(data))


def run(role, hypothesis):
    past = history()
    if role == "explore":
        if (ROOT / "frozen.json").exists() or len(past) >= 8:
            raise ValueError("Evolution closed")
        if len(past) >= 2 and all(r.get("plateau") for r in past[-2:]):
            raise ValueError("Plateau")
        if not hypothesis:
            raise ValueError("Missing hypothesis")
        name = f"cycle-{len(past) + 1:02}"
        methods = cpu.METHODS
    else:
        frozen = read_json(ROOT / "frozen.json")
        if frozen["binding"] != freeze_inputs() or sha(JOURNAL) != frozen["journal"]:
            raise ValueError("Changed confirmation binding")
        name = "confirmation"
        methods = frozen["methods"]
    folder = ROOT / name
    folder.mkdir(exist_ok=False)
    config = dict(
        name=name,
        role=role,
        methods=methods,
        hypothesis=hypothesis,
        binding=freeze_inputs(),
    )
    write_json(folder / "plan.json", config)
    # Reserve the entire confirmation exposure once, before loading any row.
    if role == "confirm":
        with (ROOT / "exposed.lock").open("x") as handle:
            handle.write(digest(frozen))
    try:
        cpu.verify_model()
        data = list(panel(role))
        if len(data) != {"explore": 248, "confirm": 181}[role]:
            raise ValueError("Incomplete panel")
        if role == "confirm":
            seen = {
                r["component"] for r in read_json(ROOT / past[-1]["name"] / "rows.json")
            }
            if any(r["component"] in seen for r in data):
                raise ValueError("Exposure collision")
        results = []
        diffs = {}
        for i, row in enumerate(data):
            a = row["before"]
            options = cpu.screen(a, methods)
            if role == "confirm":
                options["rd-v1"] = baseline(a)
            for method, opt in options.items():
                result = report_edit(row, method, opt)
                results.append(result)
                if role == "explore" and result["changed"]:
                    key = digest([a, opt["text"]])
                    diff = diffs.setdefault(
                        key,
                        dict(
                            key=key,
                            source=row["source"],
                            methods=[],
                            before=a,
                            after=opt["text"],
                            ratio=result["retained"],
                        ),
                    )
                    diff["methods"].append(method)
            if (i + 1) % 20 == 0:
                write_json(folder / "rows.json", results)
                print(name, i + 1, flush=True)
        write_json(folder / "rows.json", results)
        summary = summarize(results)
        write_json(folder / "summary.json", summary)
        if role == "explore":
            samples = list(diffs.values())
            random.Random(20261225).shuffle(samples)
            write_json(folder / "diffs.json", samples)
            save_lesson(folder, summary)
        for m, r in summary.items():
            print(
                m,
                [
                    (
                        k,
                        v["n"],
                        v["changed"],
                        v["substantial"],
                        round(v["retained"] * 100, 4),
                        round(v["observed"], 5),
                    )
                    for k, v in r.items()
                ],
            )
        config.update(status="screened", summary=summary, receipt=digest(results))
        if role == "explore":
            previous = [r.get("frontier", [0.0, 0.0]) for r in past] + [[0.0, 0.0]]
            old = [max(col) for col in zip(*previous)]
            current = [
                max(r["all"][key] for r in summary.values())
                for key in ("observed", "retained")
            ]
            config.update(
                frontier=current,
                plateau=current[0] - old[0] < 0.02 and current[1] - old[1] < 0.005,
            )
            print("Frontier", current, "plateau", config["plateau"])
        append(config)
    except BaseException as error:
        append(config | dict(status="failed", error=type(error).__name__))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("explore", "freeze", "confirm"))
    parser.add_argument("--hypothesis")
    parser.add_argument("--methods", nargs="+", choices=cpu.METHODS)
    args = parser.parse_args()
    if args.mode == "freeze":
        freeze(args.methods)
    else:
        run(args.mode, args.hypothesis)
