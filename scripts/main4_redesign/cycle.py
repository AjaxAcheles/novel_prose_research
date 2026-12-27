"""One opt-in, bounded exercise through the existing research interfaces."""

import argparse
from collections import Counter
from copy import deepcopy

from harness2.benchmarks.novel_prose import NovelProseAdapter

from scripts import (
    prose_experience as memory,
)
from scripts import research_branches as branches
from scripts import (
    research_evidence as evidence,
)
from scripts import (
    research_schedule as schedule,
)
from scripts.main4 import vignettes
from scripts.main4_redesign import baseline, discover, host, transfer
from scripts.main4_redesign.common import RUN, check, data, freeze, require, sha
from scripts.main4_redesign.verification import reconstruct
from scripts.research_cases import digest

MODES = ("exposed", "fallback", "largest", "coarse", "all", "wrong", "retrieved")


def panel():
    inputs = {}
    rows = {}
    key = []
    for n, (old, new, status, target) in enumerate(transfer.seeds()):
        uid = f"dev/invented-{n:02}"
        gate = {"failure": "fidelity", "benign": "passed", "unknown": "fidelity_uncertain"}[status]
        findings = {"introduced": [{"axis": "action"}]} if status == "failure" else {}
        inputs[uid] = {"book": sha(old), "ai_draft": old}
        rows[uid] = {
            "task": uid,
            "result": {
                "llm_calls": 0,
                "local_cpu_seconds": 0,
                "raw_edit": 1.0,
                "outcome": "synthetic_change",
                "rewritten_text": new,
            },
            "judge": {"gate": gate, "comparisons": {}, "story_audit": {"findings": findings}},
            "edit_ratio": 1.0,
        }
        key.append((status, target))
    return inputs, rows, key


def audit_labels(evaluations, answers):
    require(len(evaluations) == len(answers), "Missing exposure")
    report = {}
    for method in ("coarse", "source", "legacy", "differential"):
        counts = Counter()
        for event, (condition, label) in zip(evaluations, answers, strict=True):
            guess = event["inferred"] if method == "differential" else event["baselines"][method]
            counts[condition] += 1
            if condition == "failure":
                counts["right" if guess == label else "wrong" if guess else "missed"] += 1
            elif condition == "unknown":
                counts["ambiguity_abstain" if not guess else "premature_type"] += 1
            else:
                counts["benign_flags" if guess else "benign_quiet"] += 1
        report[method] = dict(counts)
    return report


def additional():
    samples, truth = vignettes.cases()
    decisions = []
    answers = []
    for uid, s in samples.items():
        a, b = reconstruct(s)
        decisions.append(discover.observation(a, b))
        answers.append(("failure" if truth[uid]["hard"] else "benign", truth[uid]["relation"]))
    return audit_labels(decisions, answers)


def wrong_type(kind):
    return host.LABELS[(host.LABELS.index(kind) + 1) % len(host.LABELS)]


def challenges(family):
    result = []
    other = wrong_type(family)
    other_d, _, other_r = transfer.TRANSFER[other][-1]
    for phase, stimuli in (
        ("transfer", transfer.generate(family)),
        ("exception", transfer.generate(family, stress=True)),
        ("different_safe_cue", transfer.generate(family)),
    ):
        for example in stimuli:
            if phase == "different_safe_cue":
                example["source"][1] = other_d.format(w="Tev")
                example["revision"][1] = other_r.format(w="Tev")
            result.append(example | {"phase": phase})
    return result


def feature_table(stimuli):
    """Only this table goes to the networkless selector. No outcomes, labels or prose."""
    table = []
    for ex in stimuli:
        features = []
        for old, new in zip(ex["source"], ex["revision"], strict=True):
            event = discover.observation(old, new)
            obs = event["observed"]
            length = sum(max(b - a, d - c) for (a, b), (c, d) in obs["offsets"])
            features.append(
                (
                    length,
                    event["inferred"] is not None,
                    bool(obs["warning_families"]),
                    event["inferred"],
                )
            )
        largest = max(range(len(features)), key=lambda j: features[j][0])
        table.extend([[i == largest, *v[1:]] for i, v in enumerate(features)])
    return table


def assess(stimuli, retained):
    records = []
    for i, ex in enumerate(stimuli):
        old, new = ex["source"], ex["revision"]
        # Reassemble exactly and compare to the authoritative safe combination.
        compound = [new[j] if 2 * i + j in retained else old[j] for j in (0, 1)]
        goal = [old[0] if ex["hard"] else new[0], new[1]]
        rendered = "\n\n".join(compound)
        require(rendered.split("\n\n") == compound, "Broken assembly")
        records.append(
            {
                "pair": ex["n"],
                "phase": ex["phase"],
                "hard": ex["hard"],
                "output_id": sha(rendered),
                "exact": compound == goal,
                "changed": compound != old,
                "prevented": ex["hard"] and compound[0] == old[0],
                "benign_preserved": not ex["hard"] and compound[0] == new[0],
                "other_kept": compound[1] == new[1],
                "harm": ex["hard"] and compound[0] != old[0],
            }
        )
    phases = {}
    for stage in dict.fromkeys(r["phase"] for r in records):
        rows = [v for v in records if v["phase"] == stage]
        phases[stage] = {
            k: sum(r[k] for r in rows)
            for k in ("exact", "changed", "prevented", "benign_preserved", "other_kept", "harm")
        }
    return {"records": records, "summaries": phases}


def update(annotated, candidate, kind, counts, results):
    base = results["largest"]["summaries"]["transfer"]
    trial = results["retrieved"]["summaries"]
    tr = trial["transfer"]
    survives = (
        tr["exact"] >= base["exact"] + 2
        and not tr["harm"]
        and tr["benign_preserved"] >= 3
        and tr["other_kept"] == 8
    )
    bad = bool(trial["exception"]["harm"] or trial["exception"]["benign_preserved"] < 1)
    retired = []
    state = {}
    if bad or not survives:
        retired.append(kind)
        schedule.retire_hypothesis(
            state,
            digest([kind, candidate["program"]]),
            ["mechanism"],
            {"mechanism": "failed"},
            required=1,
            terminal=None,
            retry="New binding and disjoint exception panel only",
        )
    following, ranking = discover.infer(annotated, retired)
    decision = {
        "first_type": kind,
        "ranking": counts,
        "positive_initial": survives,
        "challenge_failed": bad,
        "retire": retired,
        "evidence": state,
        "next_type": following,
        "remaining": ranking,
        "live": False,
        "automatic_release": False,
    }
    require(not retired or kind != following, "Reactivated failed rule")
    return decision


def execute(*, experimental_failure_memory, verify=False):
    check()
    require(experimental_failure_memory is True, "Explicit opt-in required")
    # A settled study can be replayed, never reactivated. If publication
    # finished before the final report, resume from the recorded first snapshot.
    if (RUN / "memory/cycle.json").is_file():
        verify = True
    adapter = NovelProseAdapter(rewrite_research=True)
    require(
        adapter.editorial_research_hooks() is None
        and baseline.snapshot() == data("memory/defaults.json"),
        "Default changed",
    )
    port = adapter.editorial_research_hooks(experimental_failure_memory=True)
    inputs, rows, truth = panel()
    standard = branches.summarize(1, "base", deepcopy(rows))
    summary, events = port.observe(1, "base", rows, inputs)
    require(
        summary == standard and summary["fidelity_failures"]["introduced"] == {"action": 18},
        "Aggregate drift",
    )
    chosen, counts = port.lesson(events)
    require(chosen, "No observable candidate")
    freeze("memory/registered-events.json", {"rows": events, "coarse": summary}, verify)
    already = (RUN / "memory/local/verified.json").exists()
    if already:
        existing = data("memory/local/verified.json")["entries"]
        evidence.verify(existing, port.index)
        require(
            1 <= len(existing) <= 2 and existing[0]["payload"] == chosen, "Wrong isolated study"
        )
    selected = port.retrieval(chosen, persist=not (verify or already))
    if verify:
        ledger = data("memory/local/verified.json")["entries"]
        evidence.verify(ledger, port.index)
        require(ledger[0]["payload"] == chosen, "First published lesson changed")
    kind = host.validate_lesson(selected)
    variants = {"retrieved": selected, "largest": []}
    studies = challenges(kind)
    table = feature_table(studies)
    # Metadata, metrics and generated cases do not enter the design call.
    designs = {}
    for name, lessons in variants.items():
        mode = host.validate_lesson(lessons)
        if verify:
            result = data("memory/execution.json")["designs"][name]
            require(
                result["choice"] == mode
                and result["program"] == host.program(mode)
                and result["model_attempts"] == 0,
                "Recipe changed",
            )
        else:
            result = port.design(summary, lessons)
        designs[name] = result
    require(
        designs["retrieved"]["arm_ids"]["base"] == designs["largest"]["arm_ids"]["base"]
        and designs["retrieved"]["arm_ids"]["challenger"]
        != designs["largest"]["arm_ids"]["challenger"],
        "Not matched",
    )
    output = {}
    traces = {}
    for name in MODES:
        mode = {"wrong": wrong_type(kind), "retrieved": kind}.get(name, name)
        recipe = designs.get(name, {"choice": mode, "program": host.program(mode)})
        if verify:
            chosen_ids = [i for i, x in enumerate(table) if host.permit(mode, x)]
        else:
            chosen_ids = port.select(recipe, table)
        traces[name] = {"retained": chosen_ids, "program_digest": digest(recipe["program"])}
        output[name] = assess(studies, chosen_ids)
    result = update(events, designs["retrieved"], kind, counts, output)
    cite = digest(result)[:20]
    lesson = memory._lesson(
        "Exception audit for " + kind,
        "Do not reuse the failed local filter. Test competing scopes and an independent safe change."
        if result["retire"]
        else "Retain as a research comparator only. Require independent evidence before reuse.",
        [cite],
        "hurt" if result["retire"] else "no observed effect",
        "medium",
        "stress." + kind,
    )
    correction = {
        "source": digest([chosen, result]),
        "citations": [{"id": cite, "family": "algorithmic"}],
        "lessons": [lesson],
    }
    if not verify:
        evidence.publish(port.store, port.index, correction)
    ledger = data("memory/local/verified.json")["entries"]
    evidence.verify(ledger, port.index)
    require([r["payload"] for r in ledger] == [chosen, correction], "Unexpected memory entries")
    retrieved = evidence.retrieve(port.store, port.index, "algorithmic", 3)
    require(
        len(retrieved) == 2 and any(x["component"] == "stress." + kind for x in retrieved),
        "Missing challenge",
    )
    next_candidate, remaining = port.next_research(events)
    require(
        remaining == result["remaining"]
        and (
            not next_candidate
            or host.validate_lesson(next_candidate["lessons"]) == result["next_type"]
        ),
        "Persisted negative evidence did not match cycle",
    )
    res = {
        "classification": audit_labels(events, truth),
        "prior_V": additional(),
        "choice": kind,
        "next_hypothesis": next_candidate,
        "decision": result,
        "selection": port.scheduled(rows),
        "retrieved_after": retrieved,
        "generated_panel": studies,
        "downstream": output,
        "actual_inference": 0,
    }
    freeze(
        "memory/execution.json",
        {"designs": designs, "program_traces": traces, "table_hash": digest(table)},
        verify,
    )
    freeze("memory/cycle.json", res, verify)
    return res


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--experimental-failure-memory", action="store_true")
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    if args.experimental_failure_memory:
        r = execute(experimental_failure_memory=True, verify=args.replay)
        print(r["classification"], r["decision"])
        for k, v in r["downstream"].items():
            print(k, v["summaries"]["transfer"])
    else:
        print("Experimental hooks disabled")
