"""Counts and verified procedural lessons. No score records or prose cross campaigns."""

from collections import Counter
from statistics import mean

from scripts import prose_experience as memory
from scripts.prose_common import ROOT, read_json
from scripts.research_cases import digest, local
from scripts.research_ledger import transaction
from scripts.research_split import sha
from scripts.story_contract import AXES
from scripts.sealed_exclusion import Exclusion

ARCHIVES = {
    "phase4-live-recast-01": "69ce45a2225b77c910c795ca885f6200f47ef82516e80c747e29141bcfa492b5",
    "phase4-live-intent-01": "020d1c33a081a732025fed020624727777f34cfe10ee17ecf82c0b5ad0a88269",
    "sealed-temperature-01": "cc5ae8668da675486268ed71522215abf22413ddcfce3870aab22606e7241f14",
}
CAMPAIGNS = ROOT / "runs/novel_prose/rewrite-research"


def diagnostics(rows):
    counts, veto, skipped = Counter(), Counter(), Counter()
    failures = {k: Counter() for k in ("introduced", "inherited", "ambiguous", "input_conflict")}
    metrics = {k: [] for k in ("wqrm_delta", "antislop_delta", "style_continuity_delta", "quality_gain")}
    for row in rows.values():
        r, j = row["result"], row["judge"]
        stats = r.get("diagnostics", {})
        for k in (
            "echo_targets",
            "cross_span_copy",
            "malformed_or_truncated_replies",
            "formatting",
            "complete_replies",
            "cpu_preclean_applied",
            "writer_accepted_targets",
            "attempted_words",
            "attempted_chars",
            "degeneration",
        ):
            counts[k] += stats.get(k, 0)
        veto.update(stats.get("validator_vetoes", {}))
        counts["rejected_targets"] += stats.get("rejected_targets",sum(stats.get("validator_vetoes",{}).values()))
        counts["selected_targets"] += r.get("selected", 0)
        counts["applied_edits"] += r.get("accepted", 0)
        counts["calls_used"] += r["llm_calls"]
        counts["cpu_seconds"] += r.get("local_cpu_seconds", 0)
        if j["gate"] == "skipped":
            skipped[j["reason"]] += 1
        for key, items in j.get("story_audit", {}).get("findings", {}).items():
            target = "inherited" if key == "unresolved" else key
            if target in failures:
                for item in items:
                    if item["axis"] not in AXES:
                        raise ValueError("Invalid axis")
                    failures[target][item["axis"]] += 1
        for k, vals in metrics.items():
            value = row.get("quality", {}).get(k)
            if k == "wqrm_delta" and row.get("wqrm_shadow", {}).get("status") == "ok":
                value = row["wqrm_shadow"]["delta"]
            if value is not None:
                vals.append(value)
    return dict(
        **counts,
        validator_vetoes=dict(veto),
        skipped_reasons=dict(skipped),
        fidelity_failures={k: dict(v) for k, v in failures.items()},
        sample_sizes={k: len(v) for k, v in metrics.items()},
        **{k: mean(v) if v else None for k, v in metrics.items()},
    )


def historical(name, root=CAMPAIGNS):
    path = local(root, name + "/final-report/diagnostics.json")
    if sha(path) != ARCHIVES[name]:
        raise ValueError("Unverified archive")
    data = read_json(path)
    if name == "sealed-temperature-01":
        a, b = [data["by_arm"][key] for key in ("base", "challenger")]
        echoes = [sum(x["spans"].get("exact_echo", 0) for x in r) for r in (a, b)]
        measure = dict(echo_targets=echoes, invalid=sum(x["parser"] != "complete" for x in a + b))
        cue = "Changing temperature on a recast"
        lesson = (
            f"Cooling from 0.9 to 0.3 increased echoes from {echoes[0]} to {echoes[1]}. "
            "Separate incomplete replies from validator losses. Neither arm yielded a faithful comparison."
        )
    else:
        a, b = [[r for r in data if r["arm"] == key] for key in ("base", "challenger")]
        if "recast" in name:
            copies = [sum(x["copy_count"] for x in r) for r in (a, b)]
            measure = dict(cross_span_copy=copies)
            cue = "Copied text in sentence slots"
            lesson = (
                f"Recasting reduced copying from {copies[0]} to {copies[1]}. "
                "Check intent and uncertainty before treating a larger edit as a gain."
            )
        else:
            rejected = [sum(x["gate"] == "fidelity" for x in r) for r in (a, b)]
            measure = dict(rejected=rejected)
            cue = "More instructions about intent"
            lesson = (
                "Both variants failed every judged rewrite. Fewer rejections reflected fewer "
                "eligible scenes. Compare the matched denominator and inspect causal drift."
            )
    if len(a) != 5 or len(b) != 5 or any(r["gate"] == "passed" for r in a + b):
        raise ValueError("Unexpected archive coverage")
    ref = digest([ARCHIVES[name], measure])[:20]
    return dict(
        source=ARCHIVES[name],
        citations=[dict(id=ref, family="hybrid", observation=measure)],
        lessons=[memory._lesson(cue, lesson, [ref], "no observed effect", "high", cue)],
    )


def verify(entries, index):
    prev = None
    seen = set()
    for row in entries:
        payload = row["payload"]
        if row["receipt"] != digest([prev, payload]) or payload["source"] in seen:
            raise ValueError("Changed procedural history")
        seen.add(payload["source"])
        allowed = {c["id"] for c in payload["citations"]}
        if not allowed:
            raise ValueError("Uncited memory")
        for item in payload["lessons"]:
            index.check(memory._checked_lesson(item, allowed))
        prev = row["receipt"]
    return prev


def publish(store, index, payload):
    with transaction(store, "verified", dict(entries=[])) as state:
        entries = state["entries"]
        prev = verify(entries, index)
        for row in entries:
            if row["payload"]["source"] == payload["source"]:
                if row["payload"] != payload:
                    raise ValueError("Source changed")
                return
        entries.append(dict(payload=payload, receipt=digest([prev, payload])))
        verify(entries, index)


def seed(store, index):
    for name in ARCHIVES:
        publish(store, index, historical(name))


def remember(store, index, record, report):
    if record["status"] != "complete" or digest(record) != report["memory"]:
        raise ValueError("Unverified reflection")
    refs = record["citations"]
    if any(digest(c["observation"])[:20] != c["id"] for c in refs):
        raise ValueError("Changed observation")
    # Store generic rules and opaque pointers only. Never mix numerical scores or task keys.
    citations = [dict(id=c["id"], family=c["family"]) for c in refs]
    lessons = [l for l in record["lessons"] if l["confidence"] != "low" and l["verdict"] != "confounded"]
    for item in refs:
        h = item["observation"]
        if h["fidelity"] or h["uncertain"] or h["skips"] or h["errors"] or h.get("constraints"):
            veto = h.get("rejected_targets",sum(h["validator_vetoes"].values()))
            axes = sorted(h["fidelity_failures"]["introduced"])
            lesson = (
                f"{h['assigned']} assignments, {h['echo_targets']} echoes, {veto} vetoes, "
                f"{h['malformed_or_truncated_replies']} malformed, {h['skips']} skipped, "
                f"{h['fidelity']} rejected, {h['uncertain']} uncertain. "
                + (f"{h['constraints']} constraint failures. " if h.get("constraints") else "") +
                f"Inspect {', '.join(axes) or 'attrition'} before repeating this direction."
            )
            lessons.append(
                memory._lesson(
                    "Screen under " + h["lever"],
                    lesson,
                    [item["id"]],
                    "no observed effect",
                    "high",
                    "attrition",
                )
            )
    publish(
        store,
        index,
        dict(source=digest([record["id"], report["memory"]]), citations=citations, lessons=lessons),
    )


def retrieve(store, index, family="hybrid", limit=3):
    path = local(store, "verified.json")
    if not path.exists():
        return []
    entries = read_json(path)["entries"]
    verify(entries, index)
    return index.check(
        memory.retrieve(store, family, limit, records=[dict(e["payload"], id=e["receipt"]) for e in entries])
    )


if __name__ == "__main__":
    index = Exclusion()
    shared = CAMPAIGNS / "_procedures"
    seed(shared, index)
    print(retrieve(shared, index))
