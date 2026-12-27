"""Project a scoped next research question through real Harness² evidence APIs, in memory."""

from copy import deepcopy

from scripts import prose_experience as memory
from scripts import research_evidence as evidence
from scripts.main4_redesign import boundary_check, cycle, host
from scripts.main4_redesign.common import check, data, freeze, require
from scripts.research_cases import digest


def extended(entries, proposal, index):
    parent = evidence.verify(entries, index)
    current = entries + [{"payload": proposal, "receipt": digest([parent, proposal])}]
    evidence.verify(current, index)
    return current


def retired(entries):
    """Retirement is a constraint over all records, independent of the top-k display."""
    return {
        item["component"].removeprefix("stress.")
        for e in entries
        for item in e["payload"]["lessons"]
        if item["verdict"] == "hurt" and item["component"].startswith("stress.")
    }


def envelope(entries, events, suggestion, index):
    parent = evidence.verify(entries, index)
    kind = host.validate_lesson(suggestion["lessons"])
    expired = retired(entries)
    refs = [e["receipt"][:20] for e in events if e["status"] == "failure" and e["inferred"] == kind]
    require(
        kind in host.LABELS
        and kind not in expired
        and suggestion["source"] == digest(events)
        and suggestion["citations"] == [{"family": "algorithmic", "id": r} for r in refs]
        and len(refs) >= 2,
        "Ineligible research question",
    )
    source = digest(["question-v1", parent, digest(events), sorted(expired), kind])
    return suggestion | {"source": source}


def ranked(entries, index, limit, active_only=None):
    evidence.verify(entries, index)
    closed = retired(entries)
    records = []
    for item in entries:
        r = item["payload"] | {"id": item["receipt"]}
        if active_only is not None:
            if r["source"] != active_only:
                continue
            lessons = [
                t
                for t in r["lessons"]
                if t["component"].startswith("candidate.")
                and t["component"].removeprefix("candidate.") not in closed
                and t["verdict"] == "no observed effect"
            ]
            r = r | {"lessons": lessons}
        records.append(r)
    return index.check(memory.retrieve(None, "algorithmic", limit, records=records))


def preview(port, events):
    """Read-only and analysis-only. A card confers no execution right."""
    check()
    payload, _ = port.next_research(events)
    entries = data("memory/local/verified.json")["entries"]
    closed = port.retired()
    require(
        closed == retired(entries) and len(entries) == 2 and closed,
        "A settled exception is required",
    )
    saved = data("memory/cycle.json")
    require(
        payload == saved["next_hypothesis"]
        and entries[0]["payload"] == port.lesson(events)[0]
        and entries[-1]["payload"]["source"] == digest([entries[0]["payload"], saved["decision"]]),
        "Unverified parent",
    )
    if not payload:
        return None
    proposal = envelope(entries, events, payload, port.index)
    projected = extended(entries, proposal, port.index)
    candidate = ranked(projected, port.index, 1, proposal["source"])
    require(host.validate_lesson(candidate) == saved["decision"]["next_type"], "Wrong continuation")
    return {
        "parent": entries[-1]["receipt"],
        "source": digest(events),
        "projection": proposal,
        "selected": candidate[0]["component"],
        "retired": sorted(closed),
        "selection_only": True,
        "dispatch": False,
        "promotion": False,
        "published": False,
    }


def execute(verify=False):
    check()
    _, port = boundary_check.practice()
    inputs, rows, _ = cycle.panel()
    _, events = port.observe(1, "base", rows, inputs)
    before = data("memory/local/verified.json")["entries"]
    unchanged = digest(before)
    suggestion, _ = port.next_research(events)
    naive = boundary_check.refused(lambda: extended(before, suggestion, port.index))
    card = port.preview_next_question(events)
    z = card["projection"]
    updated = extended(before, z, port.index)
    top = ranked(updated, port.index, 1)
    require(top[0]["component"].startswith("stress."), "Check retrieval assumption")
    noisy = updated
    for n in range(3):
        stress = deepcopy(before[-1]["payload"])
        stress["source"] = digest(["in-memory-test", n])
        stress["lessons"][0]["cue"] += f" rehearsal {n}"
        noisy = extended(noisy, stress, port.index)
    unfiltered = [r["component"] for r in ranked(noisy, port.index, 3)]
    filtered = ranked(noisy, port.index, 1, z["source"])
    require(
        card["selected"] not in unfiltered
        and [card["selected"]] == [x["component"] for x in filtered]
        and not ranked(noisy, port.index, 1, before[0]["payload"]["source"]),
        "Scope lost",
    )
    altered = deepcopy(updated)
    altered[-1]["payload"]["source"] = digest("different")
    missing = deepcopy(z)
    missing["citations"] = []
    bad = deepcopy(suggestion)
    bad["source"] = digest("wrong")
    rejects = {
        "reuse_old_source": naive,
        "stale_parent": boundary_check.refused(lambda: evidence.verify(updated[1:], port.index)),
        "changed": boundary_check.refused(lambda: evidence.verify(altered, port.index)),
        "unbound": boundary_check.refused(lambda: envelope(before, events, bad, port.index)),
        "duplicate": boundary_check.refused(lambda: extended(updated, z, port.index)),
        "uncited": boundary_check.refused(lambda: extended(before, missing, port.index)),
        "retired": boundary_check.refused(
            lambda: envelope(before, events, before[0]["payload"], port.index)
        ),
    }
    require(
        digest(data("memory/local/verified.json")["entries"]) == unchanged, "Unexpected side effect"
    )
    r = {
        "card": card,
        "unfiltered_top_one": top[0]["component"],
        "unfiltered_under_load": unfiltered,
        "scoped_after_load": filtered[0]["component"],
        "rejected": rejects,
        "history_digest": unchanged,
    }
    freeze("memory/continuation.json", r, verify)
    return r


if __name__ == "__main__":
    x = execute()
    print(x["rejected"], x["unfiltered_under_load"], x["scoped_after_load"])
