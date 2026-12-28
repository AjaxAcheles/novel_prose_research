"""Transport-free helpers for a fixed single-work study and its secondary recovery arm.

No campaign access or dispatch authority. The private host owns consent, isolation,
receipts and the clock. Never put the returned prose or source metadata in a prompt log.
"""

import re
from dataclasses import asdict

from scripts import research_autonomy as guard
from scripts import research_input_review as inputs
from scripts.main4 import alignment
from scripts.main4_redesign.judgment import span
from scripts.prose_common import words
from scripts.research_cases import digest
from scripts.research_stops import StopPolicy, case_event

# Hard maxima including unsuccessful reservations. The host must enforce its
# separate, possibly smaller, grant and durable ledger before invoking a provider.
ROLE_CAPS = {
    "baseline": dict(writer=5, fidelity=5, literary=10),
    "recovery": dict(fidelity=6, literary=12),
    "discovery": dict(writer=6, fidelity=6, literary=24, research=10),
    "reserve": dict(writer=2, fidelity=6, literary=8),
}
PHASE_CAPS = {phase: sum(limits.values()) for phase, limits in ROLE_CAPS.items()}


def check_attempt(charges, phase, role, *, reserve_released=False):
    """Check the proposed next entry against all precharged attempts, including pending ones."""
    order = list(PHASE_CAPS)
    used = {k: {} for k in order}
    current = 0
    for block, kind in [*charges, (phase, role)]:
        if block not in ROLE_CAPS or kind not in ROLE_CAPS[block] or order.index(block) < current:
            raise ValueError("Invalid phase or role")
        if block == "reserve" and reserve_released is not True:
            raise ValueError("Reserve not released")
        current = order.index(block)
        counts = used[block]
        counts[kind] = counts.get(kind, 0) + 1
        if sum(counts.values()) > PHASE_CAPS[block] or counts[kind] > ROLE_CAPS[block][kind]:
            raise ValueError("Study budget exhausted")


def fixed_work(originals, *, work):
    """Bind ordered original-only prefixes. This path has no promotion or confirmation entry."""
    if (
        not work
        or not isinstance(originals, (list, tuple))
        or not originals
        or len(set(originals)) != len(originals)
    ):
        raise ValueError("Expected one work with distinct originals")
    items = []
    for i, text in enumerate(originals):
        if not isinstance(text, str) or len(text.split()) < 2:
            raise ValueError("Invalid original")
        prior = "\n\n".join(originals[:i])
        starts = [m.start() for m in re.finditer(r"\S+", prior)][-1000:]
        while starts and len(words(prior[starts[0] :])) > 1000:
            starts.pop(0)
        data = dict(ai_draft=text, context_before=prior[starts[0] :] if starts else "")
        info = dict(
            work=digest(work),
            position=i + 1,
            scene=digest(text),
            suitability=inputs.assess(data, []),
            sites=sorted(guard.slot_pool(text)[:3]),
        )
        items.append((data, info))
    return items


def disposition(result, judge, previous=(), *, mode=StopPolicy.BASELINE):
    """Decide from the validated result, before the host considers ending the campaign.

    Never clear a stop set by the caller. Keep earlier historical reports immutable.
    """
    mode = StopPolicy(mode)
    if mode not in (StopPolicy.BASELINE, StopPolicy.DISCOVERY):
        raise ValueError("Development only")
    if judge.get("gate") == "passed" and (
        not result["accepted"] or judge.get("story_audit", {}).get("gate") != "passed"
    ):
        raise ValueError("Missing full-beat clearance")
    event = case_event(result, judge)
    if mode == StopPolicy.DISCOVERY and event == "gain":
        # Credit needs a cleared direct edge against the active editor too.
        # An intentional baseline identity already reuses the draft edge.
        edge = judge["comparisons"].get("base")
        event = case_event(result, judge | {"comparisons": {"draft": edge}}) if edge else "unmeasured"
    decision = mode.decide(
        event,
        degenerations=sum(r["outcome"] == "degeneration" for r in previous) + (event == "degeneration"),
        invalid_measurements=sum(r["outcome"] == "invalid_measurement" for r in previous)
        + (event == "invalid_measurement"),
    )
    return dict(
        outcome=event,
        credit=decision.revision_action == "eligible",
        stop=decision.stop_campaign,
        **asdict(decision),
    )


def run_fixed(originals, *, work, measure, record, first=1):
    """Evaluate a fixed suffix in order. The host precharges calls and verifies receipts.

    measure(data, info) returns a host result and a validated judge record.
    record(info, result, judge, decision) persists the outcome before the next beat.
    Any exception from either hook stops immediately. Earlier beats are context only.
    """
    if type(first) is not int or not 1 <= first <= len(originals):
        raise ValueError("Invalid first assignment")
    items = fixed_work(originals, work=work)
    rows = []
    for data, info in items[first - 1 :]:
        if info["suitability"]["ready"]:
            original = digest(data)
            binding = digest(info)
            result, judge = measure(data, info)
            if (
                digest(info) != binding
                or digest(data) != original
                or original != info["suitability"]["source"]
            ):
                raise ValueError("Source changed during baseline")
            if bool(result["accepted"]) != (result["rewritten_text"] != data["ai_draft"]):
                raise ValueError("Unverified edit count")
            decision = disposition(result, judge, rows)
        else:
            result = judge = None
            decision = dict(
                outcome="ineligible",
                credit=False,
                stop=None,
                **asdict(StopPolicy.BASELINE.decide("ineligible")),
            )
        row = dict(decision, position=info["position"])
        record(info, result, judge, row.copy())
        rows.append(row)
        if row["stop"]:
            break
    return rows


def _touches(region, edit):
    a, b = edit
    return alignment.overlap(region, edit) if a != b else region[0] <= a <= region[1]


def recover(draft, result, audit, *, locks=None, links=()):
    """One dependency-closed rollback. Require fresh full-passage review of any result.

    Input sites are the host's actual applied source spans. Additional known
    dependencies are pairs of zero-based site indices. Nothing here grants credit.
    """
    text = result["rewritten_text"]
    sites = result["diagnostics"].get("applied_sites", [])

    def keep(reason):
        return dict(status=reason, text=draft, credit=False, retained=0)

    if (
        audit["gate"] not in ("fidelity", "fidelity_uncertain")
        or result["accepted"] < 2
        or result["diagnostics"].get("degeneration")
        or audit["findings"]["input_conflict"]
        or audit["findings"]["unresolved"]
    ):
        return keep("ineligible")
    if (
        not 2 <= len(sites) <= 3
        or len(sites) != result["accepted"]
        or any(not 0 <= i < j <= len(draft) for i, j in sites)
        or any(a[1] > b[0] for a, b in zip(sites, sites[1:]))
    ):
        return keep("unbound_sites")
    if not guard.locks_intact(draft, text, locks):
        raise ValueError("Protected text changed")
    info = alignment.plan(draft, text, alerts=[])
    groups = [set(g["atoms"]) for g in info["groups"]]
    patches = info["patches"]
    # Never split a target or a paragraph. Keep alignment's additional links
    # across paragraphs, including moved phrases, negations and possible referents.
    members = [{k for k, (old, _) in enumerate(patches) if _touches(site, old)} for site in sites]
    if (
        not all(members)
        or set.union(*members) != set(range(len(patches)))
        or any(
            not (i <= patches[k][0][0] <= patches[k][0][1] <= j)
            for (i, j), group in zip(sites, members)
            for k in group
        )
    ):
        return keep("unbound_change")
    closure = groups + members
    for i, j in links:
        if not (0 <= i < len(sites) and 0 <= j < len(sites)):
            raise ValueError("Invalid dependency")
        closure.append(members[i] | members[j])
    for i, (a, b) in enumerate(sites):
        for j, (c, d) in enumerate(sites[:i]):
            if (
                "\n\n" not in draft[d:a]
                or (not draft[d:a].strip() and alignment.LINK.match(draft[a:b]))
                or set(alignment.names(draft[a:b])).intersection(alignment.names(draft[c:d]))
            ):
                closure.append(members[i] | members[j])

    remove = set()
    for f in audit["findings"]["introduced"] + audit["findings"]["ambiguous"]:
        old = span(draft, f["draft_quote"], len(draft))
        new = span(text, f["revision_quote"], len(text))
        if not old or not new:
            return keep("ambiguous_witness")
        hits = {k for k, (x, y) in enumerate(patches) if _touches(old, x) and _touches(new, y)}
        if not hits:
            return keep("unlocalized")
        remove.update(hits)
    if not remove:
        return keep("no_findings")
    while True:
        before = len(remove)
        for group in closure:
            if group & remove:
                remove.update(group)
        if len(remove) == before:
            break
    retain = [i for i, g in enumerate(groups) if not g & remove]
    if not retain:
        return keep("all_restored")
    mixed = alignment.assemble(draft, text, info, retain)
    candidate = mixed["text"]
    if mixed["status"] != "assembled" or candidate in (draft, text):
        return keep("unsafe_join")
    if not guard.locks_intact(draft, candidate, locks):
        raise ValueError("Protected text changed")
    restored = [i for i, g in enumerate(members) if g & remove]
    retained = sorted(set(range(len(sites))) - set(restored))
    return dict(
        status="needs_fresh_review",
        text=candidate,
        restored=restored,
        credit=False,
        retained=len(retained),
        reverted_ratio=len(restored) / len(sites),
        fragment_count=sum(i - 1 not in retained for i in retained),
        surviving_changed_ratio=1 - len(remove) / len(patches),
        checked_seams=mixed["checked_seams"],
    )
