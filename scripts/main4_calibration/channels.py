"""Opt-in observations on validated Harness² rows. No state mutation or promotion."""

from __future__ import annotations

from collections import Counter, defaultdict

from scripts import research_stops as policy
from scripts.main4.alignment import atoms
from scripts.main4.common import require
from scripts.main4_redesign.judgment import span
from scripts.research_a1_review import _touches
from scripts.research_cases import digest

from .fidelity import HARM


def changed_axes(draft, text, audit):
    """Count only supported recurrence. A context-only allegation is still withheld."""
    result = set()
    diff = atoms(draft, text)
    for f in audit.get("findings", {}).get("introduced", []):
        old, new = f.get("draft_quote", ""), f.get("revision_quote", "")
        x, y = span(draft, old, 240), span(text, new, 240)
        if old != new and x and y and any(_touches(p.old, x) and _touches(p.new, y) for p in diff):
            result.add(f["axis"])
    return sorted(result)


def _event(row, edge):
    j, r = row["judge"], row["result"]
    matches = j.get("comparisons", {})
    if edge == "base":
        if "base" not in matches:
            return "unmeasured"
        j = j | {"comparisons": {"draft": matches["base"]}}
    event = policy.case_event(r, j)
    if event in ("gain", "tie", "draft_preferred") and (
        j.get("story_audit", {}).get("gate") != "passed" or not r.get("accepted")
    ):
        return "integrity"
    if event == "gain":
        votes = j["comparisons"]["draft"]["votes"]
        if not all(v.get("sites") and v.get("response") for v in votes):
            return "invalid_measurement"
    return event


def observe(work, scene, method, draft, candidate, *, incumbent=None, comparator=None):
    """Compute absolute results before looking at the comparator. Caller supplies validated rows."""
    require(bool(work and scene and method and draft.strip()), "Missing provenance")
    require(incumbent is None or bool(comparator), "Missing comparator provenance")
    result = candidate["result"]
    judge = candidate["judge"]
    text = result["rewritten_text"]
    require(bool(result["accepted"]) == (text != draft), "Contradictory edit count")
    event = _event(candidate, "draft")
    audit = judge.get("story_audit", {})
    axes = changed_axes(draft, text, audit) if event == "new_harm" else []
    cleared = audit.get("gate") == "passed" and judge["gate"] in ("unjudged", "passed")
    status = "missing"
    direct = "unmeasured"
    active_event = None
    if incumbent is not None:
        prior = incumbent["result"]
        require(
            bool(prior["accepted"]) == (prior["rewritten_text"] != draft), "Contradictory incumbent"
        )
        active_event = _event(incumbent, "draft")
        status = "unavailable"
        if active_event in ("keep", "filter_keep"):
            status = "intentional_identity"
        if active_event in ("gain", "tie", "draft_preferred"):
            status = "available"
        if status == "available" and cleared and text != prior["rewritten_text"]:
            direct = _event(candidate, "base")
    other = incumbent or {"result": {"outcome": "missing"}, "judge": {"gate": "missing"}}
    summary = policy.observation(work, scene, other, candidate, "unmeasured")
    summary = {
        k: summary[k]
        for k in ("work", "scene", "opportunity", "attempted", "retained", "ambiguous", "invalid")
    }
    summary["source"] = digest(draft)
    return _separate(
        summary,
        method,
        comparator,
        event,
        axes,
        cleared,
        status,
        direct,
        active_event,
        bool(judge.get("reused")),
    )


def _separate(
    summary, method, comparator, event, axes, cleared, status, direct, active_event, reused=False
):
    hard = next((e for e in (event, active_event, direct) if e in policy.HARD), None)
    outcome = {"gain": "gain", "draft_preferred": "loss", "tie": "no_gain"}.get(event, "unmeasured")
    relative = "unmeasured"
    if status == "available" and cleared:
        if event == "gain" and direct == "gain":
            relative = "gain"
        elif direct in ("gain", "draft_preferred", "tie") and outcome != "unmeasured":
            relative = "loss" if direct == "draft_preferred" or outcome == "loss" else "no_gain"
    return dict(
        **summary,
        implementation=digest(method),
        comparator=digest(comparator),
        absolute_event=event,
        absolute_axes=axes,
        clear=cleared,
        absolute_quality=outcome,
        active_status=status,
        active_event=active_event,
        direct=direct,
        relative=relative,
        hard=hard,
        invalid_judge=not reused and "invalid_measurement" in (event, direct),
        replicated=False,
        promotion=False,
    )


def from_v6(
    work,
    scene,
    method,
    *,
    data,
    text,
    verdict,
    reading,
    incumbent=None,
    comparator=None,
    direct=None,
):
    """Use only after the host has checked sources and both orders, as in the C2 plan."""
    from scripts.main4.common import encode, sha
    from scripts.story_contract import projection

    draft = data["ai_draft"]
    require(
        bool(work and scene and method) and verdict["source"] == sha(encode(projection(data))),
        "Source mismatch",
    )

    require(verdict["revision"] == sha(text) and text != draft, "Unbound v6 revision or identity")
    require(incumbent is None or bool(comparator), "Missing comparator")
    axes = sorted({c["axis"] for c in verdict["claims"] if c["kind"] in HARM and c["site"]})
    clear = verdict["gate"] == "clear"
    require(not clear or not axes and verdict["consistent"], "Conflicting verdict")
    if not verdict["consistent"]:
        axes = []

    def quality(pair, against):
        if pair is None:
            return "unmeasured"
        require(
            pair["binding"] == digest([data.get("context_before", ""), text, against]),
            "Different pair",
        )
        if any(
            v.get("problem") in ("invalid_evidence", "cost_evidence", "unexpected_evidence")
            for v in pair["votes"]
        ):
            return "invalid_measurement"
        return {
            "candidate": "gain",
            "other": "draft_preferred",
            "tie": "tie",
            "split": "split",
        }.get(pair["net"], "inconclusive")

    require(clear or not (reading or direct), "Uncleared reading")
    event = quality(reading, draft) if clear else "new_harm" if axes else "safety_unresolved"
    status = "missing" if incumbent is None else "unavailable"
    if incumbent is not None and incumbent.get("verdict") is None:
        require(
            incumbent["status"]
            in (
                "keep",
                "echo",
                "invalid",
                "host_veto",
                "length",
                "format_or_length",
                "degeneration",
            )
            and not incumbent.get("reading"),
            "Unverified active",
        )
        if incumbent["status"] == "keep":
            require(incumbent["text"] == draft, "False incumbent identity")
            status = "intentional_identity"
    elif incumbent is not None:
        iv = incumbent["verdict"]
        require(
            iv["source"] == verdict["source"] and iv["revision"] == sha(incumbent["text"]),
            "Wrong active verdict",
        )
        if (
            iv["gate"] == "clear"
            and iv["consistent"]
            and incumbent["text"] != draft
            and not incumbent.get("blocked")
            and (incumbent.get("reading") or {}).get("net") in ("candidate", "tie", "other")
        ):
            status = "available"
    require(
        not direct or status == "available" and text != incumbent["text"], "Unavailable comparison"
    )
    contrast = quality(direct, incumbent["text"]) if direct else "unmeasured"
    summary = dict(
        work=digest(work),
        source=digest(draft),
        scene=digest(scene),
        opportunity=True,
        attempted=1,
        retained=1,
        ambiguous=not clear and not axes,
        invalid=False,
    )
    active_result = None
    if incumbent is not None:
        active_verdict = incumbent.get("verdict") or {}
        if active_verdict.get("gate") == "reject":
            active_result = "new_harm"
        elif active_verdict.get("gate") == "withhold":
            active_result = "safety_unresolved"
        else:
            active_result = incumbent.get("status")
    if incumbent is not None and incumbent.get("reading"):
        er = incumbent["reading"]
        require(
            er["binding"] == digest([data.get("context_before", ""), incumbent["text"], draft]),
            "Wrong active reading",
        )
        active_result = {"candidate": "gain", "other": "draft_preferred", "tie": "tie"}.get(
            er["net"], "unmeasured"
        )
    return _separate(
        summary, method, comparator, event, axes, clear, status, contrast, active_result
    )


def assess(rows, *, multi_work=False):
    """Keep raw denominators. Reuse the existing thresholds for a single exact implementation."""
    require(
        bool(rows) and len({r["implementation"] for r in rows}) == 1,
        "One exact implementation needed",
    )
    seen = {}
    provenance = {}
    relative = defaultdict(dict)
    for r in rows:
        key = r["source"]
        require(
            provenance.setdefault(r["scene"], key) == key, "Changed original for an existing scene"
        )
        if key in seen:
            prior = seen[key]
            require(
                all(prior[k] == r[k] for k in ("work", "absolute_event", "absolute_axes", "clear")),
                "Contradictory repeated evidence",
            )
        else:
            seen[key] = r
        relative[r["comparator"]].setdefault(key, r)
    batch = list(seen.values())

    def summarize(items, absolute):
        adapted = []
        for r in items:
            include = absolute or r["active_status"] == "available"
            outcome = r["absolute_quality"] if absolute else r["relative"]
            adapted.append(
                dict(
                    r,
                    assessed=include and bool(r["clear"] or r["absolute_axes"]),
                    differential=r["absolute_axes"] if include else [],
                    outcome=outcome,
                    measured=include and r["clear"] and outcome != "unmeasured",
                )
            )
        return policy.assess_implementation(
            adapted, multi_work=multi_work or len({r["work"] for r in batch}) > 1
        )

    result = summarize(batch, True)
    result["source_assessments"] = result.pop("safety_comparisons")
    result["attributed_failures"] = result.pop("differential_failures")
    result["events"] = dict(Counter(r["absolute_event"] for r in batch))
    result["unlocalized_harm"] = sum(
        r["absolute_event"] == "new_harm" and not r["absolute_axes"] for r in batch
    )
    result["invalid_judgments"] = sum(r["invalid_judge"] for r in batch)
    by_base = {}
    for comparator, items in relative.items():
        data = list(items.values())
        by_base[comparator] = dict(
            availability=dict(Counter(r["active_status"] for r in data)),
            viability=dict(
                assigned=len(data),
                judged=sum(r["active_status"] == "available" for r in data),
                draft_wins=sum(r["active_event"] == "gain" for r in data),
                harmful=sum(r["active_event"] == "new_harm" for r in data),
                viable_threshold=None,
            ),
            performance=summarize(data, False),
        )
    stop = next((r["hard"] for r in rows if r["hard"]), None)
    health = policy.StopPolicy.DISCOVERY.decide(
        stop or "keep",
        degenerations=result["events"].get("degeneration", 0),
        invalid_measurements=result["invalid_judgments"],
    )
    challenge = any(x["performance"]["gains"] for x in by_base.values())
    next_step = "record"
    if health.stop_campaign:
        next_step = "halt"
    elif result["technique_action"] in ("retire_implementation", "pause_implementation", "defer"):
        next_step = result["technique_action"]
    elif result["gains"]:
        if any(r["absolute_event"] == "new_harm" for r in batch):
            next_step = "review_harm_before_challenge"
        elif challenge:
            next_step = "challenge"
        elif any(r["absolute_event"] == "gain" and r["relative"] == "unmeasured" for r in batch):
            next_step = "explore_draft_lead"
    return dict(
        absolute=result,
        comparators=by_base,
        next_step=next_step,
        stop=health.stop_campaign,
        replace_incumbent=False,
        independent_replication=False,
        promotion=False,
    )
