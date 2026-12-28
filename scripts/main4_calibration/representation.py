"""C2. Compare two response formats on the same three-sentence paragraph. Offline only."""

from __future__ import annotations

import math
import re
from difflib import SequenceMatcher

from sandbox.edit_policy import select_edits, source_id
from scripts import research_systems, story_contract
from scripts.main4 import alignment, forms
from scripts.main4.common import encode, require, sha
from scripts.prose_common import words
from scripts.research_cases import digest

from . import anchors, channels, fidelity, reading

WRITERS = ("slots", "paragraph")
COMMON = """Line-edit the marked paragraph of fiction. The full unchanged original is supplied.
Use only these facts. Preserve committed preceding prose, compatible story details, uncertainty,
who does what, tense, ownership, intent, deliberate ambiguity and repetition, and narrative voice.
Improve rhythm, subtext and precision where worthwhile. Do not add dialogue, new events, or labels.
Do not force a change. Keep the whole target between 70% and 130% of its original word count.
Return only the requested JSON. Write KEEP for a unit with no clear safe improvement.
"""
FORMAT = {
    "slots": "Fill three separately addressed fields. Each must be a complete replacement for that sentence only.",
    "paragraph": "Fill one paragraph field. You may reorganize sentence boundaries within the same target.",
}
FIELDS = {"slots": ("sentence_1", "sentence_2", "sentence_3"), "paragraph": ("paragraph",)}


def region(data):
    text = data["ai_draft"]
    start = 0
    for p in text.split("\n\n"):
        ends = sorted(set(alignment.sentence_ends(p)))
        lines = [p[a:b].strip() for a, b in zip(ends, ends[1:])]
        if (
            len(lines) == 3
            and not re.search(r'["“”‘\n]', p)
            and all(12 <= len(s.split()) <= 80 and s[-1] in ".!?" for s in lines)
        ):
            indices = []
            for loc, s in zip(ends, lines):
                at = text.index(s, start + loc, start + len(p))
                indices.append((at, at + len(s)))
            return dict(start=start, end=start + len(p), sites=indices)
        start += len(p) + 2
    raise ValueError("No common eligible region")


def request(data, arm):
    require(arm in WRITERS and set(data) == {"context_before", "ai_draft"}, "Scope")
    box = region(data)
    t = data["ai_draft"]
    mappings = box["sites"] if arm == "slots" else [(box["start"], box["end"])]
    target = {name: t[a:b] for name, (a, b) in zip(FIELDS[arm], mappings, strict=True)}
    # Both projections include explicit location, never a book, case, or response key.
    payload = dict(**data, paragraph_start=box["start"], target=target)
    return forms.packet(
        COMMON + FORMAT[arm], payload, forms.obj(**dict.fromkeys(target, forms.TXT))
    )


def assemble(data, arm, raw):
    """Preserve the raw reply in the caller's local receipt. Compare validators on one common unit."""
    before = data["ai_draft"]
    prefix = data["context_before"]
    box = region(data)
    a, b = box["start"], box["end"]
    para = before[a:b]
    site = box["sites"] if arm == "slots" else [(a, b)]
    out = dict(
        raw_hash=sha(raw),
        source=sha(encode(data)),
        arm=arm,
        status="invalid",
        changed=False,
        text=before,
        allow_judgment=False,
        credit=False,
    )
    try:
        values = forms.parse(request(data, arm)["schema"], raw, 16000)
    except (ValueError, TypeError, RecursionError, KeyError):
        return out
    mixed = para
    edited = 0
    for name, (lo, hi) in reversed(list(zip(FIELDS[arm], site, strict=True))):
        s = values[name].strip()
        if s == "KEEP":
            continue
        if (
            not s
            or re.search(r"[\x00\n\r\x60<>]|(?:^|\s)\[P\d+\]", s)
            or s[-1] not in ".!?…"
            or len(s) > 4000
        ):
            return out
        if research_systems.degeneration(s) and not research_systems.degeneration(before[lo:hi]):
            return out | dict(status="degeneration")
        edited += 1
        mixed = mixed[: lo - a] + s + mixed[hi - a :]
    if mixed == para:
        return out | dict(status="echo" if edited else "keep")
    candidate = before[:a] + mixed + before[b:]
    diagnostic = anchors.inspect(para, mixed, context=prefix + "\n\n" + before[:a] + before[b:])
    out.update(
        text=candidate,
        changed=True,
        legacy=diagnostic["legacy"],
        shadow=diagnostic["action"],
        violations=diagnostic["hard"],
        risks=diagnostic["risks"],
        explicit_checks=diagnostic["explicit_checks"],
        target_delta=len(mixed.split()) - len(para.split()),
        magnitude=1 - SequenceMatcher(None, para, mixed, autojunk=False).ratio(),
        changed_fields=edited,
    )
    if any(c in mixed for c in '"“”‘') or not 0.7 <= len(mixed.split()) / len(para.split()) <= 1.3:
        return out | dict(status="format_or_length")
    if (
        not math.ceil(0.75 * len(words(before)))
        <= len(words(candidate))
        <= min(2500, math.floor(1.30 * len(words(before))))
    ):
        return out | dict(status="length")
    edit = dict(start=a, end=b, text=mixed, source_id=source_id(before, a, b))
    host = select_edits(before, [edit], policy="revision")
    if host["rewritten_text"] != candidate:
        return out | dict(status="host_veto")
    require(
        len(host["applied"]) == 1 and candidate[:a] + para + candidate[a + len(mixed) :] == before,
        "Assembly drift",
    )
    return out | dict(status="assembled", allow_judgment=True)


def source_checks(data, answers):
    require(set(answers) == set(WRITERS), "Incomplete writer evidence")
    rows = {k: assemble(data, k, v) for k, v in answers.items()}
    requests = {}
    aliases = {}
    for k, r in rows.items():
        if not r["allow_judgment"]:
            continue
        packet = fidelity.prepare(data, r["text"], checks=r["explicit_checks"])
        tag = sha(encode(packet))
        requests[tag] = packet
        aliases[k] = tag
    return rows, requests, aliases


def eligible(rows, verdicts):
    return [
        k
        for k, r in rows.items()
        if r["allow_judgment"]
        and r["shadow"] != "reject"
        and k in verdicts
        and verdicts[k]["gate"] == "clear"
        and verdicts[k]["consistent"]
        and verdicts[k]["revision"] == sha(r["text"])
    ]


def edges(data, rows, verdicts):
    """Materialize no pair containing an uncleared revision. Shared deliveries share readings."""
    pairs = {}
    approved = eligible(rows, verdicts)
    for k in approved:
        require(
            verdicts[k]["source"] == sha(encode(story_contract.projection(data))),
            "Wrong fidelity source",
        )
        pair = (rows[k]["text"], data["ai_draft"])
        if pair not in pairs.values():
            pairs[k] = pair
    if len(approved) == 2 and rows["slots"]["text"] != rows["paragraph"]["text"]:
        pairs["direct"] = (rows["paragraph"]["text"], rows["slots"]["text"])
    return pairs


def score_case(data, writers, checks, ballots, *, work, scene):
    rows, requests, aliases = source_checks(data, writers)
    require(set(checks) == set(requests), "Missing or unexpected source check")
    verdicts = {
        k: fidelity.validate(data, rows[k]["text"], checks[t], checks=rows[k]["explicit_checks"])
        for k, t in aliases.items()
    }
    paired = edges(data, rows, verdicts)
    # A direct edge is conditional on resolved draft readings on both arms.
    draft_edges = {k: v for k, v in paired.items() if k != "direct"}
    require(set(draft_edges) <= set(ballots), "Missing draft comparison")
    reads = {
        k: reading.reconcile(data["context_before"], x, y, ballots[k])
        for k, (x, y) in draft_edges.items()
    }
    direct_needed = (
        "direct" in paired
        and all(r["net"] in ("candidate", "tie", "other") for r in reads.values())
        and any(r["qualified"] for r in reads.values())
    )
    if direct_needed:
        require("direct" in ballots, "Missing active comparison")
        reads["direct"] = reading.reconcile(
            data["context_before"], *paired["direct"], ballots["direct"]
        )
    require(set(reads) == set(ballots), "Unbound or ineligible comparison")
    sessions = [r["session"] for pair in ballots.values() for r in pair]
    require(len(sessions) == len(set(sessions)), "Repeated reading session")
    out = {}
    observations = {}
    for k, r in rows.items():
        judge = verdicts.get(k)
        e = next(
            (reads[t] for t, (x, y) in paired.items() if x == r["text"] and y == data["ai_draft"]),
            None,
        )
        out[k] = {key: value for key, value in r.items() if key != "text"} | dict(
            gate=judge["gate"] if judge else "skipped",
            draft=e["net"] if e else "unmeasured",
            draft_gain=bool(e and e["qualified"]),
            cleared_but_blocked=bool(
                judge and judge["gate"] == "clear" and r.get("shadow") == "reject"
            ),
        )
        if not judge:
            continue
        base = None
        if k == "paragraph":
            prior = rows["slots"]
            active_read = next(
                (
                    reads[t]
                    for t, (x, y) in paired.items()
                    if x == prior["text"] and y == data["ai_draft"]
                ),
                None,
            )
            base = dict(
                text=prior["text"],
                status=prior["status"],
                verdict=verdicts.get("slots"),
                reading=active_read,
                blocked=prior.get("shadow") == "reject",
            )
        observations[k] = channels.from_v6(
            work,
            scene,
            k,
            data=data,
            text=r["text"],
            verdict=judge,
            reading=e,
            incumbent=base,
            comparator="slots" if base else None,
            direct=reads.get("direct") if base else None,
        )
    direct = reads.get("direct", {}).get("net", "unmeasured")
    lead = next(
        (
            k
            for k, side in (("paragraph", "candidate"), ("slots", "other"))
            if out[k]["draft_gain"] and direct == side
        ),
        None,
    )
    return dict(
        arms=out,
        observations=observations,
        direct=direct,
        lead=lead,
        readings=reads,
        attempts=2 + len(requests) + 2 * len(paired),
        release=False,
    )


def schedule(items):
    """Host-side sequence. Conditional checks and readings may only be skipped, never reassigned."""
    require(
        len(items) == 4 and len({digest(d["ai_draft"]) for d in items}) == 4,
        "Four distinct drafts required",
    )
    slots = []
    for i, data in enumerate(items):
        order = WRITERS[:: (-1 if i % 2 else 1)]
        for k in order:
            slots.append(dict(index=i, role="writer", arm=k, request=sha(encode(request(data, k)))))
        for k in order:
            slots.append(dict(index=i, role="fidelity", arm=k, conditional=True))
        for j, k in enumerate((*order, "direct")):
            for side in ((i + j) % 2, 1 - (i + j) % 2):
                slots.append(dict(index=i, role="reader", arm=k, order=side, conditional=True))
    return slots
