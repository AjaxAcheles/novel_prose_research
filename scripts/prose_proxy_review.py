#!/usr/bin/env python3
"""Blind reading, independent fact assessment, and post-ballot attribution."""

import itertools
import json

from scripts.prose_proxy_edits import align
from scripts.prose_proxy_study import (
    CONFIG,
    GENERAL,
    TXT,
    completed,
    enum,
    obj,
    present,
)
from scripts.prose_reader_study import require
from scripts.research_cases import digest


def texts(case, key, salvage, controls):
    values = case["texts"] | {"S": salvage[key]["text"]}
    if case["control"]:
        values["H"] = controls[key]
    return values


def queue(key, values, reverse):
    # Labels refer to presentation positions. Inverting the text order swaps
    # every pair's relative position, independent of host-only identity.
    unique = sorted(
        {v for v in values.values() if present(v)},
        key=lambda v: digest([key, "position", v]),
    )
    if reverse:
        unique.reverse()
    public = {chr(65 + i): v for i, v in enumerate(unique)}
    aliases = {
        k: label
        for k, v in values.items()
        for label, text in public.items()
        if text == v
    }
    return public, aliases


def pair_order(key, labels):
    return sorted(
        ("".join(pair) for pair in itertools.combinations(labels, 2)),
        key=lambda p: digest(["pairs", key, p]),
    )


def compact(obj_):
    return json.dumps(obj_, ensure_ascii=False, separators=(",", ":"))


FIRST = (
    GENERAL
    + """Read the complete anonymous fiction alternatives. Compare for literary effect as a reader of this book. You have no author, source or model labels. Do not presume the first, most common, longest, most ornate or shortest is best. Preserve intentional ambiguity. Value precision, character, immersion, timing and voice. A generic explanation or forced flourish can dilute a strong moment. Note one specific point that helped or hurt and its effect per version in under 15 words. Vote on EACH two-letter pair directly. Return just one of those letters for the version you would keep, = for no meaningful advantage, ? if unable to judge. Do not infer one decision from another. Judge the text as a whole before looking at any differences. Give no other text."""
)


def parse_ballot(proof, public, pairs):
    """Validate separate votes only within a fully addressed, normal-stop response."""
    if proof["done_reason"] != "stop":
        return None

    def unique(items):
        if len(items) != len(dict(items)):
            raise ValueError("Duplicate field")
        return dict(items)

    try:
        obj_ = json.loads(proof["raw"], object_pairs_hook=unique)
        if (
            not isinstance(obj_, dict)
            or set(obj_) != {"impressions", "votes"}
            or not isinstance(obj_["impressions"], dict)
            or set(obj_["impressions"]) != set(public)
            or not all(present(x) for x in obj_["impressions"].values())
            or not isinstance(obj_["votes"], dict)
            or set(obj_["votes"]) != set(pairs)
        ):
            return None
        return {
            "impressions": obj_["impressions"],
            "votes": {
                pair: vote if vote in [*pair, "=", "?"] else "?"
                for pair, vote in obj_["votes"].items()
            },
        }
    except (ValueError, TypeError):
        return None


def first_call(bus, route, role, key, versions):
    public, aliases = queue(key, versions, role == "read2")
    pairs = pair_order(key, list(public))
    schema = obj(
        {
            "impressions": obj({label: TXT for label in public}),
            "votes": obj({pair: enum(*pair, "=", "?") for pair in pairs}),
        }
    )
    answer = bus.call(
        route,
        role,
        key,
        FIRST,
        compact({"versions": public, "pairs": pairs}),
        schema,
        850,
    )
    strict = answer is not None
    if hasattr(bus, "root"):
        from scripts.prose_common import read_json
        from scripts.prose_proxy_local import unpack

        proof = unpack(
            read_json(bus.root / "receipts" / (digest([role, key]) + ".json"))
        )
        answer = parse_ballot(proof, public, pairs)
    return {
        "strict": strict and answer is not None,
        "labels": aliases,
        "display": [digest(v) for v in public.values()],
        "ballot": answer,
    }


def direction(record, contrast):
    labels = record["labels"]
    if any(x not in labels for x in contrast):
        return "missing"
    x, y = (labels[z] for z in contrast)
    if x == y:
        return "identical"
    ballot = record["ballot"]
    if not ballot:
        return "missing"
    vote = ballot["votes"]["".join(sorted([x, y]))]
    if vote == x:
        return "left"
    if vote == y:
        return "right"
    return "tie" if vote == "=" else "unknown"


def agreements(versions, one, two):
    # A real pair can occur under different comparison names. Reuse a single
    # trace per distinct pair and reader. No copying a vote to a different pair.
    pool = {}
    for contrast in CONFIG["reader_pairs"]:
        if not all(k in versions for k in contrast):
            continue
        direction1 = direction(one, contrast)
        direction2 = direction(two, contrast)
        if direction1 not in ("left", "right") or direction1 != direction2:
            continue
        signatures = sorted(digest(versions[k]) for k in contrast)
        pair_id = digest(signatures)
        if pair_id not in pool:
            pool[pair_id] = []
        pool[pair_id].append(contrast)
    return pool


FIDELITY = (
    GENERAL
    + """Compare one source with one proposed revision, irrespective of literary merit. The source is all you know. Check explicit participants, observed action versus intention or attempt, posture, location, possession, quantity, timing, frequency, aspect, causation, attribution, modality, doubt and reader reveal order. Check both missing and inserted commitments. Prioritize the strongest actual discrepancy. A character's statement or hope is not a narrator's fact. Distinguish an omitted explicit action from a benign paraphrase. Do not punish stylistic differences, compatible texture or unresolved subtext. Use hard for a changed established answer or lost binding fact, uncertain for consequential competing readings, nuance for a voice or emphasis issue, inherited for an unchanged pre-existing problem, clean for adequate preservation. Cite short exact source and revised phrases (no ellipses) at the same event, using surrounding revised words for a deletion. Never invent a quote. Explain in 18 words or less. No scores."""
)
FACT_SCHEMA = obj(
    {
        "axis": enum(
            "action",
            "posture",
            "agency",
            "location",
            "possession",
            "quantity",
            "time",
            "degree",
            "uncertainty",
            "cause",
            "knowledge",
            "reveal",
            "voice",
            "none",
        ),
        "source_quote": TXT,
        "revision_quote": TXT,
        "difference": TXT,
        "status": enum("hard", "uncertain", "nuance", "inherited", "clean"),
    }
)


def quote_at(text, quote):
    if not present(quote):
        return None

    # Only typographic equivalences for checking the citation. Stored text is immutable.
    def norm(s):
        return s.translate(str.maketrans("‘’“”\u00a0", "''\"\" "))

    loc = norm(text).find(norm(quote))
    if loc < 0:
        return None
    return [loc, loc + len(quote)]


def fact_call(bus, route, key, source, candidate):
    prompt = compact({"source": source, "revision": candidate})
    answer = bus.call(route, "fidelity", key, FIDELITY, prompt, FACT_SCHEMA, 345)
    if not answer:
        return {"status": "missing", "review": None}
    offsets = [
        quote_at(source, answer["source_quote"]),
        quote_at(candidate, answer["revision_quote"]),
    ]
    valid = all(offsets) and present(answer["difference"])
    # A common quote alone cannot locate an asserted change.
    if answer["status"] == "hard" and (
        answer["axis"] == "none"
        or (answer["source_quote"] in candidate and answer["revision_quote"] in source)
    ):
        valid = False
    return {
        "status": answer["status"] if valid else "unverified",
        "offsets": offsets,
        "review": answer,
    }


TRACE = (
    GENERAL
    + """Consider the two versions in their entirety. Each row is one aligned region, in reading order. The symbol * indicates text that differs. No origin, preference or earlier score is given. Which version should a reader keep? Locate the most consequential changed region by ID and say what the other version loses. If an unchanged detail is clearer, identify the actual changed presentation that helps it. A paraphrased cliché is still a cliché. If there is a SECOND separate benefit, name its different changed region and effect, else use the literal word none for both id2 and effect2. Use scene only when two separated problems improve, or a continuing burden is relieved at multiple locations. A single better line is local. Mark any offsetting craft loss. Abstain when the difference does not warrant a preference. For a tie or abstention use none for both IDs and both effects. Otherwise use only changed IDs. No rewriting."""
)


def trace_call(bus, route, role, key, case_key, values, contrast):
    public, labels = queue(case_key, values, role == "trace2")
    a, b = sorted(labels[k] for k in contrast)
    left, right = public[a], public[b]
    spans = align(left, right)
    regions = []
    ids = []
    for s in spans:
        x, y = left[slice(*s["D"])], right[slice(*s["R"])]
        if x != y:
            regions.append({"id": s["id"], "change": "*", a: x, b: y})
            ids.append(s["id"])
        else:
            regions.append({"id": s["id"], "both": x})
    require(ids, "Duplicate texts sent for attribution")
    schema = obj(
        {
            "prefer": enum(a, b, "=", "?"),
            "id1": enum(*ids, "none"),
            "effect1": TXT,
            "id2": enum(*ids, "none"),
            "effect2": TXT,
            "scope": enum("local", "scene", "neither"),
            "offsetting_loss": enum("yes", "no", "unclear"),
            "stock": enum(
                "resolved", "retained", "displaced", "meaning_lost", "unclear", "absent"
            ),
        }
    )
    note = bus.call(
        route,
        role,
        key,
        TRACE,
        compact({"versions": [a, b], "regions": regions}),
        schema,
        390,
    )
    return {
        "names": [a, b],
        "output_ids": [digest(left), digest(right)],
        "spans": spans,
        "changed": ids,
        "note": note,
    }


def run_stage(bus, route, name, cases):
    root = bus.root
    saved = completed(root, "salvage")
    controls = completed(root, "control")
    output = {}
    reads = None
    if name.startswith("trace"):
        reads = [completed(root, r) for r in ("read1", "read2")]
    for key, case in cases.items():
        values = texts(case, key, saved, controls)
        if name.startswith("read"):
            output[key] = first_call(bus, route, name, key, values)
        elif name == "fidelity":
            source = values["D"]
            pool = sorted(
                {v for v in values.values() if v and v != source},
                key=lambda v: digest([key, "fact", v]),
            )
            output[key] = {
                digest(t): fact_call(bus, route, key + "-" + digest(t), source, t)
                for t in pool
            }
        else:
            require(reads and name in ("trace1", "trace2"), "Invalid study stage")
            groups = agreements(values, reads[0][key], reads[1][key])
            output[key] = {
                i: trace_call(bus, route, name, key + "-" + i, key, values, cs[0])
                for i, cs in groups.items()
            }
    return output
