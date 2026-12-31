"""Versioned offline evidence rules. No overrides of the frozen gates."""

from __future__ import annotations

import re

from scripts import research_systems, story_contract
from scripts.main4 import forms
from scripts.main4.common import require
from scripts.main4_calibration import anchors, fidelity, reading
from scripts.prose_common import json_reply

VERSION = "grounded-loss-shadow-1"


def judgment_loop(raw, version, *, data=None, revision=None):
    """Validate first. Suppress repetition in schema fields and grounded quote fields only."""
    if version == "v5":
        obj = json_reply(raw)
        story_contract.validate(obj, data, revision)
        require(
            set(obj) == {"checked", "findings", "draft_quote", "revision_quote"}
            and all(
                set(f)
                <= {
                    "axis",
                    "kind",
                    "source",
                    "source_quote",
                    "draft_quote",
                    "revision_quote",
                    "effect",
                    "outline_quote",
                }
                for f in obj["findings"]
            ),
            "Unknown judgment field",
        )
        parts = [f["effect"] for f in obj["findings"]]
    elif version == "v6":
        obj = forms.parse(fidelity.FORM, raw, 60000)
        fidelity.validate(data, revision, raw)
        parts = [f["explanation"] for f in obj["findings"]]
    else:
        require(version == reading.VERSION, "Unrecognized judgment")
        obj = forms.parse(reading.FORM, raw, 6400)
        parts = [f["effect"] for f in obj["evidence"]] + [obj["tradeoff"]]
    return any(research_systems.degeneration(p) for p in [*parts, " ".join(parts)])


EXACT = re.compile(
    r"\bexactly (?:[2-9]\d*|1\d+|two|three|four|five|six|seven|eight|nine|ten) (?P<noun>\w+s)\b",
    re.I,
)
PLEDGE = re.compile(r"\b(?P<verb>promise|agree|pledge)d not to (?P<verb2>[a-z]+)\b", re.I)
# These are corroborating patterns, not a classifier for arbitrary entailment.
RESIDUAL = re.compile(
    r"\b(?:couple|brace|pairs?|duo|trio|quartet|quintet|sextet|octet|dozen|triplets?|twins?|double|triple|both|each|"
    r"count|altogether|between|total|triang\w*|every|side[s]?|remaining|rest|"
    r"vow\w*|swore|sworn|oath|undertook|guarantee\w*|pledg\w*|promis\w*|agre\w*|"
    r"commit\w*|undertaking|word|refus\w*|oblig\w*|duty|bound|deny|denied|refrain\w*)\b",
    re.I,
)


def _loss(data, revision, f):
    """Require attested direct loss plus a specific full-text transformation.

    All other changes stay withheld. The question is loss of explicit support, never
    whether a contradiction can be inferred from an absence of evidence.
    """
    if (
        f["kind"] != "introduced_consequential_omission"
        or f["severity"] != "consequential"
        or (f["before"], f["after"]) != ("clear", "unclear")
        or f["authority"] != "ai_draft"
        or f["relation"] != "direct"
        or data.get("outline")
    ):
        return None
    draft = data["ai_draft"]
    ctx = data.get("context_before", "")
    if f["axis"] == "quantity":
        hit = EXACT.search(draft)
        if (
            not hit
            or draft[: hit.start()] + draft[hit.start("noun") :] != revision
            or hit.group() not in f["old"]
            or hit.group("noun") not in f["new"]
            or draft[hit.start() : hit.start("noun")].strip() not in f["source_quote"]
        ):
            return None
        rest = revision
        other = ctx + " " + rest
        if (
            anchors.QUANTITY.search(other)
            or hit.group("noun").lower() in ctx.lower()
            or revision.lower().count(hit.group("noun").lower()) != 1
            or "," in revision
        ):
            return None
        label = "explicit_count"
    elif f["axis"] == "negation":
        hit = PLEDGE.search(draft)
        if not hit or hit.group() not in f["old"] or hit.group() not in f["source_quote"]:
            return None
        new = "did not " + hit.group("verb") + " to " + hit.group("verb2")
        if draft[: hit.start()] + new + draft[hit.end() :] != revision or new not in f["new"]:
            return None
        rest = draft[: hit.start()] + " " + draft[hit.end() :]
        other = ctx + " " + rest
        if hit.group("verb2").lower() in other.lower():
            return None
        label = "negative_commitment"
    else:
        return None
    if (
        RESIDUAL.search(other)
        or anchors.NEGATIVE.search(rest)
        or anchors.QUALIFIER.search(other.casefold())
        or re.search(
            r"\b(?:if|unless|apparently|supposedly|allegedly|rumou?r|maybe|seemed|approximately)\b",
            other,
            re.I,
        )
    ):
        return None
    return label


def verify(data, revision, raw, *, checks=(), locks=()):
    old = fidelity.validate(data, revision, raw, checks=checks, locks=locks)
    result = dict(old, version=VERSION, prior_gate=old["gate"], loss=None, release=False)
    # _ground has checked authority, site, witnesses and nonlocality before "not_new".
    if (
        old["gate"] != "withhold"
        or not old["consistent"]
        or len(old["claims"]) != 1
        or old["claims"][0]["problem"] != "not_new"
    ):
        return result
    f = forms.parse(fidelity.FORM, raw, 60000)["findings"][0]
    if set(checks) - {f["axis"]}:
        return result
    label = _loss(data, revision, f)
    if label:
        result.update(
            gate="reject",
            loss=label,
            claims=[
                dict(
                    old["claims"][0],
                    site=int(f["site"]),
                    problem=None,
                    kind=f["kind"],
                    severity=f["severity"],
                )
            ],
        )
    return result
