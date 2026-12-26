#!/usr/bin/env python3
"""Phase C admission only. Do not open new manuscript text or run an editor here."""

import json
from collections import Counter

from scripts import prose_proxy_study as study
from scripts import prose_reader_study as archive
from scripts import prose_verify_study as natural
from scripts.prose_common import read_json
from scripts.prose_proxy_gates import eligibility_c
from scripts.prose_reader_study import require
from scripts.research_cases import digest, local

ROOT = study.STUDY / "context-01"
FIELDS = (
    "component",
    "work",
    "series_group",
    "creator_group",
    "generator",
    "generator_revision",
    "origin",
    "revision",
    "permission_record",
    "withdrawal_record",
    "scope",
    "ancestry_record",
    "overlap_record",
    "reviewed_site",
    "protected_site_record",
)
FLAGS = (
    "consent",
    "real_prefix",
    "held_apart",
    "lineage_checked",
    "ai_assisted",
    "protected_site",
    "opportunity",
)


def screen(phase_b, candidates, excluded):
    """Accept only an explicit, text-free, pre-reviewed metadata projection.

    Inventory flags and identifiers must come from an authorized intake. This tool
    cannot grant consent, calculate ancestry, or certify the records that it cites.
    """
    require(len(candidates) <= 72, "Maximum panel size")
    seen = set(excluded)
    reasons = Counter()
    bands = Counter()
    admitted = []
    for x in sorted(
        candidates, key=lambda row: digest(["context-01", row.get("component")])
    ):
        if set(x) - {*FIELDS, *FLAGS, "draft_words", "prefix_words", "split"}:
            raise ValueError("Unexpected intake data")
        if any(not study.present(x.get(k)) for k in FIELDS) or any(
            type(x.get(k)) is not int for k in ("draft_words", "prefix_words")
        ):
            reasons["incomplete"] += 1
            continue
        n = x["draft_words"]
        if not (500 <= n <= 1500 and 900 <= x["prefix_words"] <= 1100):
            reasons["length"] += 1
            continue
        band = 0 if n < 750 else 1 if n < 1100 else 2
        bands[band] += 1
        require(bands[band] <= 24, "Maximum per-band screening allowance")
        if (
            x["scope"] != "local_development"
            or x["split"] != "new_development"
            or not all(x.get(k) is True for k in FLAGS)
        ):
            reasons["missing_clearance_or_site"] += 1
            continue
        identities = {
            x[k] for k in ("component", "work", "series_group", "creator_group")
        }
        if identities & seen:
            reasons["overlap"] += 1
            continue
        if (
            sum(
                (0 if z["draft_words"] < 750 else 1 if z["draft_words"] < 1100 else 2)
                == band
                for z in admitted
            )
            >= 8
        ):
            reasons["band_full"] += 1
            continue
        seen.update(identities)
        admitted.append(x)
    outcomes = eligibility_c(phase_b, admitted)
    require(not outcomes["exclusions"], "Inconsistent enrollment")
    outcomes.update(
        exclusions=dict(reasons),
        screened=len(candidates),
        enrolled=[digest(a) for a in admitted],
    )
    return outcomes


def eligibility():
    phase_b = study.completed(natural.ROOT, "gate-b")
    groups, _ = archive.archive_rows(archive.AREA / archive.ARCHIVE)
    sizes = []
    for task, rows in groups.items():
        r = next(x for x in rows if x["edit"] == 0 and x["outcome"] != "rewrite")
        path = f"campaigns/sprint-{r['n']:06}/loop.json"
        w = read_json(local(archive.AREA / archive.ARCHIVE, path))["contract"]["watch"]
        require(
            w["inputs"][w["tasks"].index(task)] == digest({"ai_draft": r["text"]}),
            "Nonempty prefix or wrong original",
        )
        sizes.append(len(r["text"].split()))
    inventory = read_json(local(archive.AREA, "rd-v3/inventory.json"))
    require(
        inventory["eligible_fresh"] == 0 and inventory["eligible_spent"] == 181,
        "Unexpected reserve",
    )
    # No new contributor/consent register was supplied for this study. Earlier
    # development, benchmark and reference texts are never candidates at intake.
    outcome = screen(
        phase_b, [], set(groups) | {g.removeprefix("dev/edit-") for g in groups}
    )
    outcome.update(
        known_exposed={
            "works": len(groups),
            "draft_words": [min(sizes), max(sizes)],
            "prefix_words": 0,
        },
        spent=inventory["eligible_spent"],
        fresh_prior_reserve=inventory["eligible_fresh"],
        evidence=phase_b["reasons"],
        no_new_consent_register=True,
        decision="no_contextual_trial",
        confirmation=False,
        bias=study.BIAS,
    )
    require(
        not outcome["eligible_to_preflight"] and not outcome["calls"], "Preflight only"
    )
    study.snapshot(ROOT, "gate-c", outcome)
    return outcome


if __name__ == "__main__":
    print(json.dumps(eligibility(), indent=2))
