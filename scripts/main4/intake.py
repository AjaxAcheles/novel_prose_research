"""Text-free development intake. No corpus discovery or authority to open a work."""

import re
from collections import Counter
from datetime import date

from scripts.main4.common import encode, freeze, offline, require, sha
from scripts.main4.scenes import band

BANDS = ("short", "medium", "long")
SPLITS = ("development", "training", "confirmation", "excluded")
OPAQUE = (
    "id",
    "author",
    "work",
    "normalized_work",
    "generator",
    "revision",
    "prompt",
    "lineage",
    "rights_ref",
    "withdrawal_ref",
    "overlap_ref",
    "lock_ref",
    "provenance_ref",
    "exclusion_ref",
)
HASH = ("prefix_hash", "draft_hash")
LIST = ("ancestors", "overlap_groups")
FLAGS = (
    "original_weak_ai",
    "real_prefix",
    "contributor_authorized",
    "local_ok",
    "remote_ok",
    "unpublished_or_cleared",
    "withdrawn",
    "lineage_checked",
    "pre_review",
    "prior_exposure",
)
OTHER = ("series", "split", "genre", "pov", "prefix_words", "draft_words", "outline_hash")
FIELDS = (*OPAQUE, *HASH, *LIST, *FLAGS, *OTHER)
CHECKS = (
    "rights",
    "withdrawal",
    "provenance",
    "ancestry",
    "exact_overlap",
    "near_overlap",
    "published_references",
    "quarantine",
    "spent",
    "future_splits",
    "generator_history",
    "training_overlap",
)
CHARS = re.compile("[a-z0-9][a-z0-9_-]{11,63}")
DIGEST = re.compile("[a-f0-9]{64}")
GENRES = ("literary", "mystery", "speculative", "romance", "suspense", "historical", "other")
POVS = ("first", "close_third", "second", "multiple", "omniscient", "other")


def schema():
    raw = {k: {"type": "string", "pattern": "^" + CHARS.pattern + "$"} for k in OPAQUE}
    raw.update({k: {"type": "string", "pattern": "^" + DIGEST.pattern + "$"} for k in HASH})
    raw.update(
        {
            k: {
                "type": "array",
                "items": {"type": "string", "pattern": "^" + CHARS.pattern + "$"},
                "maxItems": 100,
                "uniqueItems": True,
            }
            for k in LIST
        }
    )
    raw.update({k: {"type": "boolean"} for k in FLAGS})
    for tag, opts in (("split", SPLITS), ("genre", GENRES), ("pov", POVS)):
        raw[tag] = {"type": "string", "enum": list(opts)}
    for k in ("prefix_words", "draft_words"):
        raw[k] = {"type": "integer", "minimum": 0}
    raw["outline_hash"] = {"anyOf": [raw["prefix_hash"], {"type": "null"}]}
    raw["series"] = {"anyOf": [raw["author"], {"type": "null"}]}
    return {
        "type": "object",
        "properties": raw,
        "additionalProperties": False,
        "required": list(FIELDS),
    }


def validate(record):
    require(
        type(record) is dict and set(record) == set(FIELDS),
        "Intake schema mismatch. No manuscript fields allowed",
    )
    for key in OPAQUE + HASH:
        pattern = DIGEST if key in HASH else CHARS
        require(type(record[key]) is str and pattern.fullmatch(record[key]), "Invalid identifier")
    for k in FLAGS:
        require(type(record[k]) is bool, "Non-boolean attestation")
    for k in LIST:
        vals = record[k]
        require(
            type(vals) is list
            and len(vals) <= 100
            and all(type(x) is str and CHARS.fullmatch(x) for x in vals)
            and len(set(vals)) == len(vals),
            "Invalid ancestry data",
        )
    for k in ("prefix_words", "draft_words"):
        require(type(record[k]) is int and record[k] >= 0, "Invalid count")
    for k, pattern in (("outline_hash", DIGEST), ("series", CHARS)):
        require(
            record[k] is None or (type(record[k]) is str and pattern.fullmatch(record[k])),
            "Unknown optional field",
        )
    require(
        record["split"] in SPLITS and record["genre"] in GENRES and record["pov"] in POVS,
        "Unclear coverage",
    )


def components(rows, broad):
    """Group the complete graph before any eligibility decisions, even withdrawn connectors."""
    roots = list(range(len(rows)))
    owner = {}

    def root(i):
        while roots[i] != i:
            roots[i] = roots[roots[i]]
            i = roots[i]
        return i

    for i, r in enumerate(rows):
        groups = [
            ("work", r["work"]),
            ("book", r["normalized_work"]),
            ("creator", r["author"]),
            ("prompt", r["prompt"]),
            ("lineage", r["lineage"]),
        ]
        if r["series"]:
            groups.append(("series", r["series"]))
        groups.extend(("content", r[k]) for k in (*HASH, "outline_hash") if r[k])
        groups.extend(("lineage", a) for a in r["ancestors"])
        groups.extend(("overlap_group", g) for g in r["overlap_groups"])
        if broad:
            groups.extend((("generator", r["generator"]), ("revision", r["revision"])))
        for g in groups:
            a, b = root(i), root(owner.setdefault(g, i))
            roots[max(a, b)] = min(a, b)
    return [root(i) for i in range(len(rows))]


def approved(r, receipt, as_of):
    if not receipt or set(receipt) != {"binding", "checks", "checked", "expires", "reviewer"}:
        return False
    if (
        receipt["binding"] != sha(encode(r))
        or type(receipt["reviewer"]) is not str
        or not CHARS.fullmatch(receipt["reviewer"])
    ):
        return False
    if (
        type(receipt["checks"]) is not dict
        or set(receipt["checks"]) != set(CHECKS)
        or not all(v is True for v in receipt["checks"].values())
    ):
        return False
    try:
        return (
            date.fromisoformat(receipt["checked"]) <= as_of < date.fromisoformat(receipt["expires"])
        )
    except (TypeError, ValueError):
        return False


def screen(rows, reviews, day):
    """Read only opaque metadata and reviewer receipts. No remote routes, even with remote_ok."""
    as_of = date.fromisoformat(day)
    require(type(rows) is list and len(rows) <= 72 and type(reviews) is dict, "Unexpected intake")
    for r in rows:
        validate(r)
    ids = {r["id"] for r in rows}
    require(len(ids) == len(rows) and set(reviews) <= ids, "Duplicate or unassigned record")
    works = components(rows, False)
    grouped = components(rows, True)
    blocked = {
        g for r, g in zip(rows, grouped) if r["split"] != "development" or r["prior_exposure"]
    }
    used = set()
    counts = Counter()
    candidates = Counter()
    reasons = Counter()
    included = []
    order = sorted(range(len(rows)), key=lambda i: sha("main4.intake.01/" + rows[i]["id"]))
    for i in order:
        r = rows[i]
        if r["split"] != "development":
            reasons["separate_split"] += 1
            continue
        if not 500 <= r["draft_words"] <= 1500 or not 900 <= r["prefix_words"] <= 1100:
            reasons["outside_window"] += 1
            continue
        bucket = band(r["draft_words"])
        candidates[bucket] += 1
        require(candidates[bucket] <= 24, "Per-band screening cap")
        if (
            r["withdrawn"]
            or not r["local_ok"]
            or not r["contributor_authorized"]
            or not r["unpublished_or_cleared"]
        ):
            reasons["rights_or_withdrawal"] += 1
        elif not all(
            r[k] for k in ("lineage_checked", "original_weak_ai", "real_prefix", "pre_review")
        ):
            reasons["unclear_origin_or_screen"] += 1
        elif grouped[i] in blocked:
            reasons["split_or_exposure"] += 1
        elif not approved(r, reviews.get(r["id"]), as_of):
            reasons["missing_or_stale_receipt"] += 1
        elif works[i] in used:
            reasons["related_work"] += 1
        elif counts[bucket] >= 4:
            reasons["band_full"] += 1
        else:
            used.add(works[i])
            counts[bucket] += 1
            included.append(i)
    return {
        "as_of": day,
        "metadata_rows": len(rows),
        "screened_in_window": dict(candidates),
        "provisional_ids": [rows[i]["id"] for i in included],
        "exclusions": dict(reasons),
        "bands": {
            b: {
                "eligible": counts[b],
                "minimum_gap": max(0, 2 - counts[b]),
                "target_gap": 4 - counts[b],
            }
            for b in BANDS
        },
        "creator_work_components": len(used),
        "including_generator_links": len({grouped[i] for i in included}),
        "represented_genres": dict(Counter(rows[i]["genre"] for i in included)),
        "minimum_development_coverage": all(counts[b] >= 2 for b in BANDS),
        "manuscript_opened": False,
        "dispatch_allowed": False,
        "training_allowed": False,
        "phase_c_unlocked": False,
        "promotion_allowed": False,
    }


def execute(verify=False):
    offline()
    freeze("intake/record.schema.json", schema(), verify=verify)
    freeze("intake/blank.json", {"records": [], "review_receipts": {}}, verify=verify)
    freeze(
        "intake/receipt-requirements.json",
        {
            "scope": "prior human verification, metadata only",
            "fields": ["binding", "reviewer", "checked", "expires", "checks"],
            "checks": list(CHECKS),
        },
        verify=verify,
    )
    result = screen([], {}, "2026-12-27")
    freeze("intake/readiness.json", result, verify=verify)
    return result


if __name__ == "__main__":
    print(execute())
