"""I2. A metadata-only sampler for the actual context window. Does not read submissions."""

from collections import Counter, defaultdict
from datetime import date

from scripts.main4 import intake as prior
from scripts.main4_redesign import embedding
from scripts.main4_redesign.common import (
    check,
    controls,
    encode,
    freeze,
    old,
    require,
    sha,
)

CELLS = tuple(a + "_" + b for a in prior.BANDS for b in ("500-749", "750-1000"))


def exclusions():
    values = set()
    for _, s, c, x, _ in controls():
        values.update([s["prefix"], s["draft"], c, x])
    for _, s, versions in embedding.contexts().values():
        values.update([s.context, *versions.values()])
    values.add(embedding.contexts(enrollment=True)["03"][2]["C"])
    return {sha(t + sep) for sep in ("", "\n") for t in values}


def cell(r):
    n = r["prefix_words"]
    if 500 <= r["draft_words"] <= 1500 and 500 <= n <= 1000:
        return prior.band(r["draft_words"]) + ("_500-749" if n < 750 else "_750-1000")
    return None


def order(i):
    return sha("I2-coverage/" + i)


def matching(candidates):
    """At most 3**6 states. Choose each work once. Cover distinct cells, then maximize n."""
    groups = defaultdict(list)
    for group, identifier, category in candidates:
        groups[group].append((order(identifier), identifier, CELLS.index(category)))
    start = (0,) * len(CELLS)
    paths = {start: ()}
    for group in sorted(groups.values(), key=min):
        future = paths.copy()
        for counts, path in paths.items():
            for key, identifier, where in sorted(group):
                if counts[where] == 2:
                    continue
                n = counts[:where] + (counts[where] + 1,) + counts[where + 1 :]
                proposal = tuple(sorted((*path, (key, identifier))))
                if n not in future or proposal < future[n]:
                    future[n] = proposal
        paths = future
    n = min(paths, key=lambda t: (-sum(bool(i) for i in t), -sum(t), paths[t]))
    return [i for _, i in paths[n]]


def screen(rows, reviews, day, forbidden):
    require(
        type(rows) is list
        and len(rows) <= 72
        and type(reviews) is dict
        and type(forbidden) in (set, frozenset)
        and exclusions() <= forbidden,
        "Missing coverage or exclusion registry",
    )
    for r in rows:
        prior.validate(r)
    indexed = {r["id"]: i for i, r in enumerate(rows)}
    require(
        len(indexed) == len(rows) and set(reviews) <= set(indexed),
        "Duplicate identity or unassigned receipt",
    )
    as_of = date.fromisoformat(day)
    work = prior.components(rows, False)
    family = prior.components(rows, True)
    blocked = {
        family[i]
        for i, r in enumerate(rows)
        if r["split"] != "development"
        or r["prior_exposure"]
        or any(r[k] in forbidden for k in ("prefix_hash", "draft_hash", "outline_hash"))
    }
    available = []
    reasons = Counter()
    screened = Counter()
    for i, r in enumerate(rows):
        if r["split"] != "development":
            reasons["separate_split"] += 1
            continue
        address = cell(r)
        if address is None:
            reasons["window"] += 1
            continue
        band = prior.band(r["draft_words"])
        screened[band] += 1
        require(screened[band] <= 24, "Band exceeds frozen screen")
        if r["withdrawn"] or not all(
            r[k] for k in ("contributor_authorized", "unpublished_or_cleared", "local_ok")
        ):
            reasons["rights_or_withdrawal"] += 1
        elif family[i] in blocked:
            reasons["split_exposure_or_fixture"] += 1
        elif not all(
            r[k] for k in ("original_weak_ai", "real_prefix", "pre_review", "lineage_checked")
        ):
            reasons["origin"] += 1
        elif not prior.approved(r, reviews.get(r["id"]), as_of):
            reasons["review"] += 1
        else:
            available.append((work[i], r["id"], address))
    selected = matching(available)
    reasons["related_or_capacity"] += len(available) - len(selected)
    cells = Counter(cell(rows[indexed[identifier]]) for identifier in selected)
    require(
        len({work[indexed[k]] for k in selected}) == len(selected)
        and len(selected) + sum(reasons.values()) == len(rows),
        "Counting or independence error",
    )
    return {
        "day": day,
        "rows": len(rows),
        "provisional_ids": selected,
        "distinct_works": len(selected),
        "effective_generator_clusters": len({family[indexed[k]] for k in selected}),
        "minimum_window_coverage": len(cells) == 6,
        "target_window_coverage": sum(cells.values()) == 12,
        "counts": {k: cells[k] for k in CELLS},
        "exclusions": dict(reasons),
        "screened_by_draft_band": dict(screened),
        "dispatch": False,
        "user_material_read": False,
        "confirmation": False,
        "training": False,
        "promotion": False,
    }


def exercise():
    """Artificial metadata only. No submitted or operational rights receipts."""
    day = "2026-12-27"

    def make(i):
        r = {key: sha("fixture-only" + key + str(i))[:20] for key in prior.OPAQUE}
        r.update({k: sha("synthetic" + k + str(i)) for k in prior.HASH})
        r.update({k: True for k in prior.FLAGS})
        r.update(
            series=None,
            split="development",
            genre="other",
            pov="first",
            draft_words=(500, 749, 750, 1099, 1100, 1500)[i % 6],
            prefix_words=(500, 750, 749, 1000, 680, 900)[i % 6],
            outline_hash=None,
            withdrawn=False,
            remote_ok=False,
            prior_exposure=False,
            ancestors=[],
            overlap_groups=[],
        )
        return r

    def receipts(rows):
        return {
            r["id"]: {
                "binding": sha(encode(r)),
                "checks": {k: True for k in prior.CHECKS},
                "checked": day,
                "expires": "2026-12-28",
                "reviewer": "fixture_no_authority",
            }
            for r in rows
        }

    forbidden = exclusions()

    def sample(rows, stamp=None, when=day):
        return screen(rows, receipts(rows) if stamp is None else stamp, when, forbidden)

    rows = [make(i) for i in range(12)]
    report = {
        "balanced": sample(rows),
        "minimum": sample(rows[:6]),
        "missing": sample(rows, {}),
        "expiry": sample(rows, when="2026-12-28"),
        "withdrawn": sample([r | {"withdrawn": True} for r in rows]),
        "rights": sample([r | {"local_ok": False, "remote_ok": True} for r in rows]),
        "rebound": sample([r | {"genre": "literary"} for r in rows], receipts(rows)),
        "exposed": sample([r | {"prior_exposure": True} for r in rows]),
        "misdeclared": sample([r | {"prefix_hash": sorted(forbidden)[0]} for r in rows]),
        "outside": sample([r | {"prefix_words": (499, 1001)[i % 2]} for i, r in enumerate(rows)]),
        "same_family": sample([r | {"generator": rows[0]["generator"]} for r in rows[:6]]),
        "bridge": sample(
            [
                rows[0],
                rows[1] | {"author": rows[0]["author"], "withdrawn": True},
                rows[2] | {"generator": rows[1]["generator"], "split": "training"},
            ]
        ),
    }
    allow = {"balanced", "minimum", "same_family"}
    require(
        all(x["distinct_works"] == 0 for k, x in report.items() if k not in allow)
        and report["balanced"]["target_window_coverage"]
        and report["minimum"]["minimum_window_coverage"]
        and report["same_family"]["effective_generator_clusters"] == 1,
        "Eligibility error",
    )
    require(sample(rows[::-1]) == report["balanced"], "Selection order dependence")
    old = prior.screen(rows, receipts(rows), day)
    candidates = sorted(
        [(i, r["id"], cell(r)) for i, r in enumerate(rows[:6])], key=lambda x: order(x[1])
    )
    # First two occurrences of one component can land in two competing cells.
    first = candidates[0][2]
    second = candidates[1][2]
    conflict = [
        (1, candidates[0][1], first),
        (1, candidates[1][1], second),
        (2, candidates[2][1], first),
    ]
    better = matching(conflict)
    greedy = {}
    used = set()
    for group, identifier, category in conflict:
        if group in used or len(greedy.get(category, [])) >= 2:
            continue
        used.add(group)
        greedy.setdefault(category, []).append(identifier)
    require(
        len({cell0 for _, k, cell0 in conflict if k in better}) == 2 and len(greedy) == 1,
        "Matching failure",
    )
    return {
        "synthetic_only": True,
        "cases": report,
        "old_window_works": old["creator_work_components"],
        "conflict": {"greedy_cells": 1, "matched_cells": 2},
        "known_control_digests": len(forbidden),
    }


def execute(verify=False):
    check()
    require(old("intake/record.schema.json") == prior.schema(), "Schema drift")
    forbidden = exclusions()
    preflight = screen([], {}, "2026-12-27", forbidden)
    freeze("context/intake.json", preflight, verify)
    freeze("context/metadata-fixtures-v2.json", exercise(), verify)
    return preflight


if __name__ == "__main__":
    print(execute())
