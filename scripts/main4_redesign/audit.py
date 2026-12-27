"""Reproduce peer claims independently and falsify the earlier decision rule."""

import json

from scripts.main4 import (
    archive,
    authority,
    editorial,
    finding,
    forms,
    opportunity,
    rehearsal,
    scenes,
    study,
    timing,
)
from scripts.main4 import (
    factorial as e,
)
from scripts.main4 import (
    verification as v,
)
from scripts.main4.measurement import EVIDENCE
from scripts.main4_redesign.common import (
    check,
    controls,
    encode,
    freeze,
    old,
    old_bytes,
    require,
    sha,
    size,
)

# Explicit human-readable *researcher* mapping, derived only from prior invented controls.
SURVIVORS = {
    "01": ("brown gloves", "little blue saucer"),
    "02": ("little brown leaf", "drop of water fall from his sleeve"),
    "03": ("through the hole at the top", "a narrow strip"),
    "04": ("on edge in the crack between two boards", "clean paintbrush off the draining board"),
    "05": ("good yellow dress", "The flour was on the second shelf"),
    "06": ("Little triangles, three kinds of filling.", "left sleeve up by the elbow"),
}


def projection():
    results = []
    for sid, sc, compact, broad, ops in controls():
        d = sc["draft"]
        c = sc["contract"]
        numbered = scenes.units(d)

        def para(x):
            return 1 + d[:x].count("\n\n")

        targets = [i for i, _ in c["problems"]]
        details = []
        for n in (1, 2):
            witness, replacement = scenes.detail_binding(sc, n)
            u = next(u for u in numbered if witness in u.text)
            alt = SURVIVORS[sid][n - 1]
            require(broad.count(alt) == 1, "Controlled paraphrase no longer unique")
            details.append(
                {
                    "detail": c["details"][n - 1],
                    "witness": witness,
                    "unit": u.id,
                    "paragraph": u.paragraph,
                    "minute_edit_words_saved": len(witness.split()) - len(replacement.split()),
                    "within_scored_paragraph": u.paragraph in targets,
                    "intersects_assisted_change": any(
                        start < u.stop and stop > u.start for start, stop, _ in ops
                    ),
                    "compact_exact": witness in compact,
                    "broad_exact": witness in broad,
                    "researcher_assessment": "apparent survivor, no independent review",
                    "survivor": alt,
                    "broad_paragraph": 1 + broad[: broad.index(alt)].count("\n\n"),
                }
            )
        packets = [old(f"controlled/packets/{sid}-writer-{a}.json") for a in scenes.ARMS]
        require(
            packets == [e.writer(sc, a) for a in scenes.ARMS]
            and len({encode(forms.projected(p)) for p in packets}) == 1,
            "Evidence differs",
        )
        loads = []
        for order in (0, 1):
            raw = old_bytes(f"checks/dummy-derived/{sid}-read-{order}.json")
            packet = json.loads(raw)
            inputs = forms.projected(packet)
            loads.append(
                {
                    "file_bytes": len(raw),
                    "file_characters": len(raw.decode()),
                    "prompt_bytes": size(packet["prompt"]),
                    "prompt_characters": len(packet["prompt"]),
                    "versions": len(inputs["versions"]),
                    "edges": len(inputs["comparisons"]),
                    "evidence_slots": 2 * len(inputs["comparisons"]),
                }
            )
        simple = editorial.SIMPLE[sid][0]
        results.append(
            {
                "source": sid,
                "words": len(d.split()),
                "units": len(numbered),
                "targets": targets,
                "locks": len(c["locks"]),
                "distinct_sites_for_both_details_and_both_targets": len(
                    set(targets + [x["paragraph"] for x in details])
                ),
                "simple_paragraph": para(d.index(simple)),
                "simple_intersects_assisted": any(
                    a < d.index(simple) + len(simple) and b > d.index(simple) for a, b, _ in ops
                ),
                "details": details,
                "reader": loads,
                "compression_pct": round((1 - len(broad.split()) / len(d.split())) * 100, 3),
                "omission_word_share_pct": round(
                    sum(x["minute_edit_words_saved"] for x in details) * 100 / len(d.split()), 3
                ),
            }
        )
    all_details = [d for r in results for d in r["details"]]
    summary = {
        k: sum(r[k] for r in all_details)
        for k in (
            "within_scored_paragraph",
            "intersects_assisted_change",
            "compact_exact",
            "broad_exact",
        )
    }
    summary.update(
        sites_gt3=sum(r["distinct_sites_for_both_details_and_both_targets"] > 3 for r in results),
        apparent_semantic_survivors=len(all_details),
    )
    return {"summary": summary, "rows": results}


def old_failures():
    # This is a mechanical falsification harness, not a submitted judgment.
    rows = []
    for i in range(6):

        def verdict(o):
            return {"delivered": {"outcome": o}, "evidence_missing": False}

        edges = {
            e.B + "/" + e.A: verdict("win_scene" if i < 3 else "tie"),
            e.B + "/" + e.BASE: verdict("win_scene" if i == 0 else "unknown"),
            e.B + "/" + e.MIN: verdict("win_scene" if i == 0 else "unknown"),
        }
        rows.append(
            {
                "source": i,
                "band": ("short", "medium", "long")[i % 3],
                "contrasts": edges,
                "delivered_hard_break": False,
            }
        )
    decision = e.screen(rows, e.B, e.A)["overall"]
    for r in rows:
        r["contrasts"][e.B + "/" + e.A] = r["contrasts"][e.B + "/" + e.MIN]
    only_one = e.screen(rows, e.B, e.A)["overall"]
    sid, sc, compact, br, ops = next(controls())
    d = sc["draft"]
    texts = e.versions(
        sc,
        sid,
        {
            arm: e.apply_writer(sc, arm, raw)
            for arm, raw in rehearsal.writer_fixtures(sid, sc).items()
        },
    )
    req, k = e.comparison_projection(sc, texts, sid + "-M4", 0)
    ctrl = json.loads(rehearsal.reader_fixture(k))
    ctrl["choices"].pop()
    try:
        e.read(sc, texts, k, encode(ctrl))
        batch = 0
    except ValueError:
        batch = len(k)
    # Same judgment on real changed words, with disjoint target labels.
    pair = {"original": d, "compact": compact}
    reads = []
    for reverse in (False, True):
        left, right = (compact, d) if reverse else (d, compact)
        key = {"i": (sha(left), sha(right))}
        form = {
            "choices": [
                {
                    "id": "i",
                    "vote": "left" if reverse else "right",
                    "extent": "scene",
                    "confidence": "high",
                    "cost": "none",
                    "effects": [
                        {
                            "left": x[int(reverse)],
                            "right": x[int(not reverse)],
                            "why": "No improvement. This reason contradicts the vote.",
                        }
                        for x in EVIDENCE[sid]
                    ],
                }
            ]
        }
        reads.append(e.read(sc, pair, key, encode(form)))
    actual = [a for a, _ in sc["contract"]["problems"]]
    declared = e.preference("compact", "original", pair, reads, actual)
    hidden = e.preference("compact", "original", pair, reads, [1, 2])
    # Swap which nearby difference each order refers to, preserving paragraph IDs.
    same_paragraph = [
        {
            tuple(sorted((sha(d), sha(compact)))): {
                "grounded": 1,
                "sites": [4],
                "cost": "none",
                "extent": "local",
                "vote": sha(compact),
            }
        }
        for _ in range(2)
    ]
    effect = e.preference("compact", "original", pair, same_paragraph, actual)
    # Insert a contradiction outside exact locks. A syntactically valid 'same' has no supporting citations.
    bad = d.replace("black button", "white button")
    require(bad != d and scenes.locks_ok(sc, bad), "Bad adversarial fixture")
    false_same = e.adjudicate(sc, bad, encode({"status": "same", "findings": []}))
    alt = d.replace("brown gloves", "gloves that were brown")
    issue = {
        "kind": "incidental",
        "source": "draft",
        "support": "brown gloves",
        "before": "brown gloves",
        "after": "gloves that were brown",
        "reason": "Synthetic false color loss",
        "detail": "1",
    }
    false_loss = e.adjudicate(sc, alt, encode({"status": "findings", "findings": [issue]}))
    simple_key = e.MIN + "/" + e.BASE
    texts[e.MIN] = bad
    implicit = e.contrasts(sc, texts, [{}, {}], {})[simple_key]
    # Verify another independent edge case: a KEEP candidate can have an unchecked "preserved" review omitted via alias.
    require(
        decision["writer_scale"]
        and not only_one["follow_up"]
        and batch == 13
        and declared["outcome"] == "win_scene"
        and hidden["outcome"] == "win_local"
        and not implicit["fallback"]
        and false_same["strict"] == "preserved",
        "Legacy diagnostic changed",
    )
    return {
        "fixture_only": True,
        "strong_primary_weak_controls": decision,
        "one_win_primary": only_one,
        "missing_last_id_discards_edges": batch,
        "contradictory_explanation_accepted": declared,
        "same_changes_off_target": hidden,
        "same_paragraph_only": effect,
        "wrong_color_false_same": false_same,
        "retained_color_wrong_waiver": false_loss,
        "unreviewed_simple": implicit,
    }


def integrity():
    checks = {}
    sample = archive.coverage()
    require(sample["totals"] == old("verification/coverage.json")["totals"], "Coverage drift")
    counts = sample["by_case"]
    checks["warning_counts"] = sample["totals"]
    checks["auc"] = {
        k: [archive.concordance(counts, k, within) for within in (False, True)]
        for k in ("edits", "covered")
    }
    summary = old("verification/retrieval.json")
    recalc = study.evaluation(summary["by_case"])
    require(recalc["groups"] == summary["groups"], "Counts not reproduced")
    checks["distractor_ranking"] = recalc["groups"]["hard_distractors"]
    checks["hard_group_max"] = [
        (r["atoms_in_targets"], r["n_atoms"])
        for r in summary["by_case"]
        if (r["hard"] or r["tier"] == "reject") and r["atoms_in_targets"] >= 14
    ]
    schedule, vkey = v.schedules()
    initial, _ = v.schedules(original=True)
    checks["schedules"] = {
        k: {role: r["patterns"] for role, r in v.position_audit(x, vkey).items()}
        for k, x in (("initial", initial), ("v2", schedule))
    }
    checks["assembly"] = old("verification/assembly.json")["overall"]["warned_groups"]
    checks["challenge"] = {
        m: {k: r[k] for k in ("hard_left", "safe_kept")}
        for m, r in old("engine/challenge.json").items()
    }
    checks["ledger"] = authority.ledger_cases()["counts"]
    require(checks["ledger"] == old("authority/continuity.json")["counts"], "Continuity drift")
    checks["opportunities"] = opportunity.evaluate()["stats"]
    checks["full3"] = finding.evaluate()["full3"]
    require(
        checks["opportunities"] == old("opportunities/cards.json")["stats"]
        and checks["full3"] == old("opportunities/finding.json")["full3"],
        "Nomination changed",
    )
    timings = old("timing/host.json")
    timing.validate(timings)
    checks["time"] = {
        m: {
            "wall_max": max(r["wall"] for r in timings[m]),
            "process_cpu_max": max(r["process_cpu"] for r in timings[m]),
            "changed_return": sum(r["changed_return"] for r in timings[m]),
            "n": len(timings[m]),
        }
        for m in ("warm", "cold")
    }
    checks["shutdown"] = old("checks/shutdown.json")["offline"]
    return checks


def execute(verify=False):
    check()
    for k, method in (
        ("legacy_meter", old_failures),
        ("prior", integrity),
        ("opportunities", projection),
    ):
        freeze("audit/" + k + ".json", method(), verify)
    return projection()


if __name__ == "__main__":
    t = execute()
    print(t["summary"])
    for r in t["rows"]:
        print(
            r["source"],
            r["omission_word_share_pct"],
            r["simple_paragraph"],
            r["simple_intersects_assisted"],
            r["distinct_sites_for_both_details_and_both_targets"],
        )
