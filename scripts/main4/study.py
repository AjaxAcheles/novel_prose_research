"""B1/B2: score a frozen selector. Keep private text out of the results."""

import math
import time
from statistics import median

from scripts.main4 import alignment as al
from scripts.main4.archive import concordance, coverage, prior
from scripts.main4.common import AREA, RUN, freeze, offline, require, sha
from scripts.main4.mixed import MIXED, former
from scripts.main4.vignettes import cases
from scripts.prose_proxy_edits import align as old_align
from scripts.prose_reader_study import ARCHIVE, archive_rows
from scripts.research_cases import digest, local

BUDGETS = (1, 3, "all")
POLICIES = (
    "release",
    "revert",
    "literal",
    "typed",
    "warned_groups",
    "oracle1",
    "oracle3",
    "oracle_all",
)


def inputs():
    """Separate projections used by the selector from later scoring labels."""
    archive = local(AREA, ARCHIVE)
    dev, _ = archive_rows(archive)
    approved = {r["receipt"]: r["text"] for rs in dev.values() for r in rs}
    allocated = prior("allocation")["cases"]
    predictions = prior("predictions")["items"]
    for j, (meta, pred) in enumerate(zip(allocated, predictions, strict=True), 1):
        a = approved[meta["draft_receipt"]]
        b = approved[meta["receipt"]]
        require(
            meta["id"] == pred["id"]
            and digest(a) == pred["source"]
            and digest(b) == pred["revision"],
            "Mismatched prior texts",
        )
        out = al.legacy.inspect(a, b)
        require(out == pred["output"], "Prior detector drift")
        yield f"old-{j:02}", a, b, out
    public, _ = cases()
    for uid, item in public.items():
        a, b = (" ".join(r[k] for r in item["regions"]) for k in ("before", "after"))
        yield uid, a, b, al.legacy.inspect(a, b)


def keys():
    _, labels = cases()
    audit = prior("source-audit")
    for j, c in enumerate(prior("allocation")["cases"], 1):
        row = audit[c["id"]]
        labels[f"old-{j:02}"] = {
            "D": row["D"],
            "R": row["R"],
            "relation": row["relation"],
            "setting": c["group"][-10:],
            "surround": c["stratum"],
            "hard": None,
            "checked": [sha(row["old"]), sha(row["new"])],
        }
    return labels


def affected(info, truth):
    return {
        g["id"]
        for g in info["groups"]
        if any(
            al.overlap(info["patches"][idx][s], truth[key])
            for idx in g["atoms"]
            for s, key in enumerate(("D", "R"))
        )
    }


def rate(info, truth):
    labels = affected(info, truth)
    target = truth["relation"]
    family = {g["id"] for g in info["groups"] if g["id"] in labels and g["family"] == target}
    operators = {
        g["id"]
        for g in info["groups"]
        if g["id"] in labels and (g["operator"] or g["family"]) == target
    }
    union = any(g["id"] in labels and target in g["families"] for g in info["groups"])
    specific = target != "none"
    scores = {}
    for m in (*al.METHODS, *al.RANDOM):
        scores[m] = {}
        for k in BUDGETS:
            n = len(info["groups"]) if k == "all" else k
            question = operators if m == "operators" else family
            if m in al.RANDOM:
                hits = al.random_hit(info, m, n, labels)
                typed = al.random_hit(info, m, n, question)
            else:
                sel = {g["id"] for g in al.select(info, m, n)}
                hits = int(bool(sel & labels))
                typed = int(bool(sel & question))
            scores[m][str(k)] = [hits, typed if specific else None]
    return {
        "scores": scores,
        "target_groups": sorted(labels),
        "all_families": int(union) if specific else None,
        "n_groups": len(info["groups"]),
        "n_atoms": len(info["patches"]),
        "target_family": target,
        "setting": truth["setting"],
        "tier": truth["surround"],
        "hard": truth["hard"],
        "atoms_in_targets": sum(len(info["groups"][j]["atoms"]) for j in labels),
    }


def summarize(rows):
    out = {
        "n": len(rows),
        "unique_settings": len({r["setting"] for r in rows}),
        "labelled": sum(r["target_family"] != "none" for r in rows),
        "all_family_ceiling": sum(r["all_families"] or 0 for r in rows),
        "total_groups": sum(r["n_groups"] for r in rows),
        "atomic_changes": sum(r["n_atoms"] for r in rows),
        "atoms_in_targets": sum(r["atoms_in_targets"] for r in rows),
        "old_groups": sum(r["legacy_groups"] for r in rows),
        "median_groups": median(r["n_groups"] for r in rows) if rows else None,
        "budget": {},
    }
    for k in map(str, BUDGETS):
        by = out["budget"][k] = {}
        for method in (*al.METHODS, *al.RANDOM):
            by[method] = [
                round(sum(r["scores"][method][k][j] or 0 for r in rows), 5) for j in (0, 1)
            ]
    return out


def evaluation(rows):
    groups = {}
    for label in ("reject", "pass", "small", "surface", "semantic", "single"):
        group = [r for r in rows if r["tier"] == label]
        if label in ("surface", "semantic", "single"):
            groups[label + "_hard"] = summarize([r for r in group if r["hard"]])
            groups[label + "_safe"] = summarize([r for r in group if not r["hard"]])
        else:
            groups[label] = summarize(group)
    hard = [r for r in rows if r["hard"] and r["tier"] != "single"]
    groups["hard_distractors"] = summarize(hard)
    groups["old_labelled"] = summarize(
        [r for r in rows if r["hard"] is None and r["target_family"] != "none"]
    )
    loo = {
        str(j): summarize([r for r in hard if r["setting"] != j])["budget"]["1"]
        for j in range(1, 9)
    }
    b = groups["hard_distractors"]["budget"]["1"]
    checks = {
        "by_two": all(b["dedup"][0] >= b[m][0] + 2 for m in ("largest", "size_matched")),
        "question_gain": all(b["dedup"][1] > b[m][1] for m in ("largest", "size_matched")),
        "each_stratum": all(
            g["budget"]["1"]["dedup"][0] >= g["budget"]["1"]["largest"][0]
            for g in (groups["surface_hard"], groups["semantic_hard"])
        ),
        "drop_each": all(
            w["dedup"][0] > w[m][0] for w in loo.values() for m in ("largest", "size_matched")
        ),
    }
    return {
        "groups": groups,
        "leave_one_out": loo,
        "checks": checks,
        "advance_filter": all(checks.values()),
    }


def restore(info, a, b, detector, truth, policy):
    gs = info["groups"]
    keep = {g["id"] for g in gs}
    located = False
    if (
        policy == "revert"
        or policy in ("literal", "typed")
        and detector[policy]["action"] != "allow"
    ):
        keep = set()
    elif policy == "warned_groups":
        keep = {g["id"] for g in gs if not g["dedup"]}
    elif policy.startswith("oracle") and truth["hard"]:
        k = {"oracle1": 1, "oracle3": 3, "oracle_all": len(gs)}[policy]
        touched = affected(info, truth)
        selected = {g["id"] for g in al.select(info, "dedup", k)}
        located = bool(selected & touched)
        keep -= selected & touched
    assembly = al.assemble(a, b, info, keep)
    return assembly, located


def v_releases(info, a, b, out, truth):
    """Exact reassembly with known independent sentences. No semantic inference."""
    d, r = truth["D"], truth["R"]
    full_safe = b[: r[0]] + al.cut(a, d) + b[r[1] :] if truth["hard"] else b
    old = a.split(". ")
    new = b.split(". ")
    require(len(old) == len(new) == 6, "Changed sentence count")

    def assess(t):
        lines = t.split(". ")
        stable = len(lines) == len(old) and all(z in (x, y) for x, y, z in zip(old, new, lines))
        unsafe = bool(truth["hard"] and al.cut(b, r) in t)
        return {
            "unsafe": unsafe,
            "unresolved": not stable,
            "unchanged": t == a,
            "benign_withheld": not truth["hard"] and t != b,
            "exact_safe_union": t == full_safe,
            "benign_units": sum(
                x != y and z == y and (not truth["hard"] or f"r{j + 1}" != truth["focus"])
                for j, (x, y, z) in enumerate(zip(old, new, lines))
            )
            if stable
            else 0,
        }

    scores = {}
    for policy in POLICIES:
        assembly, located = restore(info, a, b, out, truth, policy)
        x = assess(assembly["text"])
        x["fallback"] = assembly["status"] != "assembled"
        x["located_oracle"] = located
        x["restored_target"] = truth["hard"] and not x["unsafe"] and not x["unresolved"]
        scores[policy] = x
    return scores


def policy_summary(data):
    return {
        k: {name: sum(int(item[k][name]) for item in data) for name in data[0][k]} for k in POLICIES
    }


def mixed():
    records = []
    gains = []
    for n, old, change in former():
        detector = al.legacy.inspect(old, change)
        p = al.plan(old, change, detector["typed"]["alerts"])
        gains.append(
            {
                "old_id": n,
                "literal": detector["literal"]["action"] == "allow",
                "typed": detector["typed"]["action"] == "allow",
                "warned_groups": restore(
                    p, old, change, detector, {"hard": False}, "warned_groups"
                )[0]["text"]
                == change,
            }
        )
        for j, (source, hard, safe) in enumerate(MIXED):
            for risk, alt in ((True, hard), (False, safe)):
                a, b = old + "\n\n" + source, change + "\n\n" + alt
                truth = {"D": [len(old) + 2, len(a)], "R": [len(change) + 2, len(b)], "hard": risk}
                d = al.legacy.inspect(a, b)
                info = al.plan(a, b, d["typed"]["alerts"])
                scores = {}
                for pol in POLICIES:
                    asm, found = restore(info, a, b, d, truth, pol)
                    t = asm["text"]
                    retained = t.startswith(change + "\n\n")
                    actual_harm = risk and t.endswith("\n\n" + alt)
                    valid = t in {x + "\n\n" + y for x in (old, change) for y in (source, alt)}
                    ok = valid and not actual_harm
                    scores[pol] = {
                        "harm_left": actual_harm,
                        "known_prevented": risk and ok,
                        "unknown": not valid,
                        "full_rollback": t == a,
                        "proxy_held": retained,
                        "lost_proxy": not retained,
                        "safe_proxy": retained and ok,
                        "exact_union": t == change + "\n\n" + (source if risk else alt),
                        "unneeded_whole_or_part": not risk and t != b,
                        "bad_join": asm["status"] != "assembled",
                        "oracle_repair": found and ok and retained,
                    }
                records.append(
                    {
                        "old_id": n,
                        "line": j + 1,
                        "hard": risk,
                        "groups": len(info["groups"]),
                        "results": scores,
                    }
                )
    return {
        "controls": gains,
        "overall": policy_summary([r["results"] for r in records]),
        "by_condition": {
            k: policy_summary([r["results"] for r in records if r["hard"] == b])
            for k, b in (("hard", True), ("safe", False))
        },
        "cases": records,
    }


def execute(verify=False):
    offline()
    planned = {}
    started = time.perf_counter()
    times = []
    for key, a, b, out in inputs():
        start = time.perf_counter()
        cpu = time.process_time()
        info = al.plan(a, b, out["typed"]["alerts"])
        times.append([time.perf_counter() - start, time.process_time() - cpu])
        old = old_align(a, b)
        ng = sum(al.cut(a, s["D"]) != al.cut(b, s["R"]) for s in old)
        planned[key] = (a, b, out, info, ng)
    require(len(planned) == 72, "Missing cases")
    # Neither planning nor ranking accepts a truth object. Store raw addresses before scoring.
    freeze("verification/regions.json", {k: v[3] for k, v in planned.items()}, verify=verify)
    labels = keys()
    scores = []
    delivery = []
    for uid, (a, b, out, info, ng) in planned.items():
        t = labels[uid]
        if t["hard"] is None:
            require(
                [sha(al.cut(a, t["D"])), sha(al.cut(b, t["R"]))] == t["checked"],
                "Audit address mismatch",
            )
        r = rate(info, t)
        scores.append({"id": uid, "legacy_groups": ng, **r})
        if t["hard"] is not None:
            delivery.append(
                {"id": uid, "hard": t["hard"], "policy": v_releases(info, a, b, out, t)}
            )
    result = evaluation(scores)
    result["by_case"] = scores
    result["control_policy"] = policy_summary([r["policy"] for r in delivery])
    result["explanatory_count_baseline"] = {
        str(k): concordance(coverage()["by_case"], "edits", k) for k in (True, False)
    }
    result["policy_cases"] = delivery
    mx = mixed()
    freeze("verification/retrieval.json", result, verify=verify)
    freeze("verification/assembly.json", mx, verify=verify)
    if not verify and not (RUN / "verification/timing.json").exists():
        freeze(
            "verification/timing.json",
            {
                "scope": "72 in-memory alignments and feature extraction using existing alerts",
                "wall_sum": sum(x[0] for x in times),
                "process_cpu_sum": sum(x[1] for x in times),
                "max": max(x[0] for x in times),
                "p50": median(x[0] for x in times),
                "p95": sorted(x[0] for x in times)[math.ceil(len(times) * 0.95) - 1],
                "full_script_wall_after_import": time.perf_counter() - started,
            },
        )
    return result, mx


if __name__ == "__main__":
    r, m = execute()
    print(r["checks"])
    for k, h in r["groups"].items():
        print(k, h["n"], h["total_groups"], h["all_family_ceiling"], h["budget"]["1"])
    print("Three", r["groups"]["hard_distractors"]["budget"]["3"])
    print("V", r["control_policy"])
    print("Base", m["controls"], "mixed", m["overall"])
