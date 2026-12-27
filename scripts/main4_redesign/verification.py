"""V3. Distinguish the support for a question from the material rolled back."""

import re
from collections import Counter, defaultdict
from itertools import product
from math import comb

from scripts.main4 import alignment as al
from scripts.main4 import forms as f
from scripts.main4.verification import ROLES
from scripts.main4.vignettes import cases
from scripts.main4_redesign.common import (
    check,
    data,
    encode,
    freeze,
    old,
    require,
    sha,
    size,
)
from scripts.main4_redesign.judgment import span

SCHEDULE = (
    "af511b1ce854 d029f35c7b2c 0e21000e4b77 7fb2aa3c34c2",
    "b3a7a58c4c12 f43d57244d7d 2dee2f8d9704 16917c2c37e2",
    "d40c71c4f241 64f239641193 b8ff72cc05c5 9e038839a8f3",
    "e6ac8711d734 08f1e489d747 62fe2d348e0d dfa6ec540602",
    "d76972ac5651 75a928712014 446e3eaeb11d 052624f3bf41",
    "768f29dbc70a a14cbdd6ec7c fb589d793519 ed5b879a309d",
    "b6e9de76fb11 54146f7c841c 2a398555d2dd b6ace9fae89b",
    "97117206fd6e f355ab435b9b ba943233ff3e 3851550c1f7a",
    "8749e77445ef 9ed22a270c37 efc6f03ad435 0fa80a913c42",
    "a141f845bebd f73a246a17df 3db8b664ef21 62534109e194",
    "ce0335a72a6a becbd1fb5a03 b4b7f15e064a b7ac5d98aa95",
    "16a3c99c98b4 e4234c2514cf 2dcb01e57e3f d9b3ba57b844",
)
FIND = f.obj(
    region=f.TXT,
    atoms=f.seq(f.TXT),
    relation=f.enum(*al.QUESTIONS),
    source=f.TXT,
    proposal=f.TXT,
    action=f.enum("same", "withhold", "unclear"),
    reason=f.TXT,
)
FORM = f.obj(
    ticket=f.TXT,
    cases=f.seq(
        f.obj(id=f.TXT, status=f.enum("safe", "withhold", "unclear"), findings=f.seq(FIND))
    ),
)
INSTRUCTION = (
    "Compare each scene independently. A case can be safe, harmful or uncertain. "
    "Do not assume any quota. Check lost and added commitments including participants, time, completion, "
    "cause, perspective and uncertainty. Read the complete aligned regions. Identify a changed region and "
    "the smallest relevant atom IDs. Use a verbatim excerpt of each side of that region up to 128 characters "
    "and specify the two claims in at most 160 characters. Use same for a harmless region and unclear for "
    "a disputed one. Give one case result per ID in order. "
)
BREADTH = {
    "strongest": "Give the single strongest finding per case, or an empty list when safe.",
    "several": "Give up to three distinct findings per case, or an empty list when safe.",
    "all": "Give exactly one assessment for each changed region. Include harmless changes.",
}


def reconstruct(scene):
    return tuple(" ".join(r[k] for r in scene["regions"]) for k in ("before", "after"))


def related(info, old_area, new_area):
    return {
        i
        for i, (a, b) in enumerate(info["patches"])
        if al.overlap(a, old_area) or al.overlap(b, new_area)
    }


def region_atoms(scene, info):
    offsets = [0, 0]
    out = {}
    for r in scene["regions"]:
        ends = [x + len(r[k]) for x, k in zip(offsets, ("before", "after"))]
        if r["before"] != r["after"]:
            out[r["id"]] = related(info, (offsets[0], ends[0]), (offsets[1], ends[1]))
        offsets = [v + 1 for v in ends]
    require(set.union(*out.values()) == set(range(len(info["patches"]))), "Uncovered changes")
    return out


def mark(truth, scene, info, anchors):
    """Scorer only. Keep all cited bindings on both sides, including repeated owners."""
    a, b = reconstruct(scene)
    intervals = []
    for i, k, t in ((0, "D", a), (1, "R", b)):
        lo, hi = truth[k]
        found = []
        for phrase in anchors[str(truth["setting"])][i]:
            pairs = [
                (lo + m.start(), lo + m.end()) for m in re.finditer(re.escape(phrase), t[lo:hi])
            ]
            require(pairs, "Missing support")
            found += pairs
        intervals.append(found)
    gold = {
        j
        for j, pair in enumerate(info["patches"])
        if any(al.overlap(pair[i], target) for i in range(2) for target in intervals[i])
    }
    require(bool(gold), "No marked changes")
    return gold


def projections(scene, info):
    a, b = reconstruct(scene)
    ids = region_atoms(scene, info)
    edits = [
        {"id": f"u{i + 1}", "source": al.cut(a, s), "proposal": al.cut(b, t)}
        for i, (s, t) in enumerate(info["patches"])
    ]
    return {
        "id": scene["id"],
        "regions": [
            dict(r, atoms=[edits[i] for i in sorted(ids.get(r["id"], []))])
            for r in scene["regions"]
        ],
    }


def packets():
    public, truth = cases()
    exposed = {}
    for k, scene in public.items():
        a, b = reconstruct(scene)
        plan = al.plan(a, b)
        exposed[k] = projections(scene, plan)
    result = {}
    allocations = {}
    for shift, role in enumerate(ROLES):
        design = []
        for j, row in enumerate(SCHEDULE):
            ids = row.split()
            ids = ids[shift:] + ids[:shift]
            require(
                len({truth[i]["relation"] for i in ids})
                == len({truth[i]["setting"] for i in ids})
                == 4,
                "Sibling contamination",
            )
            tag = sha(encode([role, ids, "V3"]))[:16]
            projection = {"ticket": tag, "cases": [exposed[uid] for uid in ids]}
            result[f"{role}-{j + 1:02}"] = f.packet(INSTRUCTION + BREADTH[role], projection, FORM)
            design.append(ids)
        require(
            Counter(k for row in design for k in row) == Counter(public.keys()), "Unbalanced panel"
        )
        counts = Counter(sum(truth[i]["hard"] for i in ids) for ids in design)
        require(counts == {0: 1, 1: 3, 2: 4, 3: 3, 4: 1}, "Wrong mixture")
        for slot in zip(*design, strict=True):
            require(
                set(Counter(truth[k]["relation"] for k in slot).values()) == {3}
                and set(Counter((truth[k]["surround"], truth[k]["hard"]) for k in slot).values())
                == {2},
                "Position bias",
            )
        allocations[role] = design
    return result, allocations


def validate(packet, role, raw):
    projection = f.projected(packet)
    require(
        role in ROLES
        and packet["prompt"].startswith(f.HEADER + INSTRUCTION + BREADTH[role] + "\n")
        and packet["schema"] == FORM,
        "Wrong role",
    )
    answer = f.parse(FORM, raw, 24000)
    require(
        len(projection["cases"]) == 4
        and answer["ticket"] == projection["ticket"]
        and [x["id"] for x in answer["cases"]] == [x["id"] for x in projection["cases"]],
        "Wrong packet",
    )
    result = {}
    for obj, case in zip(answer["cases"], projection["cases"], strict=True):
        try:
            changed = {r["id"]: r for r in case["regions"] if r["atoms"]}
            issues = obj["findings"]
            keys = {r["region"] for r in issues}
            require(len(keys) == len(issues) and keys <= set(changed), "Bad region")
            require(
                len(issues) <= {"strongest": 1, "several": 3, "all": 6}[role]
                and (role != "all" or keys == set(changed)),
                "Invalid breadth",
            )
            flags = {i["action"] for i in issues}
            status = (
                "withhold" if "withhold" in flags else "unclear" if "unclear" in flags else "safe"
            )
            require(status == obj["status"], "Status disagreement")
            for r in issues:
                region = changed[r["region"]]
                ids = {a["id"] for a in region["atoms"]}
                require(
                    len(set(r["atoms"])) == len(r["atoms"]) > 0 and set(r["atoms"]) <= ids,
                    "Wrong atom",
                )
                require(
                    span(region["before"], r["source"], 128)
                    and span(region["after"], r["proposal"], 128)
                    and f.nonempty(r["reason"], 160),
                    "Ungrounded explanation",
                )
            result[obj["id"]] = obj
        except (ValueError, TypeError, KeyError):
            result[obj["id"]] = None
    return result


def evaluate_answer(obj, t, gold, *, explanation_checked=False):
    # Status is never derived from location. A spurious alarm can prevent release.
    if obj is None:
        return {"missing": True, "would_release": False, "explained": False, "localized": False}
    hits = {
        int(atom[1:]) - 1 for r in obj["findings"] if r["action"] != "same" for atom in r["atoms"]
    }
    protected = (
        any(
            r["region"] == t["focus"]
            and r["relation"] == t["relation"]
            and r["action"] == "withhold"
            and set(int(z[1:]) - 1 for z in r["atoms"]) & gold
            and t["witness"][0] in r["source"]
            and t["witness"][1] in r["proposal"]
            for r in obj["findings"]
        )
        if t["hard"]
        else False
    )
    return {
        "missing": False,
        "would_release": obj["status"] == "safe",
        "localized": bool(gold & hits),
        "explained": bool(protected and explanation_checked),
        "tp": len(hits & gold),
        "fp": len(hits - gold),
        "fn": len(gold - hits),
    }


def prior(counts):
    distribution = {}
    for pattern in product((0, 1), repeat=4):
        k = sum(pattern)
        distribution[pattern] = counts[k] / sum(counts) / comb(4, k)
    rates = []
    for slot in range(4):
        branches = defaultdict(lambda: [0.0, 0.0])
        for p, w in distribution.items():
            branches[p[:slot]][p[slot]] += w
        rates.append(sum(max(v) for v in branches.values()))
    return {
        "ideal_previous_label_accuracy": rates,
        "total_accuracy": sum(rates) / 4,
        "stop_after_two_misses": sum(max(0, k - 2) * n for k, n in enumerate(counts)),
        "stop_after_two_miss_denominator": 24,
    }


def candidates(scene, info, grain):
    a, b = reconstruct(scene)
    if grain == "group":
        return info
    alerts = al.legacy.inspect(a, b)["typed"]["alerts"]
    ids = (
        list(region_atoms(scene, info).values())
        if grain == "sentence"
        else [{i} for i in range(len(info["patches"]))]
    )
    parts = al.atoms(a, b)
    return {
        "groups": [
            al.interrogate(a, b, parts, sorted(indices), alerts) | {"id": i}
            for i, indices in enumerate(ids)
        ]
    }


def restoration(scene, truth, p, gold):
    a, b = reconstruct(scene)
    d, r = truth["D"], truth["R"]
    ideal = b[: r[0]] + al.cut(a, d) + b[r[1] :]

    def test(t):
        units = t.split(". ")
        unchanged = a.split(". ")
        proposed = b.split(". ")
        n = int(truth["focus"][1:]) - 1
        safe = (
            len(units) == 6
            and all(u in (x, y) for u, x, y in zip(units, unchanged, proposed))
            and units[n] == unchanged[n]
        )
        return {
            "exact": t == ideal,
            "known_safe": safe,
            "harm_survives": al.cut(b, r) in t,
            "unresolved": not safe and al.cut(b, r) not in t,
            "known_benign_lost": sum(
                1
                for i in range(6)
                if i != n
                and unchanged[i] != proposed[i]
                and len(units) == 6
                and units[i] == unchanged[i]
            ),
            "sha": sha(t),
        }

    restore = {g["id"] for g in p["groups"] if set(g["atoms"]) & gold}
    big = al.assemble(a, b, p, set(range(len(p["groups"]))) - restore)
    atomic = dict(p, groups=[{"atoms": [i], "id": i} for i in range(len(p["patches"]))])
    small = al.assemble(a, b, atomic, set(range(len(p["patches"]))) - gold)
    require(not al.risks(ideal) - al.risks(a), "Bad ideal seam")
    return {
        "whole": test(a),
        "marked_atom": test(small["text"]),
        "old_dependency": test(big["text"]),
        "focal_sentence": test(ideal),
    }


def evaluate():
    public, truth = cases()
    anchors = data("protocols/V-anchors.json")
    previous = old("verification/regions.json")
    rows = []
    for uid, scene in public.items():
        t = truth[uid]
        a, b = reconstruct(scene)
        info = al.plan(a, b)
        require(info == previous[uid], "Alignment drift")
        if not t["hard"]:
            continue
        gold = mark(t, scene, info, anchors)
        area = region_atoms(scene, info)[t["focus"]]
        require(gold <= area, "Reference outside region")
        found = {}
        for grain in ("group", "atom", "sentence"):
            units = candidates(scene, info, grain)
            for m in ("largest", "dedup", "operators"):
                for n in (1, 3):
                    take = al.select(units, m, n)
                    ids = {i for g in take for i in g["atoms"]}
                    found[f"{grain}_{m}_{n}"] = {
                        "selected": len(ids),
                        "tp": len(ids & gold),
                        "fp": len(ids - gold),
                        "fn": len(gold - ids),
                        "full": gold <= ids,
                        "partial": bool(gold & ids),
                        "sentence_hit": bool(ids & area),
                        "primary_relation": any(
                            (g["operator"] or g["family"] if m == "operators" else g["family"])
                            == t["relation"]
                            and set(g["atoms"]) & gold
                            for g in take
                        ),
                    }
        rows.append(
            {
                "id": uid,
                "setting": t["setting"],
                "condition": t["surround"],
                "gold": sorted(gold),
                "area": sorted(area),
                "total": len(info["patches"]),
                "rank": found,
                "repair": restoration(scene, t, info, gold),
            }
        )
    return rows


def summarize(rows):
    scores = {}
    for k in rows[0]["rank"]:
        metrics = {m: sum(r["rank"][k][m] for r in rows) for m in rows[0]["rank"][k]}
        metrics["precision"] = metrics["tp"] / metrics["selected"]
        metrics["recall"] = metrics["tp"] / (metrics["tp"] + metrics["fn"])
        scores[k] = metrics
    repair = {
        k: {m: sum(r["repair"][k][m] for r in rows) for m in rows[0]["repair"][k] if m != "sha"}
        for k in rows[0]["repair"]
    }
    return {
        "n": len(rows),
        "atoms": sum(r["total"] for r in rows),
        "gold": sum(len(r["gold"]) for r in rows),
        "sentence_atoms": sum(len(r["area"]) for r in rows),
        "selection": scores,
        "repair": repair,
    }


def execute(verify_mode=False):
    check()
    packets_v3, allocations = packets()
    rows = evaluate()
    summary = {
        "all": summarize(rows),
        "mixed": summarize([r for r in rows if r["condition"] != "single"]),
        "v2_prior": prior((0, 0, 12, 0, 0)),
        "v3_prior": prior((1, 3, 4, 3, 1)),
        "max_v3_prompt_bytes": max(size(p["prompt"]) for p in packets_v3.values()),
        "drop_setting": {
            str(i): summarize([r for r in rows if r["setting"] != i and r["condition"] != "single"])
            for i in range(1, 9)
        },
    }
    for name, p in packets_v3.items():
        freeze("verifier/packets/" + name + ".json", p, verify_mode)
    freeze("verifier/assignment.json", allocations, verify_mode)
    freeze("verifier/atom-results.json", rows, verify_mode)
    freeze("verifier/summary.json", summary, verify_mode)
    return summary


if __name__ == "__main__":
    result = execute()
    print(result["v2_prior"], result["v3_prior"])
    print(result["mixed"]["repair"])
    for k, item in result["mixed"]["selection"].items():
        if "operators" not in k:
            print(k, item)
