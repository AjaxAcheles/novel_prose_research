"""Local development-only audit. Return counts, marker keys and addresses, never archived prose."""

import json
import re
from collections import Counter, defaultdict
from copy import deepcopy

from scripts import research_branches as branches
from scripts import research_markers as markers
from scripts import research_rd4 as rd4
from scripts import research_watch as watch
from scripts.main4 import editorial
from scripts.main4_redesign import style
from scripts.main4_redesign.common import (
    check,
    controls,
    encode,
    freeze,
    old,
    require,
    sha,
)
from scripts.prose_reader_study import ARCHIVE, AREA, archive_rows
from scripts.research_cases import digest, local

ROOT = local(AREA, ARCHIVE)
EIGHT = {
    "well",
    "could hear",
    "could see",
    "sound like",
    "first time",
    "long time",
    "tighten",
    "creep",
}
CONDITIONS = ("multi_off", "count_off", "both_off", "eight_off", "eight_lexicon_off", "shadow")
OBJECT_WORDS = re.compile(
    r"\b(?:shirt|floor|finger|voice|hand|door|rope|water|wind|air|sound|eyes?|lips?|bag|wood|night|morning|clock|wall|desk|body|face|back|ear|arms?|shoulder|room|step|foot|feet|breath|window|cattle|rain|music|phone)\b",
    re.I,
)


def read(path, *, flat=False):
    data = json.loads(local(ROOT, path).read_bytes())
    supplied = data.pop("receipt")
    body = data if flat else data["content"]
    require(supplied == digest(body), "Historical receipt mismatch")
    return body


def local_rounds():
    groups, _ = archive_rows(ROOT)
    sources = {}
    byround = defaultdict(list)
    for g, rows in groups.items():
        for r in rows:
            byround[r["n"]].append(r)
    for n, rs in sorted(byround.items()):
        path = f"campaigns/sprint-{n:06}"
        rd = path + "/round-000001"
        w = json.loads(local(ROOT, path + "/loop.json").read_bytes())["contract"]["watch"]
        state = w["initial"]
        snap = read(rd + "/snapshot.json")
        report = read(rd + "/report.json", flat=True)
        review = read(f"reviews/{n:06}.json")
        require(
            snap["parent"] == digest(state) == report["parent"]
            and not report["confirmation"]
            and review["sequence"] == n,
            "Historical panel mismatch",
        )
        arms = snap["arms"].copy()
        if "composed" in report["recipe_digests"]:
            arms["composed"] = read(rd + "/composition.json")
        require(
            {a: digest(s) for a, s in arms.items()} == report["recipe_digests"], "Wrong arm recipe"
        )
        panel = {a: {} for a in arms}
        meta = {}
        reviewed = {x["receipt"]: x for x in review["rows"]}
        require(len(reviewed) == len(rs), "Different review size")
        for r in rs:
            g, a = r["task"], r["arm"]
            record = read(r["receipt"], flat=True)
            x = reviewed[r["receipt"]]
            require(
                record["recipe"] == digest(arms[a])
                and record["task"] == g
                and x["arm"] == a
                and x["task"] == g
                and x["markers"] == record["markers"]["changes"]["corrected"]
                and x["veto"] == record["markers"]["veto"]
                and x["eligible"] == rd4.qualifies(record),
                "Unverified historical marker record",
            )
            h = w["inputs"][w["tasks"].index(g)]
            if g not in sources:
                valid = {
                    u["text"]
                    for u in groups[g]
                    if u["edit"] == 0 and digest({"ai_draft": u["text"]}) == h
                }
                require(len(valid) == 1, "Unregistered development original")
                sources[g] = valid.pop()
            require(digest({"ai_draft": sources[g]}) == h, "Old source projection drift")
            panel[a][g] = record
            meta[a, g] = {
                "ref": sha(r["receipt"])[:15],
                "path": r["receipt"],
                "phase": w["phase"],
                "source": sources[g],
                "text": r["text"],
            }
        # Match the actual task iteration order before comparing floating point sums.
        panel = {a: {g: rows[g] for g in w["tasks"]} for a, rows in panel.items()}
        history = [
            {k: v for k, v in item.items() if k != "retirement"} for item in report["history"]
        ]
        yield n, panel, meta, state, arms, snap["plan"], history, report


def outcome(panel, state, arms, plan, history):
    # This pure comparison never evaluates any archived selector, editor or policy program.
    projected = watch.selection(panel)
    updated, action, reason, comparison = branches.advance(
        state, arms, projected, plan, deepcopy(history), False
    )
    return updated, action, reason, comparison


def decision_delta(original, current):
    a, act, why, summary = original
    b, new, reason, changed = current
    return {
        "action": new if new != act else None,
        "reason": reason if reason != why else None,
        "active_changed": a["active"] != b["active"],
        "pending_changed": a["pending"] != b["pending"],
        "retirement_changed": any(
            a.get(k, []) != b.get(k, []) for k in ("retired", "retired_harm", "retired_untested")
        ),
        "harm_changed": sum(summary[k]["harm"] != changed[k]["harm"] for k in summary),
        "research_decisions_changed": sum(
            summary[k]["research"] != changed[k]["research"] for k in summary
        ),
        "comparisons_changed": sum(summary[k] != changed[k] for k in summary),
    }


def reasons(change, omit=frozenset(), both_sides=False):
    added = change["added"]
    remaining = [k for k in added if k not in omit]
    delta = change["count"] - sum(added.get(k, 0) for k in omit)
    if both_sides:
        delta += sum(change["removed"].get(k, 0) for k in omit)
    return (["new_cliche"] if any(" " in k for k in remaining) else []) + (
        ["marker_count"] if delta > 0 else []
    )


def modified(row, variant, high=False):
    before = row["markers"]["veto"]
    change = row["markers"]["changes"]["corrected"]
    if variant == "multi_off":
        return [r for r in before if r != "new_cliche"]
    if variant == "count_off":
        return [r for r in before if r != "marker_count"]
    if variant == "both_off":
        return []
    if variant == "eight_off":
        return reasons(change, EIGHT)
    if variant == "eight_lexicon_off":
        return reasons(change, EIGHT, True)
    if variant == "shadow":
        return ["stock_candidate"] if high else []
    raise ValueError("Unknown ablation")


def changes(panel, replace):
    result = {arm: group.copy() for arm, group in panel.items()}
    for (a, g), reasons_left in replace.items():
        row = panel[a][g]
        result[a][g] = row | {"markers": row["markers"] | {"veto": reasons_left}}
    return result


def context_features(draft, text, change):
    groups = defaultdict(list)
    for a, b, k, _ in markers.matches(text, corrected=True):
        if k not in change["added"]:
            continue
        s = text[a:b]
        near = style.window(text, a, b)
        flags = {
            "speech": style.in_speech(text, a),
            "affect_context": bool(re.search(r"\b" + style.AFFECT + r"\b", near, re.I)),
            "body_or_setting": bool(OBJECT_WORDS.search(near)),
            "voice_cue": bool(style.VOICE.search(near)),
            "near_punctuation": bool(re.search(r'[.,;:!?“”"\n]', s)),
            "prior_verbatim": s.casefold() in draft.casefold(),
            "extra_words": max(0, len(s.split()) - len(k.split())),
        }
        groups[k].append({"offset": [a, b], **flags})
    require(set(groups) == set(change["added"]), "Missing occurrence")
    return dict(groups)


def markers_info(draft, text, obj):
    x = markers.compare(draft, text)
    require(x == obj, "Corrected marker replay changed")
    change = x["changes"]["corrected"]
    require(reasons(change) == x["veto"], "Veto disagreement")
    prior = x["before"]["corrected"]["phrases"]
    shadow = style.inspect(draft, text)
    return {
        "added": change["added"],
        "removed": change["removed"],
        "net": change["count"],
        "density": change["density"],
        "prior_repeated_keys": [k for k in change["added"] if k in prior],
        "veto": x["veto"],
        "shorter_review": x["shorter_review"],
        "occurrences": context_features(draft, text, change),
        "shadow": shadow,
        "single_key_clear": {k: not reasons(change, {k}) for k in change["added"]},
    }


def history():
    audited = []
    rounds = []
    alln = 0
    for n, panel, meta, state, arms, plan, hist, record in local_rounds():
        alln += len(meta)
        baseline = outcome(panel, state, arms, plan, hist)
        require(
            baseline == (record["next"], record["action"], record["reason"], record["comparison"]),
            f"Historical checkpoint {n} differed",
        )
        items = {}
        high = {}
        for key, info in meta.items():
            a, g = key
            r = panel[a][g]
            high[key] = style.inspect(info["source"], info["text"])["high"]
            if not r["markers"]["veto"]:
                continue
            x = markers_info(info["source"], info["text"], r["markers"])
            gates = r["judge"]
            without = changes(panel, {key: []})
            both = outcome(without, state, arms, plan, hist)
            x.update(
                id=info["ref"],
                round=n,
                arm=a,
                group=g[-12:],
                recipe=r["recipe"][:14],
                output=sha(info["text"])[:18],
                phase=info["phase"],
                gate=gates["gate"],
                historical_quality=bool(r["quality"].get("win")),
                quality_eligible=bool(r["quality"].get("eligible")),
                craft=gates["comparisons"].get("draft", {}).get("material_win"),
                numerical_without_veto=rd4.qualifies(without[a][g]),
                single_row=decision_delta(baseline, both),
            )
            x["reasons_if"] = {v: modified(r, v, high[key]) for v in CONDITIONS}
            items[key] = x
            audited.append(x)
        diags = {}
        for v in CONDITIONS:
            changed = {k: modified(panel[k[0]][k[1]], v, high[k]) for k in meta}
            test = changes(panel, changed)
            compared = outcome(test, state, arms, plan, hist)
            diags[v] = decision_delta(baseline, compared) | {
                "released": sum(not changed[k] for k in items),
                "new_flags": sum(bool(changed[k]) for k in meta if k not in items),
                "joint": sum(rd4.qualifies(r) for rows in test.values() for r in rows.values()),
            }
        rounds.append(
            {
                "round": n,
                "assignments": len(meta),
                "action": baseline[1],
                "reason": baseline[2],
                "vetoed": len(items),
                "baseline_joint": sum(
                    rd4.qualifies(r) for group in panel.values() for r in group.values()
                ),
                "interventions": diags,
            }
        )
    require(alln == 388 and len(audited) == 58, "Population changed")
    return rounds, sorted(audited, key=lambda r: (r["round"], r["arm"], r["group"]))


def aggregate(rounds, items):
    def stats(rows):
        return {
            "n": len(rows),
            "groups": len({x["group"] for x in rows}),
            "recipes": len({x["recipe"] for x in rows}),
            "distinct_texts": len({x["output"] for x in rows}),
            "gates": dict(Counter(r["gate"] for r in rows)),
            "reasons": dict(Counter("+".join(r["veto"]) for r in rows)),
            "eligible_except_veto": sum(r["numerical_without_veto"] for r in rows),
            "single_row_retirements": sum(r["single_row"]["retirement_changed"] for r in rows),
            "single_row_actions": sum(r["single_row"]["action"] is not None for r in rows),
            "single_row_reasons": sum(r["single_row"]["reason"] is not None for r in rows),
            "suppressed_eligibility": sum(r["quality_eligible"] for r in rows),
            "overlap_eight": sum(bool(EIGHT & set(x["added"])) for x in rows),
            "high_stock": sum(r["shadow"]["high"] for r in rows),
            "released": {v: sum(not r["reasons_if"][v] for r in rows) for v in CONDITIONS},
        }

    ablations = {}
    for v in CONDITIONS:
        changes = [r["interventions"][v] for r in rounds]
        ablations[v] = {
            k: sum(z[k] for z in changes) for k in changes[0] if k not in ("action", "reason")
        }
        for k in (
            "action",
            "reason",
            "active_changed",
            "retirement_changed",
            "harm_changed",
            "research_decisions_changed",
        ):
            ablations[v][k + "_rounds"] = [r["round"] for r in rounds if r["interventions"][v][k]]
    return {
        "all": stats(items),
        "passed": stats([r for r in items if r["gate"] == "passed"]),
        "quality_wins": stats([r for r in items if r["historical_quality"]]),
        "joint": sum(r["baseline_joint"] for r in rounds),
        "baseline_reproduced": len(rounds),
        "ablations": ablations,
    }


def illustrations():
    original = old("illustrations/compatibility.json")
    records = []
    for sid, sc, compact, broad, _ in controls():
        for variant, text in (
            ("simple", editorial.simple(sid, sc["draft"])),
            ("compact", compact),
            ("full", broad),
        ):
            r = next(z for z in original if (z["source"], z["variant"]) == (sid, variant))
            base = markers.compare(sc["draft"], text)
            x = markers_info(sc["draft"], text, base)
            require(
                x["added"] == r["added"]
                and x["density"] == r["density_delta"]
                and x["veto"] == r["veto"]
                and x["net"] == r["final_count"] - r["raw_count"],
                "Different compatibility record",
            )
            records.append({"sid": sid, "variant": variant, "typed_alerts": r["typed_alerts"], **x})
    return records


def execute(verify=False):
    check()
    rounds, rows = history()
    result = aggregate(rounds, rows)
    for name, table in [
        ("rounds", rounds),
        ("assignments", rows),
        ("summary", result),
        ("illustrations", illustrations()),
    ]:
        freeze("veto/" + name + ".json", table, verify)
    return result


if __name__ == "__main__":
    print(encode(execute()))
