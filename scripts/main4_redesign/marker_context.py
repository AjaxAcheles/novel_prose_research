"""Level-of-evidence audit for lexical trigger interpretation. No archival strings exported."""

import re
from collections import Counter

from scripts import research_markers as markers
from scripts.main4_redesign import marker_audit as m
from scripts.main4_redesign import style
from scripts.main4_redesign.common import check, data, freeze, require

# Post hoc, human-readable tags, excluded from challenger logic.
TOPICS = {
    "emotion": style.AFFECT,
    "percept": r"see|saw|seeing|heard|hear|look|looked|smell|taste|sound|feel|felt|feeling|eyes|watch|view|stare|gaze",
    "time": r"still|never|time|often|day|week|while|later|early|every|always|before|after|moment|night|years?",
    "action": r"climb\w*|turn\w*|return\w*|walk\w*|feet|move\w*|hand\w*|carr\w*|lift\w*|grasp\w*|grip\w*|coats?|bag|stood|sat|step\w*",
    "place": r"room|floor|wall|home|farm|back|house|sky|street|outside|gate|kitchen|porch|path|road|garden",
    "speech": r"said|spoke|voice|word\w*|mouth|whisper\w*|conversation|phone|asked|say|talk\w*|call\w*",
    "sound": r"voices?|ring\w*|bell\w*|whistle|music|laugh\w*|cry|sound\w*|silent|silence|echo\w*|noise",
    "figurative": r"metaphor|like|as though|as if|image|sea of|wave of|hung|storm of|wash\w*|flood\w*|swell\w*|air of",
    "hedge": r"(?:could|might|would|may|almost|not|never|only|seemed|appeared|thought|uncertain|\w+n['’]t)",
    "idiom": r"(?:couldn['’]t|could not|unable to|hard to|never|can['’]t|could never|tried to) (?:quite |ever |seem to )?shake (?:\w+ ){0,3}feeling",
    "appearance": r"seem\w*|face|forehead|eye\w*|brow\w*|hair|expression|lip\w*",
}
CLASSIFIERS = {k: re.compile(r"\b(?:" + p + r")\b", re.I) for k, p in TOPICS.items()}


def parse_context(before, after, delta):
    f = {}
    oldmarks = list(markers.matches(before, corrected=True))
    revised = list(markers.matches(after, corrected=True))
    old_count = Counter(x[2] for x in oldmarks)
    new_count = Counter(x[2] for x in revised)

    def end(t, b):
        return bool(re.match(r"""^[”’"')]*[.!?]*\s*(?:\n|$)|^[”’"')]*[.!?]""", t[b:]))

    preserved = []
    for a, b, k, _ in revised:
        if k in delta["added"]:
            nearby = style.window(after, a, b)
            cues = sorted(key for key, rx in CLASSIFIERS.items() if rx.search(nearby))
            f.setdefault(k, []).append(
                {
                    "tags": cues,
                    "verbatim_prior": after[a:b].casefold() in before.casefold(),
                    "terminal": end(after, b),
                    "speech_at_marker": style.in_speech(after, a),
                }
            )
        if k in old_count and old_count[k] == new_count[k] == 1 and end(after, b):
            p, q = next((x, y) for x, y, t, _ in oldmarks if t == k)
            if not end(before, q) and before[p:q].casefold() == after[a:b].casefold():
                preserved.append(k)
    return {"sites": f, "possible_prominence": preserved}


def probes():
    labels = {}
    for _, panel, meta, *_ in m.local_rounds():
        for key, info in meta.items():
            a, g = key
            og = panel[a][g]["markers"]
            if og["veto"]:
                labels[info["ref"]] = parse_context(
                    info["source"], info["text"], og["changes"]["corrected"]
                )
    return labels


if __name__ == "__main__":
    tags = probes()
    for i, row in enumerate(data("veto/assignments.json"), 1):
        z = tags[row["id"]]
        print(
            i,
            " ".join(
                k + "(" + ",".join("/".join(t["tags"]) for t in v) + ")"
                for k, v in z["sites"].items()
            ),
            z["possible_prominence"],
        )

# Retrospective annotation only. Never used by the prospectively frozen diagnostic.
# Tags are overlapping *interpretations to check*, not human labels.
POSTHOC = {
    "ordinary_or_literal": {
        "something else",
        "young man",
        "look like",
        "way back",
        "turn back",
        "could find",
        "try keep",
        "pause",
        "gesture",
        "well",
        "make sense",
        "world outside",
        "frown",
        "stumble",
        "huddle",
        "grip",
        "clutch",
        "still",
        "would never",
        "could hear",
        "whisper",
        "rasp",
        "murmur",
    },
    "familiar_physical_construction": {
        "brow furrow",
        "eye fix",
        "fell silent",
        "shake feel",
        "fill air",
    },
    "ambiguous_register_or_image": {
        "falter",
        "steady",
        "fleet",
        "waver",
        "tremble",
        "absently",
        "unsettle",
        "linger",
        "find way",
        "soften",
        "mingle",
        "unyielding",
        "feel different",
        "feel like",
        "gaze",
        "insistent",
    },
}
CONCEPTS = {
    "persistent_feeling": r"(?:shake|rid|lose|escape|brush|dismiss|shed|shrug|ignore|banish|dispel|suppress|stifle).{0,28}(?:feeling|sensation|sense)",
    "fixed_look": r"(?:eyes?|gaze|look).{0,24}(?:fix|lock|fasten|stay|rest|focus|trained|settle|riveted)",
    "spreading_sound": r"(?:echo|rang|fill|resound|float|drift|rise|carry|travel).{0,22}(?:air|room|hall|space)",
    "softening": r"(?:ease|temper|soften|soothe|dull|gentl|quiet|comfort|relief|calm)",
}
BY_KEY = {
    "shake feel": "persistent_feeling",
    "eye fix": "fixed_look",
    "fill air": "spreading_sound",
    "soften": "softening",
}


def explain(row, before, after, mapping):
    tags = set()
    reasons = []
    for k, sites in mapping["sites"].items():
        ks = set()
        for name, words in POSTHOC.items():
            if k in words:
                ks.add(name)
        if any(x["speech_at_marker"] for x in sites):
            ks.add("inside_quote")
        if k in (
            "still",
            "could hear",
            "would never",
            "eye fix",
            "look like",
            "feel different",
            "feel like",
            "gaze",
        ):
            ks.add("perception_time_or_scope")
        if k in ("mingle", "soften", "waver", "find way", "grip", "linger", "fill air") and any(
            "emotion" in x["tags"] for x in sites
        ):
            ks.add("possible_figurative_or_abstract")
        if k == "shake feel" and any("idiom" in s["tags"] for s in sites):
            ks.add("conventional_idiom")
        if k in BY_KEY and re.search(CONCEPTS[BY_KEY[k]], before, re.I):
            ks.add("related_source_language")
        if k in row["prior_repeated_keys"]:
            ks.add("repeated_prior_key")
        if any(x["verbatim_prior"] for x in sites):
            ks.add("verbatim_prior_occurrence")
        tags.update(ks)
        reasons.append(
            {
                "key": k,
                "tags": sorted(ks),
                "multiword_driver": " " in k,
                "removing_added_key_clears": row["single_key_clear"][k],
            }
        )
    require(all(v["tags"] for v in reasons), "Unknown lexical category")
    if "conventional_idiom" in tags:
        tier = "familiar_idiom_requires_context"
    elif "ordinary_or_literal" in tags and not tags & {
        "ambiguous_register_or_image",
        "familiar_physical_construction",
    }:
        tier = "ordinary_expression"
    elif "familiar_physical_construction" in tags:
        tier = "conventional_construction"
    else:
        tier = "mixed_or_underdetermined"
    return {
        "id": row["id"],
        "tier": tier,
        "tags": sorted(tags),
        "drivers": reasons,
        "more_prominent_proxy": mapping["possible_prominence"],
        "features": mapping["sites"],
        "quality_win": row["historical_quality"],
        "gate": row["gate"],
        "action_changed": row["single_row"]["action"] is not None,
        "literary_verdict": None,
    }


def execute(verify=False):
    check()
    address = {r["id"]: r for r in data("veto/assignments.json")}
    records = []
    density = Counter()
    for n, panel, meta, *_ in m.local_rounds():
        for (a, g), info in meta.items():
            row = panel[a][g]
            ma = row["markers"]
            if ma["shorter_review"]:
                density[row["judge"]["gate"]] += 1
            if not ma["veto"]:
                continue
            current = address[info["ref"]]
            labels = parse_context(info["source"], info["text"], ma["changes"]["corrected"])
            records.append(explain(current, info["source"], info["text"], labels))
    require(len(records) == 58, "Missing row")

    def summary(rows):
        return {
            "n": len(rows),
            "tiers": dict(Counter(x["tier"] for x in rows)),
            "overlapping_tags": dict(Counter(k for x in rows for k in x["tags"])),
            "new_terminal_proxy": sum(bool(x["more_prominent_proxy"]) for x in rows),
        }

    out = {
        "all": summary(records),
        "passes": summary([r for r in records if r["gate"] == "passed"]),
        "q": summary([r for r in records if r["quality_win"]]),
        "density_review_only": dict(density),
        "items": records,
    }
    freeze("veto/context.json", out, verify)
    return out
