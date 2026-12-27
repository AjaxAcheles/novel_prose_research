"""Automatic, tentative subtype nomination from a pair of texts, without a hidden key."""

import re
from collections import Counter, defaultdict

from scripts import prose_relation_audit as shadow
from scripts.main4 import alignment as al
from scripts.main4_redesign.common import require, sha
from scripts.research_cases import digest

# Neutral names correspond to the existing relation inventory. These are
# hypotheses about *operator differences*, not event-level entailment.
GROUPS = {
    "aspect": {
        "attempt": r"tried|attempted|sought|made an attempt",
        "onset": r"began|started|begun|starting|begins",
        "plan": r"intended|planned|meant|about to|hoped|intends",
        "end": r"completed|finished|managed|succeeded",
    },
    "degree": {"negative": r"not|no|neither|never|nobody|nothing|without|\w+n['’]t"},
    "frequency": {
        "all": r"each|every|everyone|always|invariably|all",
        "some": r"often|sometimes|most|usually|occasionally|nearly every",
    },
    "knowledge": {
        "report": r"said|says|claimed|according to|reported|insisted",
        "belief": r"believed|thought|suspected|supposed",
    },
    "posture": {
        "sitting": r"sat|seated|sitting",
        "standing": r"stood|standing|upright",
        "kneeling": r"knelt|kneeling",
        "lying": r"lying|prone",
    },
    "uncertainty": {
        "possible": r"might|could|may|perhaps|possibly|possible|maybe|uncertain|whether|seemed|appeared",
        "certain": r"certainly|certain|definitely|undoubtedly|surely",
    },
}
PATTERNS = {
    kind: re.compile(
        r"\b(?:" + "|".join(f"(?P<{name}>{pattern})" for name, pattern in groups.items()) + r")\b",
        re.I,
    )
    for kind, groups in GROUPS.items()
}
FAMILIES = tuple(sorted(PATTERNS))


def features(text):
    return {
        kind: [(m.lastgroup, m.start(), m.end()) for m in r.finditer(text)]
        for kind, r in PATTERNS.items()
    }


def observation(original, proposal):
    """Public evidence object contains no words. The caller attaches an outcome later."""
    left, right = features(original), features(proposal)
    patches = al.atoms(original, proposal)
    changes = {}
    counts = []
    for name in FAMILIES:
        a, b = left[name], right[name]
        counts.extend((lo, name) for cat, lo, hi in a)
        x, y = Counter(z[0] for z in a), Counter(z[0] for z in b)
        if x != y:
            changes[name] = {
                "removed": dict(x - y),
                "added": dict(y - x),
                "left_offsets": [r[1:] for r in a],
                "right_offsets": [r[1:] for r in b],
            }
    # An existing ambiguity is a competing hypothesis, never a compulsory match.
    plausible = [k for k, v in changes.items() if v["removed"]]
    subtype = plausible[0] if len(plausible) == 1 and len(changes) == 1 else None
    first = min(counts)[1] if counts else None
    old = shadow.inspect(original, proposal)["typed"]["alerts"]
    freq = Counter(x["family"] for x in old)
    warning = min(freq, key=lambda n: (-freq[n], n)) if freq else None
    seen = {
        "source": sha(original),
        "candidate": sha(proposal),
        "offsets": [[list(p.old), list(p.new)] for p in patches],
        "source_cue": first,
        "operator_deltas": changes,
        "warning_families": dict(freq),
    }
    return {
        "observed": seen,
        "evidence_id": digest(seen),
        "inferred": subtype,
        "uncertain": len(changes) > 1,
        "baselines": {"coarse": None, "source": first, "legacy": warning},
    }


def infer(records, retired=()):
    """Prioritize recurrence minus triggers on paired benign changes, not raw volume."""
    counts = defaultdict(lambda: defaultdict(set))
    for r in records:
        require(r["evidence_id"] == digest(r["observed"]), "Changed observed features")
        label = r["inferred"]
        if label in FAMILIES and label not in retired:
            counts[label][r["status"]].add(r["group"])
    scores = {
        k: {
            "distinct_failures": len(v["failure"]),
            "benign": len(v["benign"]),
            "ambiguous": len(v["unknown"]),
            "score": len(v["failure"]) - len(v["benign"]),
        }
        for k, v in sorted(counts.items())
    }
    eligible = [k for k, n in scores.items() if n["distinct_failures"] >= 2 and n["score"] > 0]
    winner = (
        min(eligible, key=lambda k: (-scores[k]["score"], -scores[k]["distinct_failures"], k))
        if eligible
        else None
    )
    return winner, scores
