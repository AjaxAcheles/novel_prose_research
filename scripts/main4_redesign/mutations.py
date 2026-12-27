"""Derive and replay a word-free probe from a residual failure. No live rule."""

import re
from collections import Counter

from scripts.main4_redesign.common import encode, require, sha
from scripts.main4_redesign.discover import observation

WORD = re.compile(r"\b[^\W_]+(?:['’][^\W_]+)*\b")


def signature(source, revision):
    a, b = ([t[0].casefold() for t in WORD.finditer(s)] for s in (source, revision))
    if (
        a.count("and") != 1
        or b.count("and") != 1
        or a.index("and") != b.index("and")
        or Counter(a) != Counter(b)
    ):
        return None
    pivot = a.index("and")
    changed = [i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y]
    if len(changed) != 2 or not changed[0] < pivot < changed[1]:
        return None
    left, right = changed
    if any(a.count(a[i]) > 1 for i in (left, right)):
        return None
    if not all(a[i] == b[j] for i, j in ((left, right), (right, left))):
        return None
    return {
        "version": 1,
        "op": "transpose",
        "anchor": "coordination",
        "left": left - pivot,
        "right": right - pivot,
        "left_remainder": pivot - left - 1,
        "right_remainder": len(a) - right - 1,
    }


def mutate(s, record):
    m = list(WORD.finditer(s))
    anchors = [i for i, t in enumerate(m) if t[0].casefold() == "and"]
    if not record or len(anchors) != 1:
        return None
    pivot = anchors[0]
    left = pivot + record["left"]
    right = pivot + record["right"]
    if not 0 < left < pivot < right < len(m) or len(m) - right - 1 != record["right_remainder"]:
        return None
    x, y = m[left], m[right]
    changed = s[: x.start()] + y[0] + s[x.end() : y.start()] + x[0] + s[y.end() :]
    if signature(s, changed) != record:
        return None
    other = (
        s[: x.start()]
        + s[y.start() : m[-1].end()]
        + " and "
        + s[x.start() : m[pivot - 1].end()]
        + s[m[-1].end() :]
    )
    if len({s, changed, other}) != 3:
        return None
    return changed, other


def evidence(cycle):
    posts = cycle["generated_panel"]
    decisions = cycle["downstream"]["retrieved"]["records"]
    failures = [
        (v, d)
        for v, d in zip(posts, decisions, strict=True)
        if d["phase"] == "exception" and d["harm"]
    ]
    require(len(failures) == 1, "Wrong residual failure")
    v, d = failures[0]
    observed = signature(v["source"][0], v["revision"][0])
    require(observed is not None, "No inferred transform")
    return {"observation": sha(encode(d)), "trigger": cycle["choice"], "operator": observed}


def compare(original, proposal, code):
    a, b = ([t.casefold() for t in WORD.findall(s)] for s in (original, proposal))
    return {
        "unmodified_single": observation(original, proposal)["inferred"] == code["trigger"],
        "any_permutation": a != b and Counter(a) == Counter(b),
        "inferred_exchange": signature(original, proposal) == code["operator"],
    }


def evaluate(panel, code):
    observed = []
    for i, (source, proposal, label) in enumerate(panel):
        flags = compare(source, proposal, code)
        observed.append(
            {"id": i, "source": source, "revision": proposal, "label": label, "flags": flags}
        )

    def measure(policy):
        return {
            "known_prevented": sum(z["label"] == "harm" and z["flags"][policy] for z in observed),
            "known_allowed": sum(z["label"] == "harm" and not z["flags"][policy] for z in observed),
            "safe_kept": sum(z["label"] == "safe" and not z["flags"][policy] for z in observed),
            "unneeded_rollback": sum(z["label"] == "safe" and z["flags"][policy] for z in observed),
            "ambiguous_without_flag": sum(
                z["label"] == "ambiguous" and not z["flags"][policy] for z in observed
            ),
        }

    return {"rows": observed, "results": {k: measure(k) for k in observed[0]["flags"]}}
