"""Lossless research segmentation, typed question ranking, and conservative reassembly.

No reader keys or experiment labels enter this module. Positions are half-open
Python Unicode offsets (not grapheme, UTF-16, or byte offsets).
"""

import re
from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass
from difflib import SequenceMatcher
from math import comb

from scripts import prose_relation_audit as legacy
from scripts.main4.common import require, sha

TOKEN = re.compile(r"\w+(?:[’']\w+)*|[^\s\w]")
BREAK = re.compile(r"""(?:[.!?]+["'”’»)]*(?=\s+(?![a-z])|$)|\n[ \t]*\n+)""")
NAME = re.compile(r"\b[A-Z][a-zÀ-ž]{1,30}\b")
STOP_NAMES = set(
    "A An The One At As And His Her She He They It That There On In By To For From When After Before Then With But We Its Now This".split()
)
NEG = re.compile(r"\b(?:no|not|never|neither|without|\w+n['’]t)\b", re.I)
LINK = re.compile(
    r"^\s*[“\"]?(?:he|she|they|it|him|her|his|their|them|its|that|so|because|therefore|then|instead|this|but)\b",
    re.I,
)
QUOTE = re.compile(r"""["“”]""")
QUESTIONS = {
    "actor": "Who performs the action on each side, and on whom?",
    "recipient": "What reaches whom, as distinct from what was offered?",
    "posture": "Which body position is explicit at that moment?",
    "possession": "Who owns or merely holds which object at that time?",
    "aspect": "Is the action intended, begun, ongoing, or complete?",
    "motion": "What path, speed and manner are actually stated?",
    "chronology": "Which event precedes or overlaps which, and when?",
    "cause": "What is given as the cause, rather than just preceding it?",
    "knowledge": "Who says, observes, or believes the claim?",
    "degree": "What quantity, polarity or extent applies to which action?",
    "frequency": "How often, and to which act does the quantifier apply?",
    "uncertainty": "Which possibilities remain open, and to whom?",
    "general": "Which claim, if any, is missing or newly asserted?",
}
METHODS = ("largest", "raw", "dedup", "operators")
RANDOM = ("uniform", "size_matched")


@dataclass(frozen=True)
class Patch:
    old: tuple
    new: tuple


def cut(text, span):
    return text[slice(*span)]


def overlap(x, y):
    return max(x[0], y[0]) < min(x[1], y[1])


def atoms(a, b):
    """Align nonspace tokens then preserve *every* raw inter-token difference."""
    require(a.strip() and b.strip() and max(len(a), len(b)) <= 35000, "Invalid passage")
    if a == b:
        return []
    x, y = (list(TOKEN.finditer(t)) for t in (a, b))
    require(max(len(x), len(y)) <= 4500, "Alignment cap")
    matcher = SequenceMatcher(None, [m[0] for m in x], [m[0] for m in y], autojunk=False)
    out = []
    i = j = 0
    for p, q, n in matcher.get_matching_blocks():
        for t in range(n or 1):
            left = x[p + t].start() if n else len(a)
            r = y[q + t].start() if n else len(b)
            if a[i:left] != b[j:r]:
                # Shared separators are left in place. Never trim inside a word.
                while i < left and j < r and a[i].isspace() and a[i] == b[j]:
                    i += 1
                    j += 1
                while left > i and r > j and a[left - 1].isspace() and a[left - 1] == b[r - 1]:
                    left -= 1
                    r -= 1
                out.append(Patch((i, left), (j, r)))
            if n:
                i = x[p + t].end()
                j = y[q + t].end()
    return out


def sentence_ends(text):
    ends = []
    for m in BREAK.finditer(text):
        if m[0] == "." and re.search(
            r"\b(?:Mr|Ms|Mrs|St|Dr|[A-Z])\.$", text[max(0, m.end() - 5) : m.end()]
        ):
            continue
        ends.append(m.end())
    return [0, *sorted(set(ends + [len(text)]))]


def sentence_ids(text, ends, span):
    lo, hi = span
    while lo < hi and text[lo].isspace():
        lo += 1
    while hi > lo and text[hi - 1].isspace():
        hi -= 1
    a = min(len(ends) - 2, bisect_right(ends, lo) - 1)
    b = min(len(ends) - 2, bisect_right(ends, max(lo, hi - 1)) - 1)
    if lo == hi and (
        lo == ends[a] or not text[ends[a] : lo].strip() or not text[hi : ends[a + 1]].strip()
    ):
        return []
    return list(range(a, b + 1))


def names(s):
    return [n for n in NAME.findall(s) if n not in STOP_NAMES]


def relation_delta(old, new):
    """A pre-specified stress probe. These observations don't establish drift."""

    def signature(t, p):
        values = []
        for m in p.finditer(t):
            neighbor = legacy.WORD.search(t, m.end())
            values.append((m[0].casefold(), neighbor[0].casefold() if neighbor else ""))
        return values

    for family, pattern in (
        ("degree", NEG),
        ("uncertainty", legacy.PAT["uncertainty"]),
        ("aspect", legacy.PAT["aspect"]),
        ("knowledge", legacy.PAT["knowledge"]),
    ):
        if signature(old, pattern) != signature(new, pattern):
            return family

    def owners(t):
        return [
            (m[0].casefold(), t[m.end() :].strip().split()[:1])
            for m in legacy.PAT["possession"].finditer(t)
        ]

    if owners(old) != owners(new):
        return "possession"
    if names(old) != names(new):
        return "actor"
    if signature(old, legacy.PAT["chronology"]) != signature(new, legacy.PAT["chronology"]):
        return "chronology"
    return None


def movement(a, b):
    """Exact sentences displaced in the sequence, not a claim of semantic equivalence."""

    def collect(s):
        out = defaultdict(list)
        edges = sentence_ends(s)
        for lo, hi in zip(edges, edges[1:]):
            val = s[lo:hi].strip()
            if val:
                start = s.index(val, lo, hi)
                out[val].append((start, start + len(val)))
        return out

    x, y = collect(a), collect(b)
    shared = [k for k in x if k in y]
    moved = []
    for k in shared:
        if len(x[k]) != 1 or len(y[k]) != 1:
            if x[k] != y[k]:
                moved.append({"old": x[k], "new": y[k], "status": "ambiguous_duplicate"})
            continue
        flips = any(
            len(x[h]) == len(y[h]) == 1 and ((x[h][0] < x[k][0]) != (y[h][0] < y[k][0]))
            for h in shared
        )
        if flips:
            moved.append({"old": x[k], "new": y[k], "status": "relocated_check_order_and_scope"})
    return moved


def groups(a, b, patches):
    owner = list(range(len(patches)))
    edges = []

    def root(i):
        while i != owner[i]:
            owner[i] = owner[owner[i]]
            i = owner[i]
        return i

    def link(i, j, reason):
        u, v = root(i), root(j)
        if u != v:
            owner[max(u, v)] = min(u, v)
            edges.append([i, j, reason])

    # A split/merge can couple atoms sharing a sentence on either side.
    for text, which in ((a, "old"), (b, "new")):
        ends = sentence_ends(text)
        index = {}
        for i, p in enumerate(patches):
            span = getattr(p, which)
            for sid in sentence_ids(text, ends, span):
                if sid in index:
                    link(i, index[sid], "same_sentence_" + which)
                index[sid] = i
        for sid, i in index.items():
            if sid + 1 not in index:
                continue
            j = index[sid + 1]
            left = text[ends[sid] : ends[sid + 1]]
            right = text[ends[sid + 1] : ends[sid + 2]]

            def changed(k):
                return cut(a, patches[k].old) + " " + cut(b, patches[k].new)

            if (
                QUOTE.search(left)
                and (QUOTE.search(right) or LINK.match(right))
                or QUOTE.search(changed(i) + changed(j))
            ):
                link(i, j, "speech_turn")
            elif LINK.match(right) and (
                names(changed(i))
                or NEG.search(changed(i))
                or legacy.PAT["aspect"].search(changed(i))
                or legacy.PAT["recipient"].search(changed(i))
            ):
                link(i, j, "possible_antecedent")

    # Isolated deletion/insertion of the same material is one decision,
    # including negation, names and exact n-grams even across paragraphs.
    def signals(s):
        ws = [m[0].casefold() for m in legacy.tokens(s)]
        return (
            {("pair", u, v) for u, v in zip(ws, ws[1:])}
            | {("name", v) for v in names(s)}
            | {("negative", m[0].casefold()) for m in NEG.finditer(s)}
        )

    removed, added = defaultdict(list), defaultdict(list)
    for i, p in enumerate(patches):
        left, r = signals(cut(a, p.old)), signals(cut(b, p.new))
        for t in left - r:
            removed[t].append(i)
        for t in r - left:
            added[t].append(i)
    for k in sorted(removed.keys() & added.keys()):
        nodes = removed[k] + added[k]
        for i in nodes[1:]:
            link(nodes[0], i, "possibly_moved_" + k[0])

    # A matching token can itself have moved. Inspect the bindings of
    # *unchanged* negatives on both sides as well as changed tokens.
    def scopes(text):
        ends = sentence_ends(text)
        for m in NEG.finditer(text):
            sid = bisect_right(ends, m.start()) - 1
            bound = legacy.WORD.search(text, m.end(), ends[sid + 1])
            yield (ends[sid], ends[sid + 1]), (sid, bound[0].casefold() if bound else None)

    for (prior, old), (current, new) in zip(scopes(a), scopes(b)):
        if old != new:
            touched = [
                i
                for i, p in enumerate(patches)
                if overlap(p.old, prior)
                or overlap(p.new, current)
                or (prior[0] <= p.old[0] <= prior[1] and p.old[0] == p.old[1])
                or (current[0] <= p.new[0] <= current[1] and p.new[0] == p.new[1])
            ]
            for i in touched[1:]:
                link(touched[0], i, "possible_negative_reattachment")
    moves = movement(a, b)
    for record in moves:
        touched = [
            i
            for i, p in enumerate(patches)
            if any(overlap(p.old, k) for k in record["old"])
            or any(overlap(p.new, k) for k in record["new"])
        ]
        for i in touched[1:]:
            link(touched[0], i, "sentence_moved")
    data = defaultdict(list)
    for i in range(len(owner)):
        data[root(i)].append(i)
    return list(data.values()), edges, moves


def interrogate(a, b, patches, ids, alerts):
    """Rank using only public input features and the prior frozen detector."""
    before = " ".join(cut(a, patches[i].old) for i in ids)
    after = " ".join(cut(b, patches[i].new) for i in ids)
    linked = [
        z
        for z in alerts
        if any(
            overlap(z["source"], patches[i].old) or overlap(z["revision"], patches[i].new)
            for i in ids
        )
    ]
    distinct = {(tuple(t["source"]), tuple(t["revision"]), t["family"]) for t in linked}
    counts = Counter(k for _, _, k in distinct)
    best = min(counts, key=lambda k: (-counts[k], k)) if counts else "general"
    size = sum(
        max(
            1,
            len(legacy.tokens(cut(a, patches[i].old))),
            len(legacy.tokens(cut(b, patches[i].new))),
        )
        for i in ids
    )
    op = relation_delta(before, after)
    return {
        "atoms": ids,
        "size": size,
        "raw": len(linked),
        "dedup": len({(u, v) for u, v, k in distinct}),
        "families": sorted(counts),
        "family": best,
        "question": QUESTIONS[best],
        "operator": op,
        "operator_question": QUESTIONS[op or best],
    }


def plan(a, b, alerts=None):
    patches = atoms(a, b)
    gs, edges, moves = groups(a, b, patches)
    if alerts is None:
        alerts = legacy.inspect(a, b)["typed"]["alerts"]
    records = [interrogate(a, b, patches, ids, alerts) for ids in gs]
    for k, g in enumerate(records):
        g["id"] = k
    result = {
        "bindings": [sha(a), sha(b)],
        "groups": records,
        "patches": [[list(p.old), list(p.new)] for p in patches],
        "edges": edges,
        "moves": moves,
    }
    require(assemble(a, b, result, [])["text"] == a, "Source mismatch")
    require(assemble(a, b, result, range(len(gs)))["text"] == b, "Revision mismatch")
    return result


def risks(text):
    return Counter(
        {
            "quotes": abs(text.count("“") - text.count("”")) + text.count('"') % 2,
            "parens": abs(text.count("(") - text.count(")")),
            "join": len(
                re.findall(
                    r"\s+[,;:!?]|[,;:!?][^\s”’\"')]|[.!?][A-Z]|\w[ \t]{2,}\w|[.?!]\s+[a-z]", text
                )
            ),
            "fragment": int(
                bool(
                    re.search(
                        r"(?:[,;:(“]|\b(?:and|but|because|although|to|the|a|an|would|if))\s*$",
                        text,
                        re.I,
                    )
                )
            )
            if text
            else 1,
        }
    )


def assemble(a, b, info, retain, *, unresolved=()):
    """Render exact patches and validate both seams. This is a mechanical check."""
    require([sha(a), sha(b)] == info["bindings"], "Stale proposal")
    selected = set(retain)
    all_ids = set(range(len(info["groups"])))
    require(selected <= all_ids, "Bad group ID")
    chosen = {i for k in selected for i in info["groups"][k]["atoms"]}
    auto_disallow = bool(set(unresolved) & selected)
    chunks = []
    seams = []
    x = y = pos = 0
    for i, (s, t) in enumerate(info["patches"]):
        require(
            x <= s[0] <= s[1] <= len(a)
            and y <= t[0] <= t[1] <= len(b)
            and a[x : s[0]] == b[y : t[0]],
            "Patch continuity",
        )
        lead = a[x : s[0]]
        body = cut(b, t) if i in chosen else cut(a, s)
        chunks.extend([lead, body])
        pos += len(lead)
        seams.append([pos, pos + len(body), i in chosen])
        pos += len(body)
        x, y = s[1], t[1]
    require(a[x:] == b[y:], "Unaligned tail")
    result = "".join([*chunks, a[x:]])
    # Each boundary must exist in one of the texts exactly. Global surface
    # checks catch crossed quote/bracket endpoints in mixed combinations.
    broken = []
    for i, (lo, hi, take) in enumerate(seams):
        expected = b if take else a
        start, end = info["patches"][i][int(take)]
        for label, where, target in (("left", lo, start), ("right", hi, end)):
            if result[max(0, where - 1) : where + 1] != expected[max(0, target - 1) : target + 1]:
                broken.append([i, label])
    mixed = bool(selected and selected != all_ids)
    bad = not result.strip() or (mixed and (broken or risks(result) - risks(a)))
    status = "unresolved" if auto_disallow else "broken" if bad else "assembled"
    return {
        "text": a if bad or auto_disallow else result,
        "status": status,
        "bad_seams": broken,
        "checked_seams": 2 * len(seams),
        "retained": sorted(selected) if status == "assembled" else [],
    }


def order(group, method):
    size = (group["size"], -group["id"])
    dedup = (group["dedup"], len(group["families"]), *size)
    return {
        "largest": size,
        "raw": (group["raw"], *size),
        "dedup": dedup,
        "operators": (int(bool(group["operator"])), *dedup),
    }[method]


def select(info, method, k):
    require(type(k) is int and k >= 0, "Invalid budget")
    return sorted(info["groups"], key=lambda g: order(g, method), reverse=True)[:k]


def random_hit(info, method, k, hits):
    """Exact probability for at least one hit, no replacement, fixed bin counts."""
    require(method in RANDOM, "Unknown baseline")

    def category(g):
        return sum(g["size"] >= t for t in (3, 6, 12)) if method == "size_matched" else 0

    bins = Counter(category(g) for g in info["groups"])
    good = Counter(category(g) for g in info["groups"] if g["id"] in hits)
    picked = Counter(category(g) for g in select(info, "dedup", k))
    miss = 1.0
    for kind, n in bins.items():
        miss *= comb(n - good[kind], picked[kind]) / comb(n, picked[kind])
    return 1.0 - miss
