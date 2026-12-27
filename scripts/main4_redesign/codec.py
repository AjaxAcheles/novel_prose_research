"""Lossless controlled reconstruction. A wire encoder, not a claim of writing."""

import json
import re
import unicodedata
from dataclasses import dataclass

import numpy as np

from scripts.main4_redesign.common import encode, require, sha, size

MAX = 4095
INF = 100_000_000
BUDGETS = (1, 3, 6, 12, 24)
SHAPES = ("attached", "separate", "clause", "sentence")


def lexical(ch):
    return unicodedata.category(ch)[0] in "LNM"


def scan(s):
    i = 0
    while i < len(s):
        start = i
        if s[i].isspace():
            while i < len(s) and s[i].isspace():
                i += 1
        elif lexical(s[i]):
            while i < len(s):
                if lexical(s[i]):
                    i += 1
                elif s[i] in "’'" and i + 1 < len(s) and lexical(s[i + 1]):
                    i += 1
                else:
                    break
        else:
            i += 1
        yield s[start:i]


def units(text, mode="attached"):
    require(mode in SHAPES, "Unknown segmentation")
    buf = ""
    out = []
    if mode == "separate":
        return list(scan(text))
    if mode in ("sentence", "clause"):
        pattern = r"""[.!?]+["”’')\]]*(?=\s|$)|(?=\n\s*\n)"""
        if mode == "clause":
            pattern = r"""[,;:—]+|""" + pattern
        start = 0
        for m in re.finditer(pattern, text):
            if m.end() > start and text[start : m.end()].strip():
                out.append(text[start : m.end()])
                start = m.end()
        if text[start:]:
            out.append(text[start:])
    else:
        for token in scan(text):
            if token.isspace():
                buf += token
            else:
                out.append(buf + token)
                buf = ""
        if buf:
            out.append(buf)
    require("".join(out) == text and all(out), "Lossy segmentation")
    return out


@dataclass(frozen=True)
class Change:
    start: int
    count: int
    text: str


def serialize(changes):
    for c in changes:
        require(
            type(c.start) is type(c.count) is int
            and 0 <= c.start <= MAX
            and 0 <= c.count <= MAX
            and type(c.text) is str,
            "Bad record",
        )
    return "".join(f"{c.start:03x}{c.count:03x}" + encode(c.text) + "\n" for c in changes)


def parse(wire):
    require(
        type(wire) is str and size(wire) <= 200_000 and (not wire or wire.endswith("\n")),
        "Truncated or oversized",
    )
    out = []
    for line in wire.split("\n")[:-1]:
        require(re.fullmatch(r'[0-9a-f]{6}".*"', line), "Bad address or quoting")
        val = json.loads(line[6:])
        require(type(val) is str and line[6:] == encode(val), "Noncanonical string")
        out.append(Change(int(line[:3], 16), int(line[3:6], 16), val))
    return out


def assemble(source, changes):
    out = []
    pos = 0
    prev = -1
    for c in changes:
        require(
            type(c.start) is type(c.count) is int
            and type(c.text) is str
            and c.start > prev
            and pos <= c.start <= c.start + c.count <= len(source)
            and c.start <= MAX
            and 0 <= c.count <= MAX,
            "Invalid, repeated or overlapping address",
        )
        require(c.text != "".join(source[c.start : c.start + c.count]), "Empty action or echo")
        out.extend(source[pos : c.start])
        out.append(c.text)
        pos = c.start + c.count
        prev = c.start
    return "".join(out) + "".join(source[pos:])


def apply(text, mode, wire, source_digest, *, cap=None, expected=None):
    require(sha(text) == source_digest, "Stale source")
    changes = parse(wire)
    require(cap is None or type(cap) is int and 0 <= len(changes) <= cap, "Exceeded action limit")
    result = assemble(units(text, mode), changes)
    if expected is not None:
        require(sha(result) == expected, "Incomplete reconstruction")
    return result


def costs(target):
    return np.cumsum([0] + [size(encode(t)) - 2 for t in target], dtype=np.int32)


def indices(source, target):
    require(
        max(len(source), len(target)) <= MAX
        and (len(source) + 1) * (len(target) + 1) <= 11_000_000,
        "Research surface limit",
    )
    vocabulary = {s: i for i, s in enumerate(dict.fromkeys(source + target))}
    return (np.array([vocabulary[v] for v in seq], dtype=np.int32) for seq in (source, target))


def unrestricted(src, dst, overhead=9):
    """Two-state DP with exact tie rules, O(n*m) for a complete backtrace."""
    a, b = indices(src, dst)
    w = costs(dst)
    n, m = len(a), len(b)
    best = np.full((n + 1, m + 1), INF, dtype=np.int32)
    opened = np.full_like(best, INF)
    best[0, 0] = 0
    if m:
        best[0, 1:] = opened[0, 1:] = w[1:] + overhead
    for i in range(1, n + 1):
        same = b == a[i - 1]
        incoming = np.minimum(opened[i - 1], best[i - 1] + overhead)
        copy = np.where(same, best[i - 1, :-1], INF)
        if m > 1:
            np.minimum(incoming[2:], copy[:-1] + overhead + (w[2:] - w[1:-1]), out=incoming[2:])
        opened[i] = np.minimum.accumulate(incoming - w) + w
        best[i, 0] = opened[i, 0]
        best[i, 1:] = np.minimum(copy, opened[i, 1:])
    changes = []
    i, j = n, m
    while i or j:
        if i and j and a[i - 1] == b[j - 1] and best[i, j] == best[i - 1, j - 1]:
            i -= 1
            j -= 1
            continue
        p, q = i, j
        require(best[i, j] == opened[i, j], "Expected edit")
        while True:
            val = opened[i, j]
            if i and val == opened[i - 1, j]:
                i -= 1
            elif i and val == best[i - 1, j] + overhead:
                i -= 1
                break
            elif j and val == opened[i, j - 1] + w[j] - w[j - 1]:
                j -= 1
            elif j and val == best[i, j - 1] + overhead + w[j] - w[j - 1]:
                j -= 1
                break
            else:
                raise ValueError("No predecessor")
        changes.append(Change(i, p - i, "".join(dst[j:q])))
    changes.reverse()
    return int(best[-1, -1]), changes


def payload_floor(src, dst):
    """Minimum emitted *raw* UTF-8 by copying complete source units at zero address cost."""
    a, b = indices(src, dst)
    weights = np.array([size(t) for t in dst], dtype=np.int32)
    row = np.zeros(len(b) + 1, dtype=np.int32)
    for ai in a:
        p = np.where(ai == b, row[:-1] + weights, row[1:])
        row[1:] = np.maximum.accumulate(p)
    return int(weights.sum() - row[-1])


def bounded(src, dst, limits=BUDGETS):
    """Exact paid frontier. A free block copies aligned identical whole units.

    Earlier frontier cells can open a replacement for 9 bytes. Extending the
    inserted span adds its escaped payload. Rectangle minima over previous
    prefixes implement that transition. Store best costs only at equal anchors
    for backtracking, including a zero-length origin sentinel.
    """
    limits = tuple(sorted(set(limits)))
    require(limits and 1 <= limits[0] <= limits[-1] <= 24, "Invalid bounded study")
    raw, wide = unrestricted(src, dst)
    results = {"free_count": (raw, wide)}
    to_compute = [k for k in limits if k < len(wide)]
    for k in limits:
        if k >= len(wide):
            results[str(k)] = (raw, wide)
    if not to_compute:
        return results
    a, b = indices(src, dst)
    w = costs(dst)
    n, m = len(a), len(b)
    mat = np.full((n + 1, m + 1), INF, dtype=np.int32)
    mat[0, 0] = 0
    same = np.equal.outer(a, b)
    pi, pj = np.nonzero(same)
    pi, pj = pi + 1, pj + 1
    # Every optimal plan's preceding operation ends before an exact copy
    # (or at the origin). Two adjacent replacements are strictly dominated.
    pi = np.r_[0, pi]
    pj = np.r_[0, pj]
    for i in range(min(n, m)):
        if not same[i, i]:
            break
        mat[i + 1, i + 1] = 0
    snapshots = [mat[pi, pj]]
    for k in range(1, max(to_compute) + 1):
        candidates = mat[pi, pj]
        mat.fill(INF)
        mat[pi, pj] = candidates - w[pj]
        np.minimum.accumulate(mat, axis=1, out=mat)
        np.minimum.accumulate(mat, axis=0, out=mat)
        mat += w + 9
        mat[0, 0] = 0
        for i in range(n):
            np.minimum(mat[i + 1, 1:], mat[i, :-1], out=mat[i + 1, 1:], where=same[i])
        snapshots.append(mat[pi, pj])
        if k not in limits:
            continue
        price = int(mat[n, m])
        # Among equal costs use the most recent matching predecessor.
        left, right = n, m
        changes = []
        for level in range(k, 0, -1):
            mask = (pi <= left) & (pj <= right)
            suffix = 0
            while suffix < min(left, right) and a[left - suffix - 1] == b[right - suffix - 1]:
                suffix += 1
            if left == right == suffix:
                break
            candidate_cost = snapshots[level - 1] - w[pj]
            # A common suffix is optional. Include its saved target bytes in
            # each candidate price before finding the global minimum.
            tails = np.minimum(suffix, np.minimum(left - pi, right - pj))
            cost = candidate_cost + w[np.minimum(right - np.maximum(tails, 0), m)] + 9
            cost[~mask] = INF
            idx = int(np.argmin(cost))
            tail = int(tails[idx])
            u, v = int(pi[idx]), int(pj[idx])
            changes.append(Change(u, left - tail - u, "".join(dst[v : right - tail])))
            left, right = u, v
        changes.reverse()
        require(
            len(changes) <= k
            and size(serialize(changes)) == price
            and assemble(src, changes) == "".join(dst),
            "Frontier mismatch",
        )
        results[str(k)] = (price, changes)
    return results


def varint(n):
    out = bytearray()
    while n >= 128:
        out.append((n & 127) | 128)
        n >>= 7
    out.append(n)
    return bytes(out)


def alternate(changes):
    pos = 0
    buf = bytearray()
    text = []
    for c in changes:
        gap = c.start - pos
        require(gap >= 0, "Negative cursor")
        body = c.text.encode()
        text.append([gap, c.count, c.text])
        buf.extend(varint(gap) + varint(c.count) + varint(len(body)) + body)
        pos = c.start + c.count
    return encode(text), bytes(buf)


def unpack(cursor, *, binary=False):
    if binary:
        idx = 0

        def read():
            nonlocal idx
            val = 0
            for k in range(4):
                require(idx < len(cursor), "Incomplete varint")
                x = cursor[idx]
                idx += 1
                val |= (x & 127) << (k * 7)
                if x < 128:
                    return val
            raise ValueError("Bad varint")

        triples = []
        while idx < len(cursor):
            gap, count, n = read(), read(), read()
            require(idx + n <= len(cursor), "Missing payload")
            triples.append((gap, count, cursor[idx : idx + n].decode()))
            idx += n
    else:
        triples = json.loads(cursor)
    pos = 0
    actions = []
    for gap, count, t in triples:
        require(
            type(gap) is type(count) is int and gap >= 0 and count >= 0 and type(t) is str,
            "Bad delta",
        )
        actions.append(Change(pos + gap, count, t))
        pos += gap + count
    require(alternate(actions)[int(binary)] == cursor, "Noncanonical delta")
    return actions


def layout(draft, target):
    """Layout-only codec. Gaps between consecutive exact words are numbered."""

    def split(s):
        words = []
        gaps = [""]
        for u in scan(s):
            if lexical(u[0]):
                words.append(u)
                gaps.append("")
            else:
                gaps[-1] += u
        return words, gaps

    x, g = split(draft)
    y, h = split(target)
    if x != y:
        return None
    return encode([[i, v] for i, v in enumerate(h) if g[i] != v])


def apply_layout(draft, wire, source_digest):
    require(sha(draft) == source_digest, "Stale layout")
    words = []
    gaps = [""]
    for v in scan(draft):
        if lexical(v[0]):
            words.append(v)
            gaps.append("")
        else:
            gaps[-1] += v
    prev = -1
    for i, t in json.loads(wire):
        require(
            type(i) is int
            and prev < i < len(gaps)
            and type(t) is str
            and not any(lexical(c) for c in t),
            "Invalid gap",
        )
        gaps[i] = t
        prev = i
    out = gaps[0] + "".join(x + y for x, y in zip(words, gaps[1:], strict=True))
    require(layout(draft, out) == wire, "Modified lexical content")
    return out


def transaction(text, mode, changes):
    """An atomic reversible transaction. The receipt is host storage, not sampled text."""
    src = units(text, mode)
    result = assemble(src, changes)
    starts = [0]
    for part in src:
        starts.append(starts[-1] + len(part))
    delta = 0
    reverse = []
    for c in changes:
        i, j = starts[c.start], starts[c.start + c.count]
        reverse.append([i + delta, i + delta + len(c.text), text[i:j]])
        delta += len(c.text) - j + i
    return result, {"source": sha(text), "after": sha(result), "reverse": reverse}


def undo(text, receipt):
    require(sha(text) == receipt["after"], "Stale revision")
    cursor = 0
    out = []
    for a, b, restore in receipt["reverse"]:
        require(
            type(a) is type(b) is int and cursor <= a <= b <= len(text) and type(restore) is str,
            "Invalid reverse",
        )
        out.extend((text[cursor:a], restore))
        cursor = b
    original = "".join(out) + text[cursor:]
    require(sha(original) == receipt["source"], "Incomplete reversal")
    return original
