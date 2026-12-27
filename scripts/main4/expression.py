"""Cost of realizing a fixed authored target, not of the best possible edit."""

import re
from collections import Counter

from scripts.main4 import editorial, scenes
from scripts.main4.common import RUN, freeze, offline, require, sha
from scripts.research_cases import local

PANEL = "9dbac874d0b773d454a47579d7b55ebcfb706f60d6af266488b546bb8c9827bb"
WORD = re.compile(r"[^\W_]+(?:['’][^\W_]+)*", re.UNICODE)
QUOTES = re.compile(r"“[^”]+”")


def lcs(x, y):
    """Bit-parallel LCS cardinality. Unit cost per supplied token."""
    masks = {}
    for j, t in enumerate(y):
        masks[t] = masks.get(t, 0) | (1 << j)
    row = 0
    for t in x:
        union = row | masks.get(t, 0)
        row = union & ~(union - ((row << 1) | 1))
    return row.bit_count()


def supplied_bytes(source, target, max_ops=3):
    """Exact relaxed minimum. Replace any substring, insert or delete.

    F[k,i,j] = min(copy last equal code point, B[j]+min(F[k-1,u,v]-B[v])).
    The rectangle minimum has u<=i and v<=j. B counts UTF-8 bytes.
    We use row-wise cumulative minima, O(k*m) space and O(k*n*m) time.
    Addressing and the output protocol are free, and endings may be inside words.
    """
    import numpy as np

    require(
        type(max_ops) is int and 1 <= max_ops <= 6 and len(source) * len(target) <= 150_000_000,
        "Outside cost-study limits",
    )
    inf = 1_000_000_000
    m = len(target)
    codes = np.array(list(map(ord, target)), dtype=np.int32)
    bytes_so_far = np.cumsum([0] + [len(t.encode()) for t in target], dtype=np.int32)
    prefix = 0
    for a, b in zip(source, target):
        if a != b:
            break
        prefix += 1
    rectangle = [np.full(m + 1, inf, dtype=np.int32) for _ in range(max_ops)]
    previous = None
    for i in range(len(source) + 1):
        row = np.full(m + 1, inf, dtype=np.int32)
        if i <= prefix:
            row[i] = 0
        now = []
        matches = (codes == ord(source[i - 1])) if i else None
        for k in range(max_ops):
            np.minimum(rectangle[k], np.minimum.accumulate(row - bytes_so_far), out=rectangle[k])
            row = rectangle[k] + bytes_so_far
            if i:
                np.minimum(row[1:], previous[k][:-1], out=row[1:], where=matches)
            now.append(row)
        previous = now
    return [int(r[-1]) for r in previous]


def proofs():
    items = local(RUN, "state/X-text.sha256").read_bytes()
    require(sha(items) == PANEL, "Altered illustrations")
    manifest = {line[66:]: line[:64] for line in items.decode().splitlines()}
    results = {}
    for sid in scenes.sources():
        rel = f"illustrations/{sid}.txt"
        b = local(RUN, rel).read_bytes()
        require(sha(b) == manifest[rel], "Altered illustration")
        results[sid] = b.decode().removesuffix("\n")
    return results


def measures(sc, t):
    d = sc["draft"]
    x, y = WORD.findall(d), WORD.findall(t)
    required = QUOTES.findall(d)
    delivered = QUOTES.findall(t)
    return {
        "assisted_text_sha": sha(t),
        "locks": scenes.locks_ok(sc, t),
        "target_words": len(t.split()),
        "draft_words": len(d.split()),
        "word_tokens": len(y),
        "emitted_word_tokens_at_least": len(y) - lcs(x, y),
        "min_new_bytes_by_intervals": supplied_bytes(d, t),
        "new_bytes_unbounded": len(t.encode()) - lcs(d.encode(), t.encode()),
        "target_utf8_bytes": len(t.encode()),
        "dialogue": len(required),
        "same_ordered_quote_strings": required == delivered,
        "unmatched_quotes": sum((Counter(required) - Counter(delivered)).values()),
        "unsupported_semantics": None,
        "true_model_tokens": None,
    }


def execute(verify=False):
    offline()
    alt = proofs()
    records = {}
    for sid, sc in scenes.sources().items():
        sparse, _ = scenes.apply(sc["draft"], editorial.PATCH[sid])
        records[sid] = {"broad": measures(sc, alt[sid]), "compact": measures(sc, sparse)}
        for row in records[sid].values():
            a, b, c = row["min_new_bytes_by_intervals"]
            require(
                row["new_bytes_unbounded"] <= c <= b <= a <= row["target_utf8_bytes"],
                "Impossible cost frontier",
            )
        require(
            records[sid]["compact"]["min_new_bytes_by_intervals"][-1] <= 150,
            "Executable cost mismatch",
        )
    freeze("illustrations/costs.json", records, verify=verify)
    return records


if __name__ == "__main__":
    for sid, r in execute().items():
        print(sid, r["broad"], r["compact"]["min_new_bytes_by_intervals"])
