"""Exact inverted eight-gram scan for the bounded intake, no approximate misses."""
import json
import hashlib
import heapq
from collections import Counter, defaultdict
from pathlib import Path

from .isolation import tokens, fingerprint
from .registry import require

PROJECT = Path(__file__).resolve().parents[2]


def grams(text):
    words = tokens(text)
    for i in range(len(words) - 7):
        yield " ".join(words[i:i + 8])


def local_texts():
    books = set()
    for folder in ("references/clean_txt", "runs/reference-expansion/v1/clean_txt",
                   "runs/reference-expansion/v2-staging/clean_txt"):
        for path in sorted((PROJECT / folder).rglob("*.txt")):
            text = path.read_text()
            books.add(fingerprint(text))
            yield "book", text
    require(len(books) == 103, "reference inventory changed")
    scenes = sorted((PROJECT / "benchmark_data").glob("*/*.json"))
    require(len(scenes) == 28, "benchmark inventory changed")
    for path in scenes:
        scene = json.loads(path.read_text())
        for field in ("human_gold", "ai_draft", "context_before", "context_after"):
            if scene.get(field):
                yield "benchmark", scene[field]


def sketch(values):
    # Bottom-k MinHash with a stable hash. Exact scan remains authoritative.
    return set(heapq.nsmallest(128, {hashlib.blake2b(v.encode(), digest_size=8).digest()
                                    for v in values}))


def audit(rows, corpus=None):
    index = defaultdict(list)
    groups = defaultdict(set)
    sizes = {}
    sketches = {}
    candidates = 0
    for row in rows:
        for text in row["sides"] + [row.get("prompt")]:
            if not text:
                continue
            key = fingerprint(text)
            groups[key].add(row["group"])
            if key not in sizes:
                values = set(grams(text))
                sizes[key] = len(values)
                sketches[key] = sketch(values)
                for gram in values:
                    index[gram].append(key)
    flagged = set()
    documents = []
    hits = Counter()
    for kind, text in local_texts() if corpus is None else corpus:
        documents.append((kind, fingerprint(text)))
        matches = Counter()
        seen = set()
        for gram in grams(text):
            if gram in index and gram not in seen:
                matches.update(index[gram])
                seen.add(gram)
        if matches:
            reference = sketch(grams(text))
        for key, shared in matches.items():
            sample = set(heapq.nsmallest(128, reference | sketches[key]))
            if sample and 2 * len(sample & reference & sketches[key]) >= len(sample):
                candidates += 1
            hits[kind] += 1
            if shared >= 3 or shared >= 0.5 * sizes[key]:
                flagged.update(groups[key])
        flagged.update(groups.get(fingerprint(text), ()))
    for row in rows:
        if row["group"] in flagged:
            row["partition"] = "quarantine"
    return dict(bottom_128_candidates=candidates, local_hash=fingerprint(str(documents)), documents=len(documents),
                eight_gram_hits=dict(hits), quarantined_groups=len(flagged))
