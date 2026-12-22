"""CPU-only stylometrics calibrated against the frozen reference pool."""
from __future__ import annotations

import hashlib
import re
from collections import Counter
from functools import lru_cache
from statistics import median, pstdev

from scripts.prose_common import REFERENCES, read_json, reference_path, words

_SENTENCES = re.compile(r"(?<=[.!?])[”\"']*\s+(?=[“\"'A-Z])")
_DIALOGUE = re.compile(r'“([^”]+)”|"([^"\n]+)"')
_TELLS = (
    "a testament to", "a tapestry of", "a shiver ran down", "let out a breath",
    "little did", "in that moment", "a palpable sense", "couldn't help but",
    "the weight of", "the silence was deafening", "only time would tell",
)


def features(text: str) -> dict[str, float]:
    tokens = [w.casefold() for w in words(text)]
    n = max(1, len(tokens))
    sentences = [words(s) for s in _SENTENCES.split(text) if words(s)]
    paragraphs = [words(p) for p in re.split(r"\n\s*\n", text) if words(p)]
    openers = Counter(" ".join(s[:2]).casefold() for s in sentences)
    slices = [tokens[i:i + 50] for i in range(0, max(1, len(tokens) - 49), 25)]
    token_text = " " + " ".join(tokens) + " "
    return {
        "sentence_burstiness": pstdev([len(s) for s in sentences] or [0]),
        "paragraph_rhythm": pstdev([len(p) for p in paragraphs] or [0]),
        "dialogue_ratio": sum(len(words(a or b)) for a, b in _DIALOGUE.findall(text)) / n,
        "repeated_openers": sum(k - 1 for k in openers.values()) / max(1, len(sentences)),
        "cliche_density": 1000 * sum(token_text.count(f" {phrase} ") for phrase in _TELLS) / n,
        "lexical_diversity": sum(len(set(row)) / max(1, len(row)) for row in slices) / len(slices),
    }


@lru_cache(maxsize=1)
def _reference_books():
    manifest = read_json(REFERENCES / "manifest.json")
    split = read_json(REFERENCES / "split_manifest.json")
    by_id = {book["book_id"]: book for book in manifest["books"]}
    return tuple(by_id[record["book_id"]] for record in split["reference_pool"])


@lru_cache
def _book_vectors(book_id: str) -> tuple[dict, ...]:
    book = next(book for book in _reference_books() if book["book_id"] == book_id)
    raw = reference_path(book["clean_txt_path"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != book["clean_sha256"]:
        raise ValueError(f"Style source hash mismatch for {book_id}")
    text = raw.decode("utf-8")
    return tuple(features(text[e["char_start"]:e["char_end"]]) for e in book["excerpts"])


@lru_cache(maxsize=256)
def _expanded_vectors(path, digest, spans):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Expanded style source hash mismatch")
    text = raw.decode("utf-8")
    return tuple(features(text[start:end]) for start, end in spans)


def _quantile(values, fraction):
    ordered = sorted(values)
    index = (len(ordered) - 1) * fraction
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)


def style_score(text: str, metadata: dict, *, draft: str | None = None,
                profile: str = "original", registry_path=None) -> dict:
    """Score against the frozen profile by default, or explicitly opt into expansion.

    Keep each author's contribution balanced when expanding the style sample.
    """
    if profile == "original":
        records = _reference_books()
        identity = None
    elif profile == "expanded":
        from scripts.reference_expansion import reference_books, reference_identity
        records = reference_books(profile, registry_path)
        identity = reference_identity(profile, registry_path)
    else:
        raise ValueError("Unknown reference style profile")
    books = [b for b in records
             if b["era"] == metadata.get("era") and b["genre"] == metadata.get("genre")]
    ids = [b["book_id"] for b in books]
    if profile == "original":
        vectors = [row for bid in ids for row in _book_vectors(bid)]
    else:
        # Give each author equal weight instead of allowing prolific authors to
        # dominate the distribution. Pick one deterministic set of up to seven
        # passages per author.
        by_author = {}
        for book in sorted(books, key=lambda row: row["book_id"]):
            spans = tuple((e["char_start"], e["char_end"]) for e in book["excerpts"])
            by_author.setdefault(book["author"], []).extend(
                _expanded_vectors(book["absolute_path"], book["clean_sha256"], spans))
        vectors = []
        for rows in by_author.values():
            if rows:
                vectors.extend(rows[round(i * (len(rows) - 1) / 6)] for i in range(7))
    measured = features(text)
    selection = "era-and-genre" if vectors else "unavailable"
    if not vectors:
        return {"score": None, "reference_match": selection, "reference_book_ids": ids, "measured": measured,
                "reference_profile": profile, "reference_identity": identity}
    distance, intervals = {}, {}
    original = features(draft) if draft is not None else None
    for key, value in measured.items():
        sample = [v[key] for v in vectors]
        center = median(sample)
        spread = max(median(abs(s - center) for s in sample) * 1.4826,
                     pstdev(sample) / 2, 0.01 if key.endswith(("ratio", "openers", "diversity")) else 0.5)
        low, high = _quantile(sample, .10) - .25 * spread, _quantile(sample, .90) + .25 * spread
        intervals[key] = [low, high]
        deviation = max(low - value, value - high, 0.0)
        if original is not None:
            # A distinctive source voice may legitimately sit beyond the reference interval.
            baseline = max(low - original[key], original[key] - high, 0.0)
            deviation = max(0.0, deviation - baseline)
        distance[key] = deviation / spread
    return {
        "score": sum(1 / (1 + d / 3) for d in distance.values()) / len(distance),
        "reference_match": selection, "reference_book_ids": ids,
        "reference_profile": profile, "reference_identity": identity,
        "measured": measured, "standardized_distances": distance, "acceptable_intervals": intervals,
    }


def reference_statistics(registry_path=None):
    """Return only aggregate modern style ranges, with no book passages."""
    from scripts.reference_expansion import GENRES

    result = {}
    for genre in GENRES:
        profile = style_score("", {"genre": genre, "era": "modern"},
                              profile="expanded", registry_path=registry_path)
        if profile["reference_book_ids"]:
            result[genre] = {
                "book_count": len(profile["reference_book_ids"]),
                "observed_intervals": {key: [round(value, 4) for value in bounds]
                                       for key, bounds in profile["acceptable_intervals"].items()},
            }
    return result
