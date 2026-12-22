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


def style_score(text: str, metadata: dict) -> dict:
    books = [b for b in _reference_books()
             if b["era"] == metadata.get("era") and b["genre"] == metadata.get("genre")]
    ids = [b["book_id"] for b in books]
    vectors = [row for bid in ids for row in _book_vectors(bid)]
    measured = features(text)
    selection = "era-and-genre" if vectors else "unavailable"
    if not vectors:
        return {"score": None, "reference_match": selection, "reference_book_ids": ids, "measured": measured}
    distance = {}
    for key, value in measured.items():
        sample = [v[key] for v in vectors]
        center = median(sample)
        spread = max(median(abs(s - center) for s in sample) * 1.4826,
                     pstdev(sample) / 2, 0.01 if key.endswith(("ratio", "openers", "diversity")) else 0.5)
        distance[key] = abs(value - center) / spread
    return {
        "score": sum(1 / (1 + d / 3) for d in distance.values()) / len(distance),
        "reference_match": selection, "reference_book_ids": ids,
        "measured": measured, "standardized_distances": distance,
    }
