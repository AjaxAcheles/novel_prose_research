"""Maintain an additive, author-disjoint contemporary fiction collection.

The historical references and benchmark are read-only inputs. Only the
separately registered reference-pool books with appropriate permissions can be
mounted for a proposer. Verification, development and test material is reserved.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

from scripts.prose_common import REFERENCES, RUNS, WORD, read_json, reference_path, words, write_atomic, write_json

REGISTRY = RUNS / "reference-expansion" / "v1" / "registry.json"
ROLES = ("reference_pool", "verification", "development", "test")
GENRES = ("contemporary-general-fiction", "literary-fiction", "historical-fiction",
          "romance", "fantasy", "mystery-thriller", "science-fiction")
PERMISSIONS = ("local_analysis", "train", "rewrite", "remote_prompt", "reader_review")
SCHEMA_VERSION = 1
PROFILE_VERSION = 2
CONTEXT_WORDS = 1000
MIN_BOOK_WORDS = 17500
_TITLE_ARTICLE = re.compile(r"^(?:the|an|a)\s+", flags=re.IGNORECASE)


def _digest(raw):
    return hashlib.sha256(raw).hexdigest()


def _canonical(value):
    normalized = unicodedata.normalize("NFKD", value).casefold()
    return "".join(c for c in normalized if c.isalnum())


def _title_key(title):
    return _canonical(_TITLE_ARTICLE.sub("", title.strip()))


def _author_keys(book):
    return {_canonical(name) for name in
            (book["author"], *book.get("additional_authors", []), *book.get("name_variants", []))}


def _role(book):
    return {"benchmark_dev": "development", "benchmark_test": "test"}.get(book["split"], book["split"])


def _empty_registry():
    return {"schema_version": SCHEMA_VERSION, "books": []}


def _registry_path(registry_path):
    return Path(registry_path) if registry_path is not None else REGISTRY


def read_registry(registry_path=None):
    path = _registry_path(registry_path)
    data = read_json(path) if path.is_file() else _empty_registry()
    if not isinstance(data, dict) or data.get("schema_version") != SCHEMA_VERSION or not isinstance(data.get("books"), list):
        raise ValueError("Unrecognized reference expansion registry")
    return data


def _frozen_books():
    manifest = read_json(REFERENCES / "manifest.json")
    split = read_json(REFERENCES / "split_manifest.json")
    manifest_books = {book["book_id"]: book for book in manifest["books"]}
    result = []
    seen = set()
    for role in ("reference_pool", "benchmark_dev", "benchmark_test"):
        for row in split[role]:
            book = manifest_books[row["book_id"]]
            if (row["book_id"] in seen or
                    row["clean_sha256"] != book["clean_sha256"] or
                    row["clean_txt_path"] != book["clean_txt_path"]):
                raise ValueError("Frozen reference manifest disagrees with the split")
            result.append({**book, "split": role, "absolute_path": reference_path(row["clean_txt_path"])})
            seen.add(row["book_id"])
    return result


def _check_source(book):
    path = book["absolute_path"]
    if not path.is_file() or _digest(path.read_bytes()) != book["clean_sha256"]:
        raise ValueError(f"Reference text missing or changed: {book['book_id']}")


def _expansion_path(registry_path, book_id):
    root = _registry_path(registry_path).parent.resolve()
    path = root / "clean_txt" / (book_id + ".txt")
    if not path.resolve().is_relative_to(root) or path.is_symlink():
        raise ValueError("Reference expansion path escapes its registry")
    return path


def _validate_metadata(book):
    for field in ("book_id", "title", "author", "source", "rights", "edition", "provenance", "quality_review"):
        if not isinstance(book.get(field), str) or not book[field].strip():
            raise ValueError(f"Missing reference metadata: {field}")
    if not re.fullmatch("[a-z0-9-]+", book["book_id"]):
        raise ValueError("Reference book ID must be lowercase letters, digits and dashes")
    if book.get("genre") not in GENRES or book.get("split") not in ROLES:
        raise ValueError("Unknown reference genre or split")
    if book.get("language") != "en" or type(book.get("publication_year")) is not int or book["publication_year"] < 1980:
        raise ValueError("Expansion uses contemporary English-language works")
    for key in ("additional_authors", "name_variants", "alternate_titles"):
        if not isinstance(book.get(key, []), list) or any(not isinstance(x, str) or not x.strip()
                                                         for x in book.get(key, [])):
            raise ValueError(f"Expected a list of names for {key}")
    permissions = book.get("permissions")
    if (not isinstance(permissions, dict) or set(permissions) != set(PERMISSIONS)
            or any(type(allowed) is not bool for allowed in permissions.values())):
        raise ValueError("Record explicit permission decisions for all intended uses")
    # Reserved local copies can be inventoried without permission to expose
    # them to a remote judge, reader queue, or training pipeline.
    private_reservation = (book["split"] != "reference_pool" and
                           not any(permissions[field] for field in ("train", "remote_prompt", "reader_review")))
    required = ("local_analysis", "train", "rewrite") if book["split"] == "reference_pool" else (
        ("local_analysis", "rewrite") if private_reservation else
        ("local_analysis", "rewrite", "remote_prompt", "reader_review"))
    if not all(permissions[field] for field in required):
        raise ValueError(f"Missing permissions required for {book['split']}")
    if not _author_keys(book) or "" in _author_keys(book) or not _title_key(book["title"]):
        raise ValueError("Invalid author or title")


def _validate_separation(books):
    ids, hashes, paths, authors, titles, series = {}, {}, {}, {}, {}, {}
    for book in books:
        role = _role(book)
        book_id = book["book_id"]
        digest = book["clean_sha256"]
        path = book["absolute_path"].resolve()
        if book_id in ids or digest in hashes or path in paths:
            raise ValueError(f"Duplicate reference ID, text or path: {book_id}")
        ids[book_id] = hashes[digest] = paths[path] = book_id
        for author in _author_keys(book):
            if authors.setdefault(author, role) != role:
                raise ValueError(f"Reference author crosses splits: {book_id}")
        for title in [_title_key(book["title"]), *(_title_key(v) for v in book.get("alternate_titles", []))]:
            if titles.setdefault(title, book_id) != book_id:
                raise ValueError(f"Duplicate or alternate edition title: {book_id}")
        if book.get("series"):
            key = _canonical(book["series"])
            if series.setdefault(key, role) != role:
                raise ValueError(f"Reference series crosses splits: {book_id}")


def _read_expanded(registry_path=None):
    records = []
    for book in read_registry(registry_path)["books"]:
        _validate_metadata(book)
        path = _expansion_path(registry_path, book["book_id"])
        if book.get("clean_txt_path") != f"clean_txt/{book['book_id']}.txt":
            raise ValueError("Invalid expanded source path")
        row = {**book, "absolute_path": path, "era": "modern"}
        _check_source(row)
        records.append(row)
    return records


def all_books(profile="expanded", registry_path=None):
    if profile not in ("original", "expanded"):
        raise ValueError("Use the original or expanded reference profile")
    books = list(_frozen_books())
    if profile == "expanded":
        books.extend(_read_expanded(registry_path))
    _validate_separation(books)
    return tuple(books)


def _profile_book(book, remote_only):
    if book["split"] != "reference_pool":
        return False
    # Grandfather the existing separately reviewed, frozen research inventory.
    if "permissions" not in book:
        return True
    return not remote_only or book["permissions"]["remote_prompt"]


def reference_books(profile="expanded", registry_path=None, *, remote_only=False):
    return tuple(book for book in all_books(profile, registry_path)
                 if _profile_book(book, remote_only))


def reference_identity(profile="expanded", registry_path=None):
    """Stable identity bound to roles, text, metadata, excerpts and profile policy."""
    books = all_books(profile, registry_path)
    records = [{k: v for k, v in b.items() if k != "absolute_path"}
               for b in sorted(books, key=lambda b: b["book_id"])]
    raw = json.dumps({"version": PROFILE_VERSION, "profile": profile, "books": records},
                     ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return _digest(raw)


def _rotate_books(books, round_index):
    """Round-robin genres and authors with deterministic rotation over time."""
    by_genre = defaultdict(lambda: defaultdict(list))
    for book in books:
        if book["era"] == "modern" and book.get("excerpts"):
            by_genre[book["genre"]][_canonical(book["author"])].append(book)
    genres = sorted(by_genre)
    if not genres:
        return []
    offset = round_index % len(genres)
    genres = genres[offset:] + genres[:offset]
    cycle = round_index // len(genres)
    result, seen = [], set()
    for step in range(max(len(group) for group in by_genre.values())):
        for genre in genres:
            authors = sorted(by_genre[genre])
            author = authors[(cycle + step) % len(authors)]
            if author in seen:
                continue
            titles = sorted(by_genre[genre][author], key=lambda b: b["book_id"])
            result.append(titles[(cycle // len(authors)) % len(titles)])
            seen.add(author)
            if len(result) == 6:
                return result
    return result


@lru_cache(maxsize=192)
def _exemplar(path, digest, start, end):
    from scripts.stylometrics import features
    raw = path.read_bytes()
    if _digest(raw) != digest:
        raise ValueError("Reference exemplar source changed")
    text = raw.decode("utf-8")
    passage = text[start:end]
    # Keep the three snippets to at most 300 characters total. Prefer whole
    # sentences and choose a coherent window inside the reference excerpt.
    boundaries = [0, *(m.end() for m in re.finditer(r'[.!?…](?:[”"’])?(?=\s|$)', passage))]
    windows = []
    for i in range(1, len(boundaries) - 2):
        before, center, after = (passage[boundaries[j]:boundaries[j + 1]].strip()
                                 for j in (i - 1, i, i + 1))
        if len(words(center)) >= 10 and len(before) + len(center) + len(after) <= 300:
            windows.append((before, center, after))
    if windows:
        before, snippet, after = windows[len(windows) // 2]
    else:
        # A long sentence has a legitimate voice but may not fit this prompt.
        # Use a single complete reference sentence if one fits the budget.
        sentences = [passage[left:right].strip() for left, right in zip(boundaries, boundaries[1:])
                     if 10 <= len(words(passage[left:right])) and right - left <= 300]
        snippet = sentences[0] if sentences else passage[:300].rsplit(" ", 1)[0]
        before = after = ""
    return ({key: round(value, 3) for key, value in features(passage).items()},
            snippet, before, after)


def reference_material(round_index=0, *, profile="expanded", registry_path=None):
    """Return the read-only proposer mount list and at most six rotating profiles."""
    if type(round_index) is not int or round_index < 0:
        raise ValueError("Invalid reference round index")
    books = reference_books(profile, registry_path, remote_only=True)
    for book in books:
        _check_source(book)
    sources = {b["book_id"]: b["absolute_path"] for b in books}
    profiles = []
    for book in _rotate_books(books, round_index):
        excerpt = book["excerpts"][(round_index // max(1, len(GENRES))) % len(book["excerpts"])]
        vector, snippet, before, after = _exemplar(book["absolute_path"], book["clean_sha256"],
                                                    excerpt["char_start"], excerpt["char_end"])
        row = {"book": book["book_id"], "genre": book["genre"], "era": book["era"],
               "author": book["author"], "title": book["title"], "features": vector, "exemplar": snippet,
               "context_before": before, "context_after": after}
        if "rights" in book:
            row["rights"] = book["rights"]
            row["source"] = book.get("source", "")
        profiles.append(row)
    return sources, profiles


def _clean_text(text):
    # Accept reviewed narrative text. Keep contractions, paragraph boundaries,
    # internal punctuation and unusual formatting within a paragraph.
    text = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")
    if "\ufffd" in text or "\x00" in text:
        raise ValueError("Text contains decoding errors; review the extraction")
    paragraphs = [" ".join(p.split()) for p in re.split(r"\n\s*\n", text.strip())]
    paragraphs = [p for p in paragraphs if p]
    if len(paragraphs) < 20 or len(words(text)) < MIN_BOOK_WORDS:
        raise ValueError("Expected a reviewed book-length text with separated paragraphs")
    return "\n\n".join(paragraphs) + "\n"


def _select_passages(text, book_id):
    """Select seven nonoverlapping 500–1500 word passages with context.

    Only paragraph boundaries are considered; incomplete paragraphs are avoided.
    Choose near seven evenly spaced points to diversify a single book.
    """
    paragraphs = list(re.finditer(r"\S[^\n]*(?:\n(?!\n)[^\n]*)*", text))
    starts = [m.start() for m in paragraphs]
    ends = [m.end() for m in paragraphs]
    prefix = [0]
    for m in paragraphs:
        prefix.append(prefix[-1] + len(words(m.group())))
    feasible = []
    for first in range(len(paragraphs)):
        if prefix[first] < CONTEXT_WORDS:
            continue
        for stop in range(first + 1, len(paragraphs) + 1):
            length = prefix[stop] - prefix[first]
            if length > 1500:
                break
            if length >= 750:
                if prefix[-1] - prefix[stop] >= CONTEXT_WORDS:
                    feasible.append((first, stop, length))
                break
    if not feasible:
        raise ValueError("Could not locate a complete passage with surrounding context")
    selected = []
    for target_index in range(1, 8):
        target = prefix[-1] * target_index / 8
        choices = [item for item in feasible if all(item[1] <= a or item[0] >= b for a, b, _ in selected)]
        if not choices:
            break
        selected.append(min(choices, key=lambda item: (abs(prefix[item[0]] - target), item[0])))
    if len(selected) < 5:
        raise ValueError("Could not find five distinct context-qualified passages")
    return [
        {"excerpt_id": f"{book_id}__{i:02d}", "char_start": starts[first],
         "char_end": ends[stop - 1], "word_count": length,
         "words_before": prefix[first], "words_after": prefix[-1] - prefix[stop]}
        for i, (first, stop, length) in enumerate(sorted(selected), 1)
    ]


def _token_fingerprint(tokens):
    """Content-selected 12-word fingerprints, invariant to inserted prefixes.

    Sparse rolling fingerprints keep overlap auditing feasible for whole books.
    """
    modulus = (1 << 64) - 1
    base = 1099511628211
    span = 12
    power = pow(base, span - 1, 1 << 64)
    numbers = [int.from_bytes(hashlib.blake2b(w.encode(), digest_size=8).digest(), "big")
               for w in tokens]
    if len(numbers) < span:
        return frozenset()
    current = 0
    for value in numbers[:span]:
        current = (current * base + value) & modulus
    selected = set()
    for start in range(len(numbers) - span + 1):
        if current & 127 == 0:
            selected.add(current)
        if start + span < len(numbers):
            current = ((current - numbers[start] * power) * base + numbers[start + span]) & modulus
    return frozenset(selected)


def _content_signatures(text):
    tokens = [_canonical(word) for word in words(text)]
    return _digest(" ".join(tokens).encode()), _token_fingerprint(tokens)


@lru_cache(maxsize=160)
def _existing_signatures(path, sha):
    raw = path.read_bytes()
    if _digest(raw) != sha:
        raise ValueError("Reference source changed during overlap audit")
    return _content_signatures(raw.decode("utf-8"))


def _validate_overlap(text, books, new_role):
    joined_hash, fingerprints = _content_signatures(text)
    for book in books:
        prior_hash, prior = _existing_signatures(book["absolute_path"], book["clean_sha256"])
        if joined_hash == prior_hash:
            raise ValueError(f"Normalized full text duplicates {book['book_id']}")
        shared = len(fingerprints.intersection(prior))
        # Near-identical editions must be separated even in the same split.
        fraction = shared / max(1, min(len(fingerprints), len(prior)))
        if (shared >= 4 and fraction >= 0.20) or (new_role != _role(book) and shared >= 6):
            raise ValueError(f"Suspected overlapping passages with {book['book_id']} ({shared} sampled matches)")


def register_book(metadata, reviewed_text, registry_path=None):
    """Register an explicitly reviewed clean text, preserving source provenance."""
    import fcntl

    path = _registry_path(registry_path)
    if path.resolve().is_relative_to(REFERENCES.resolve()) or path.resolve().is_relative_to(
            (REFERENCES.parent / "benchmark_data").resolve()):
        raise ValueError("Reference expansion must use a separate additive registry")
    _validate_metadata(metadata)
    text = _clean_text(reviewed_text)
    excerpts = _select_passages(text, metadata["book_id"])
    # Use a lock to avoid interleaved writes by independent imports.
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        registry = read_registry(path)
        known = list(all_books("expanded", path))
        catalog = path.parent / "catalog.json"
        if catalog.is_file():
            planned = next((b for b in read_json(catalog)["books"]
                            if b["book_id"] == metadata["book_id"]), None)
            if planned is not None and (
                planned["split"] != metadata["split"] or
                _title_key(planned["title"]) != _title_key(metadata["title"]) or
                _canonical(planned["author"]) not in _author_keys(metadata)
            ):
                raise ValueError("Book identity or role disagrees with the acquisition catalog")
        target = _expansion_path(path, metadata["book_id"])
        digest = _digest(text.encode())
        fields = ("book_id", "title", "author", "additional_authors", "name_variants", "alternate_titles",
                  "series", "edition", "genre", "language", "publication_year", "source", "rights",
                  "license_url", "provenance", "quality_review", "split", "permissions")
        book = {field: metadata[field] for field in fields if field in metadata}
        book.update(era="modern", clean_txt_path=f"clean_txt/{metadata['book_id']}.txt",
                    clean_sha256=digest, clean_word_count=len(words(text)), excerpts=excerpts)
        existing = next((b for b in registry["books"] if b["book_id"] == book["book_id"]), None)
        if existing == book:
            return existing
        if len(registry["books"]) >= 100:
            raise ValueError("Expansion already reached its planned upper bound")
        _validate_separation([*known, {**book, "absolute_path": target}])
        _validate_overlap(text, known, _role(book))
        if target.exists() and target.read_bytes() != text.encode():
            raise ValueError("Conflicting unregistered book text")
        write_atomic(target, text)
        registry["books"].append(book)
        write_json(path, registry)
        return book


def verification_passages(registry_path=None):
    """Return clean, reserved verification scenes. No training or test text."""
    result = []
    for book in all_books("expanded", registry_path):
        if book["split"] != "verification" or not all(book["permissions"][key]
                                                        for key in ("remote_prompt", "reader_review")):
            continue
        raw = book["absolute_path"].read_text(encoding="utf-8")
        author_id = _canonical(book["author"])
        for excerpt in book["excerpts"]:
            start, end = excerpt["char_start"], excerpt["char_end"]
            preceding = list(WORD.finditer(raw[:start]))
            following = list(WORD.finditer(raw[end:]))
            if min(len(preceding), len(following)) < CONTEXT_WORDS:
                raise ValueError("Verification passage lost required context")
            before = raw[preceding[-CONTEXT_WORDS].start():start].strip()
            after = raw[end:end + following[CONTEXT_WORDS - 1].end()].strip()
            result.append({
                "author_id": author_id, "scene_id": excerpt["excerpt_id"], "original": raw[start:end],
                "context_before": before, "context_after": after,
                "metadata": {field: book[field] for field in
                             ("book_id", "genre", "era", "publication_year")},
                "source": book["source"], "rights": book["rights"],
                "source_digest": book["clean_sha256"],
            })
    return result


def coverage(registry_path=None):
    books = all_books("expanded", registry_path)
    additions = [b for b in books if "permissions" in b]
    base = [b for b in books if b["split"] == "reference_pool" and "permissions" not in b]
    counts = Counter(b["split"] for b in additions)
    catalog_path = _registry_path(registry_path).parent / "catalog.json"
    catalog = read_json(catalog_path)["books"] if catalog_path.is_file() else []
    added_ids = {b["book_id"] for b in additions}
    return {
        "reference_identity": reference_identity("expanded", registry_path),
        "frozen_reference_books": len(base),
        "frozen_modern_reference_books": sum(b["era"] == "modern" for b in base),
        "added_books": len(additions),
        "research_collection_books": len(base) + len(additions),
        "learning_books": len(base) + counts["reference_pool"],
        "verification_authors": len({_canonical(b["author"]) for b in additions
                                     if b["split"] == "verification" and
                                     all(b["permissions"][key] for key in ("remote_prompt", "reader_review"))}),
        "private_reserved_books": sum(b["split"] != "reference_pool" and
                                      not b["permissions"]["remote_prompt"] for b in additions),
        "local_only_learning_books": sum(b["split"] == "reference_pool" and
                                         not b["permissions"]["remote_prompt"] for b in additions),
        "added_authors": len({_canonical(b["author"]) for b in additions}),
        "added_by_role": {role: counts[role] for role in ROLES},
        "added_from_2020": sum(b["publication_year"] >= 2020 for b in additions),
        "expanded_proposer_books": sum(_profile_book(b, True) for b in additions),
        "target": [50, 100],
        "catalog_titles": len(catalog),
        "catalog_pending": sum(b["book_id"] not in added_ids for b in catalog),
        "genre_coverage_modern_learning": dict(Counter(
            b["genre"] for b in books if b["split"] == "reference_pool" and b["era"] == "modern")),
    }


def register_ready(registry_path=None):
    """Ingest explicitly reviewed local text + metadata pairs from the inbox.

    Metadata is separate from the planning catalog. A pending catalog entry
    cannot establish permissions or extraction quality for a book.
    """
    root = _registry_path(registry_path).parent
    inbox = root / "inbox"
    results, rejected = [], {}
    for path in sorted(inbox.glob("*.json")):
        try:
            metadata = read_json(path)
            if not isinstance(metadata, dict) or metadata.get("book_id") != path.stem:
                raise ValueError(f"Invalid ready metadata filename: {path.name}")
            source = inbox / f"{path.stem}.txt"
            if not source.is_file():
                continue
            if source.is_symlink() or path.is_symlink():
                raise ValueError("Inbox entries must be ordinary files")
            registered = register_book(metadata, source.read_text(encoding="utf-8"), registry_path)
            results.append(registered["book_id"])
        except (ValueError, OSError, KeyError) as exc:
            rejected[path.stem] = type(exc).__name__
    return {"registered_or_verified": results, "rejected": rejected}


def extract_epub(path, first, last):
    """Extract paragraph text from a user-selected inclusive EPUB spine range.

    This only produces a reviewable text file. Registration still needs an
    identified edition, permissions and an extraction quality review.
    """
    from pathlib import PurePosixPath
    from html.entities import html5
    import xml.etree.ElementTree as ET
    from urllib.parse import unquote
    from zipfile import ZipFile

    with ZipFile(path) as archive:
        if sum(info.file_size for info in archive.infolist()) > 250 * 1024 * 1024:
            raise ValueError("Unexpectedly large EPUB")
        container = ET.fromstring(archive.read("META-INF/container.xml"))
        package = container.find(".//{*}rootfile").get("full-path")
        opf = ET.fromstring(archive.read(package))
        items = {x.get("id"): x for x in opf.findall(".//{*}manifest/{*}item")}
        spine = [items.get(x.get("idref")) for x in opf.findall(".//{*}spine/{*}itemref")]
        if not 1 <= first <= last <= len(spine):
            raise ValueError(f"Select an EPUB spine range within 1–{len(spine)}")
        paragraphs = []
        for entry in spine[first - 1:last]:
            if entry is None:
                raise ValueError("Selected EPUB spine entry is missing")
            relative = unquote(entry.get("href").split("#")[0])
            filename = str(PurePosixPath(package).parent / relative)
            raw = archive.read(filename).decode("utf-8")
            # EPUB XHTML sometimes relies on named HTML entities outside the
            # five XML entities. Normalize those names to numeric references.
            def replace_entity(match):
                value = html5.get(match.group(1) + ";")
                return "".join(f"&#{ord(c)};" for c in value) if value else match.group()
            raw = re.sub(r"&([A-Za-z][A-Za-z0-9]+);", replace_entity, raw)
            doc = ET.fromstring(raw)
            body = doc.find(".//{*}body")
            if body is None:
                continue
            for tag in body.iter():
                if tag.tag.split("}")[-1] in ("p", "h1", "h2", "h3", "blockquote"):
                    # If a blockquote has nested paragraphs, take its individual
                    # paragraphs instead of duplicating their contents.
                    if tag.tag.endswith("blockquote") and tag.findall(".//{*}p"):
                        continue
                    value = " ".join("".join(tag.itertext()).split())
                    if value:
                        paragraphs.append(value)
        result = "\n\n".join(paragraphs) + "\n"
        return _clean_text(result)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, default=REGISTRY)
    commands = parser.add_subparsers(dest="command", required=True)
    importer = commands.add_parser("register", help="Import manually reviewed clean text")
    importer.add_argument("--metadata", required=True, type=Path)
    importer.add_argument("--clean-text", required=True, type=Path)
    extractor = commands.add_parser("extract-epub", help="Prepare an EPUB body range for review")
    extractor.add_argument("--epub", required=True, type=Path)
    extractor.add_argument("--first", required=True, type=int)
    extractor.add_argument("--last", required=True, type=int)
    extractor.add_argument("--output", required=True, type=Path)
    commands.add_parser("status", help="Count accepted books and authors without exposing their prose")
    commands.add_parser("register-ready", help="Ingest reviewed clean text and metadata pairs in the registry inbox")
    args = parser.parse_args(argv)
    if args.command == "register":
        book = register_book(read_json(args.metadata), args.clean_text.read_text(encoding="utf-8"), args.registry)
        print(f"Registered {book['book_id']} ({book['split']}; {book['clean_word_count']} words)")
    if args.command == "extract-epub":
        output = args.output.resolve()
        if output.is_relative_to(REFERENCES.resolve()) or output.is_relative_to(
                (REFERENCES.parent / "benchmark_data").resolve()):
            raise ValueError("Extract into the additive staging area, outside the frozen corpora")
        if output.exists():
            raise ValueError("Choose a new output path for the extraction")
        text = extract_epub(args.epub, args.first, args.last)
        write_atomic(output, text)
        print(f"Prepared {len(words(text))} words for review")
        return
    if args.command == "register-ready":
        result = register_ready(args.registry)
        print(json.dumps(result, indent=2))
    print(json.dumps(coverage(args.registry), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
