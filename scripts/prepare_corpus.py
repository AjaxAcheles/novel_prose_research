#!/usr/bin/env python3
"""Prepare local novels and write a book-disjoint infilling benchmark.

Install with python3 -m pip install -r scripts/corpus-requirements.txt.
Run with python3 scripts/prepare_corpus.py [--excerpts 7]. The script performs
no network access. PDF input needs a text layer; it is processed in reading
order, with layout-based rules for margins, footnotes, and line wrapping.
Drop pending EPUBs at the paths printed in references/missing_epubs.txt and
rerun. Prepared, synced text can be verified and reused when raw is absent.
"""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
from itertools import accumulate
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
import unicodedata

from bs4 import BeautifulSoup
from ebooklib import epub
import pymupdf


WORD = re.compile(r"[^\W_]+(?:[’'\-][^\W_]+)*", re.UNICODE)
# Test Roman numerals separately so that words such as "civil" cannot match.
ROMAN = re.compile(r"^[IVXLCDM]{1,8}(?:[.:]\s|[.:]?$)")
CHAPTER = re.compile(
    r"\bchapter\s+\w|^letter\s+\d+\b|^the story (?:begun|continued|concluded) by\b",
    re.I,
)
FRAME = re.compile(r"^(?:prologue|proem|epilogue)\b", re.I)
PARATEXT = re.compile(
    r"^(?:(?:the |author[’']s |editor[’']s |translator[’']s )?"
    r"(?:preface|foreword|introduction|appendix|acknowledg[e]?ments|"
    r"(?:table of )?contents|(?:list of )?illustrations|bibliography|"
    r"index|footnotes|endnotes|dedication)\b|introductory note\b|"
    r"dedicatory epistle\b|note (?:to the|[A-Z][.:—])|"
    r"(?:author|editor|transcriber)[’']s notes?\b|about the (?:author|book)\b|"
    r"(?:the full )?project gutenberg\b|copyright\b)",
    re.I,
)
BREAK = re.compile(r"^(?:[\s*⁕⁂·•◆❦#~—–-]){3,}$")
END = re.compile(r"""[.!?…][”’"')\]]*$""")
END_MARKER = re.compile(r"^[\s*~—–-]*the end[.\s*~—–-]*$", re.I)
QUOTED = re.compile(
    r'''“[^”]+”|"[^"]+"|(?<!\w)‘.+?(?<!\s)’(?!\w)|(?<!\w)'[^']+?'(?!\w)'''
)
ARTIFACT = re.compile(
    r"^(?:\[?\s*copyright\b|\[illustration\b|all rights reserved\b|"
    r"transcribed (?:by|from)\b|produced by\b|\*\*\* (?:start|end) of\b|"
    r"\W*(?:chiswick|walter scott) press\b|next book:|end of book \d+:)",
    re.I,
)
DROP = (
    "nav, header:not(:has(h1, h2, h3, h4, h5, h6)), footer, figure, figcaption, aside, script, style, "
    ".pg-boilerplate, #pg-header, #pg-footer, .fig, .figcenter, .figleft, .figright, "
    ".caption, .toc, .copyright, .footnote, .footnotes, .endnote, .endnotes, .noteref, "
    ".fnanchor, .x-ebookmaker-pageno, .pagenum, .page-number, .transnote, "
    "[role=doc-footnote], [role=doc-noteref], [role=doc-endnotes], "
    "[role=doc-toc], [role=doc-pagebreak], a[title=back]"
)
SKIP_EPUB_TYPES = {
    "cover", "titlepage", "copyright-page", "toc", "loi", "footnote",
    "footnotes", "endnotes", "noteref", "pagebreak", "acknowledgments",
}
HEADINGS = {f"h{level}" for level in range(1, 7)}
TEXT_BLOCKS = {"p", "blockquote", "li", "pre", "td", "th", "div", "section"}
CONTEXT_WORDS = 1000
SPLITS = ("reference_pool", "benchmark_dev", "benchmark_test")
SCENE_TARGETS = {"benchmark_dev": 20, "benchmark_test": 8}
IDENTITY = ("book_id", "author", "title", "genre", "publication_year", "era")
OFFSET_CONVENTION = "Zero-based Unicode code points, start inclusive, end exclusive. Compare with excerpt TXT without its final newline."


@dataclass
class Section:
    heading: str
    eligible: bool
    paragraphs: list[list[str]]


@dataclass(frozen=True)
class Excerpt:
    start: int
    stop: int
    words: int
    dialogue: int
    heading: str
    boundary: str
    score: float


def normalize(text):
    text = unicodedata.normalize("NFC", text)
    return " ".join(text.replace("\u00ad", "").replace("\u200b", "").split())


def write_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and path.read_bytes() == text.encode("utf-8"):
        return
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=path.parent, delete=False) as out:
        temp = Path(out.name)
        try:
            out.write(text)
            out.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def write_json(path, value):
    write_text(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def html_events(path, *, strip_chapter_dedications=False, strip_epigraphs=False,
                chapter_heading_selector=None, chapter_per_document=False,
                story_documents=None, document_heading_selector=None,
                drop_selector=None):
    book = epub.read_epub(str(path), options={"ignore_ncx": True})
    spine = book.spine
    if story_documents:
        first, last = story_documents
        if not 1 <= first <= last <= len(spine):
            raise ValueError("EPUB story documents are outside the spine")
        spine = spine[first - 1:last]
    for item_id, linear in spine:
        item = book.get_item_with_id(item_id)
        if linear == "no" or not isinstance(item, epub.EpubHtml) or isinstance(item, epub.EpubNav):
            continue
        soup = BeautifulSoup(item.get_content(), "xml")
        body = soup.body
        if body is None:
            continue
        if set(body.get("epub:type", "").split()) & SKIP_EPUB_TYPES:
            continue
        if document_heading_selector and (heading := body.select_one(document_heading_selector)):
            title = normalize(heading.get_text())
            if re.match(r"^Book [IVXLCDM]+:", title):
                continue
            heading.name = "h1"
        for tag in body.find_all(True):
            if tag.parent and (
                set(tag.get("epub:type", "").split()) & SKIP_EPUB_TYPES
                or (strip_epigraphs and "epigraph" in tag.get("epub:type", "").split())
                or tag.get("role") in {"doc-backlink", "doc-footnote"}
            ):
                tag.decompose()
        for tag in body.select(f"{DROP}, {drop_selector}" if drop_selector else DROP):
            if tag.parent:
                tag.decompose()
        for tag in body.select('sup, a[href*="#footnote" i], a[href*="#fn" i]'):
            if tag.parent and re.fullmatch(r"\s*\[?\d+\]?\s*", tag.get_text()):
                tag.decompose()
        for tag in body.select(".letra img[alt], .dropcap img[alt]"):
            initial = tag["alt"].strip()
            if len(initial) == 1 and initial.isalpha():
                tag.parent.replace_with(initial)
        if strip_chapter_dedications:
            for chapter in body.select("div.chapter, div.section"):
                opening = chapter.find_all("p", recursive=False, limit=2)
                if opening and opening[0].get_text(strip=True).startswith("This chapter is dedicated to "):
                    for paragraph in opening:
                        paragraph.decompose()
        if chapter_heading_selector:
            for tag in body.select(chapter_heading_selector):
                text = normalize(tag.get_text())
                heading = text.strip("—– ")
                if ROMAN.fullmatch(heading) or FRAME.match(heading) or CHAPTER.match(heading):
                    tag.name = "h2"
                    tag.string = heading
                elif text.startswith("— ") and text.endswith(" —"):
                    tag.decompose()
        if chapter_per_document and (heading := body.find(HEADINGS)):
            yield "chapter", normalize(heading.get_text())
            heading.decompose()
            for tag in body.select('p[style*="text-align: center"]'):
                text = tag.get_text(" ", strip=True)
                if tag.find("a") and re.match(r"^(?:Next:|Previously\b|Back to Antimemetics Division Hub$)", text):
                    tag.decompose()
                elif text == "*":
                    tag.name = "hr"
        yield from walk_html(body)


def walk_html(container):
    for node in container.find_all(recursive=False):
        name = node.name
        classes = set(node.get("class", "").split())
        if name in HEADINGS or classes & HEADINGS or (name == "p" and "chapter" in classes):
            heading = normalize(" ".join(node.stripped_strings))
            if heading:
                yield "heading", heading
        elif name == "hr" or (
            classes & {"tb", "thoughtbreak", "scenebreak", "scene-break", "p2"}
            and not node.get_text(strip=True)
        ):
            yield "break", ""
        elif name in TEXT_BLOCKS and not node.find(TEXT_BLOCKS | HEADINGS | {"hr"}):
            for line_break in node.find_all("br"):
                line_break.replace_with("\u2028")
            lines = [normalize(line) for line in node.get_text().split("\u2028")]
            text = "\n".join(filter(None, lines))
            if text:
                yield "break" if BREAK.fullmatch(text) else "text", text
        elif name not in {"img", "svg"}:
            yield from walk_html(node)


def pdf_events(path, title, pages_to_read=None, numeric_chapters=False,
               indented_paragraphs=False):
    """Approximate paragraph and section boundaries in text-layer PDFs."""
    with pymupdf.open(path) as document:
        pages = []
        margin_counts = Counter()
        sizes = Counter()
        source = range(len(document)) if pages_to_read is None else range(pages_to_read[0] - 1, pages_to_read[1])
        for index in source:
            page = document[index]
            blocks = []
            for block in page.get_text("dict", sort=True, flags=pymupdf.TEXTFLAGS_TEXT)["blocks"]:
                lines = []
                for line in block.get("lines", []):
                    spans = [
                        span for span in line["spans"]
                        if not (span["flags"] & 1 and span["text"].strip().isdigit())
                    ]
                    text = normalize("".join(span["text"] for span in spans).replace("\x08", ""))
                    if not text:
                        continue
                    box = line["bbox"]
                    size = max(span["size"] for span in spans)
                    margin = box[1] < page.rect.height * 0.10 or box[3] > page.rect.height * 0.90
                    chapter_number = numeric_chapters and re.fullmatch(r"\d+\.", text)
                    key = (re.sub(r"\d+", "#", text.casefold())
                           if margin and len(text) < 100 and not chapter_number else "")
                    if key:
                        margin_counts[key] += 1
                    sizes[round(size)] += len(WORD.findall(text))
                    lines.append((text, box, size, key))
                if lines:
                    blocks.append(lines)
            pages.append((page.rect.height, blocks))

        if not sizes:
            raise ValueError("PDF has no extractable text layer")
        body_size = sizes.most_common(1)[0][0]
        repeated = {key for key, count in margin_counts.items() if count >= 3 or key == "#"}

        for page_index, (height, blocks) in enumerate(pages):
            lines = [
                row for block in blocks for row in block
                if not row[3] or row[3] not in repeated or CHAPTER.search(row[0])
            ]
            toc_rows = sum(bool(re.search(r"\.{2,}\s*\d+$", row[0])) for row in lines)
            if toc_rows >= 3 and toc_rows * 2 >= len(lines):
                continue
            if (
                pages_to_read is None and page_index < 3
                and any(row[0].casefold() == title.casefold() for row in lines)
                and not any(END.search(row[0]) for row in lines)
                and sum(len(WORD.findall(row[0])) for row in lines) < 50
            ):
                continue
            if lines:
                yield "page_break", ""
            if indented_paragraphs:
                blocks = [lines]  # PDF blocks can split a printed paragraph.
            for block in blocks:
                if not block:
                    continue
                paragraph = ""
                drop_cap = ""
                y1 = None
                left = min(row[1][0] for row in block)
                for text, (x0, y0, _, bottom), size, key in block:
                    if key in repeated and not CHAPTER.search(text):
                        continue
                    if y0 > height * .65 and size < body_size * .88:
                        continue
                    if indented_paragraphs and len(text) == 1 and text.isalpha() and size > body_size * 2:
                        drop_cap = text
                        continue
                    if drop_cap:
                        text = drop_cap + text
                        drop_cap = ""
                    short = len(text) < 110 and len(WORD.findall(text)) <= 12
                    heading = short and (
                        FRAME.match(text) or PARATEXT.match(text) or ROMAN.match(text)
                        or (numeric_chapters and re.fullmatch(r"\d+\.", text))
                        or (CHAPTER.match(text) and not END.search(text))
                        or size >= body_size * 1.25
                    )
                    if heading or BREAK.fullmatch(text):
                        if paragraph:
                            yield "text", paragraph
                            paragraph = ""
                        yield ("heading" if heading else "break"), text
                    else:
                        indent = x0 - left
                        starts_paragraph = (
                            body_size < indent < body_size * 3
                            if indented_paragraphs else indent > body_size
                        )
                        if paragraph and (y0 - y1 > body_size * .65 or starts_paragraph):
                            yield "text", paragraph
                            paragraph = ""
                        if paragraph.endswith("-") and text[0].islower():
                            paragraph = paragraph[:-1] + text
                        else:
                            paragraph = f"{paragraph} {text}".strip()
                    y1 = bottom
                if paragraph:
                    yield "text", paragraph


def read_sections(path, book):
    is_epub = path.suffix.lower() == ".epub"
    numeric_chapters = book.get("numeric_chapters", False)
    events = (
        html_events(path, strip_chapter_dedications=book.get("strip_chapter_dedications", False),
                    strip_epigraphs=book.get("strip_epigraphs", False),
                    chapter_heading_selector=book.get("chapter_heading_selector"),
                    chapter_per_document=book.get("chapter_per_document", False),
                    story_documents=book.get("epub_story_documents"),
                    document_heading_selector=book.get("epub_document_heading_selector"),
                    drop_selector=book.get("epub_drop_selector"))
        if is_epub else pdf_events(path, book["title"], book.get("pdf_story_pages"), numeric_chapters,
                                  book.get("pdf_indented_paragraphs", False))
    )
    frames = {heading.casefold() for heading in book.get("narrative_frames", [])}
    excluded_headings = {heading.casefold() for heading in book.get("excluded_headings", [])}
    sections = [Section("", True, [[]])]
    saw_narrative_heading = False
    retain = True
    page_start = False
    for kind, text in events:
        if kind == "page_break":
            page_start = True
            continue
        if kind in {"heading", "chapter"}:
            page_start = False
            frame = bool(FRAME.match(text) or text.casefold() in frames)
            narrative = kind == "chapter" or frame or bool(CHAPTER.search(text) or ROMAN.match(text)) or (
                numeric_chapters and bool(re.fullmatch(r"\d+(?:\.|\s+\S.*)?", text))
            )
            if narrative:
                if not saw_narrative_heading and is_epub:
                    sections.clear()  # discard title pages and unlabelled dedications
                saw_narrative_heading = True
                retain = True
                sections.append(Section(text, not frame, [[]]))
            elif PARATEXT.match(text) or text.casefold() in excluded_headings or END_MARKER.fullmatch(text):
                retain = False
            continue
        if not retain:
            continue
        if kind == "break":
            page_start = False
            if sections[-1].paragraphs[-1]:
                sections[-1].paragraphs.append([])
        elif END_MARKER.fullmatch(text) or text.startswith("THE END. THE WALTER SCOTT PRESS"):
            retain = False
        elif not ARTIFACT.match(text) and not re.fullmatch(
            r"\d{1,4}|\[\d+\]|\W*(?:book|part) \w+\W*", text, re.I
        ):
            text = re.sub(r"(?<=[\w.,;!?])\[\d{1,3}\]", "", text)
            if not re.match(r"^\[\d{1,3}\]\s", text):
                paragraphs = sections[-1].paragraphs[-1]
                if page_start and paragraphs and text[:1].islower() and not END.search(paragraphs[-1]):
                    previous = paragraphs[-1]
                    paragraphs[-1] = previous[:-1] + text if previous.endswith("-") else previous + " " + text
                else:
                    paragraphs.append(text)
                page_start = False
    return sections


def dialogue_words(text):
    if text.startswith("—"):
        return len(WORD.findall(text))
    return sum(len(WORD.findall(quote)) for quote in QUOTED.findall(text))


def choose_excerpts(sections, desired):
    paragraphs = [p for section in sections for scene in section.paragraphs for p in scene]
    word_offsets = list(accumulate((len(WORD.findall(p)) for p in paragraphs), initial=0))
    total_words = word_offsets[-1]
    candidates = []
    stop = 0
    for section in sections:
        for scene in section.paragraphs:
            offset = stop
            stop += len(scene)
            if not section.eligible or not scene:
                continue
            counts = [word_offsets[i + 1] - word_offsets[i] for i in range(offset, stop)]
            spoken = [dialogue_words(p) for p in scene]
            for start, opener in enumerate(scene):
                if word_offsets[offset + start] < CONTEXT_WORDS:
                    continue
                if start and not END.search(scene[start - 1]):
                    continue
                if start and len(WORD.findall(opener)) < 9:
                    continue
                words = dialogue = 0
                for end in range(start, len(scene)):
                    words += counts[end]
                    dialogue += spoken[end]
                    if words > 1500 or total_words - word_offsets[offset + end + 1] < CONTEXT_WORDS:
                        break
                    if words < 500 or dialogue > words * .60 or not END.search(scene[end]):
                        continue
                    at_start, at_end = start == 0, end == len(scene) - 1
                    score = (at_start + at_end) * 6 - abs(words - 925) / 300
                    score -= 2 if opener.startswith(("“", "—", '"')) else 0
                    if re.match(r"^(?:and|but|then|he|she|they|it|this|that|therefore)\b", opener, re.I):
                        score -= 1.5
                    if len(scene) > 1 and at_start and start != end:
                        score -= 1 if counts[0] < 12 else 0
                    boundary = "full section" if at_start and at_end else (
                        "one section boundary" if at_start or at_end else "paragraph boundaries"
                    )
                    candidates.append(Excerpt(offset + start, offset + end + 1, words,
                                              dialogue, section.heading, boundary, score))
    selected = []
    for index in range(desired):
        target = len(paragraphs) * (index + .5) / desired
        available = [
            item for item in candidates
            if all(item.stop <= other.start or item.start >= other.stop for other in selected)
        ]
        if not available:
            break
        picked = max(available, key=lambda item: item.score - abs(
            (item.start + item.stop) / 2 - target
        ) * (desired * 14 / len(paragraphs)))
        selected.append(picked)
    return paragraphs, sorted(selected, key=lambda item: item.start)


def prepare_book(root, book, desired):
    raw = root / book["raw_path"]
    if raw.suffix.lower() not in {".epub", ".pdf"}:
        raise ValueError("expected an EPUB or PDF file")
    sections = read_sections(raw, book)
    paragraphs, excerpts = choose_excerpts(sections, desired)
    if not paragraphs:
        raise ValueError("no body text found")
    clean = Path("clean_txt") / book["genre"] / raw.with_suffix(".txt").name
    clean_text = "\n\n".join(paragraphs) + "\n"
    char_offsets = list(accumulate((len(p) + 2 for p in paragraphs), initial=0))
    word_offsets = list(accumulate((len(WORD.findall(p)) for p in paragraphs), initial=0))
    write_text(root / clean, clean_text)

    excerpt_dir = root / "excerpts" / book["genre"]
    new_paths = set()
    records = []
    for index, item in enumerate(excerpts, start=1):
        base = excerpt_dir / f"{book['book_id']}__{index:02d}"
        char_start = char_offsets[item.start]
        char_end = char_offsets[item.stop] - 2
        before = word_offsets[item.start]
        after = word_offsets[-1] - word_offsets[item.stop]
        write_text(base.with_suffix(".txt"), clean_text[char_start:char_end] + "\n")
        metadata = {
            **{key: book[key] for key in IDENTITY},
            "excerpt_id": base.name,
            "clean_txt_path": clean.as_posix(),
            "char_start": char_start,
            "char_end": char_end,
            "word_count": item.words,
            "dialogue_ratio": round(item.dialogue / item.words, 4),
            "words_before": before,
            "words_after": after,
            "has_1000w_context": min(before, after) >= CONTEXT_WORDS,
            "section": item.heading,
            "boundary": item.boundary,
            "first_paragraph": item.start + 1,
            "last_paragraph": item.stop,
        }
        if "license_url" in book:
            metadata.update(title=book["title"], source=book["source"],
                            license_url=book["license_url"], license=book["rights"],
                            changes="Extracted from the cleaned book text with formatting normalized.")
        write_json(base.with_suffix(".json"), metadata)
        records.append({
            **metadata,
            "excerpt_path": base.with_suffix(".txt").relative_to(root).as_posix(),
            "excerpt_json_path": base.with_suffix(".json").relative_to(root).as_posix(),
        })
        new_paths.update((base.with_suffix(".txt"), base.with_suffix(".json")))
    for old in excerpt_dir.glob(f"{book['book_id']}__[0-9][0-9].*"):
        if old.suffix in {".txt", ".json"} and old not in new_paths:
            old.unlink()
    book.update(clean_path=clean.as_posix(), clean_txt_path=clean.as_posix(),
                clean_sha256=hashlib.sha256(clean_text.encode("utf-8")).hexdigest(),
                excerpt_count=len(excerpts), clean_word_count=word_offsets[-1], excerpts=records)
    if len(excerpts) < 5:
        raise ValueError(f"only {len(excerpts)} eligible excerpts")
    book["preparation_status"] = "prepared"
    book.pop("preparation_error", None)


def author_keys(book):
    return sorted({
        re.sub(r"[^\w]+", "", unicodedata.normalize("NFKC", name).casefold())
        for name in [book["author"], *book.get("additional_authors", []), *book.get("name_variants", [])]
    })


def validate_registry(corpus, previous_split):
    prior_books = {}
    prior_authors = {}
    for split in SPLITS:
        for book in previous_split.get(split, []):
            prior_books[book["book_id"]] = split
            prior_authors.update({key: split for key in author_keys(book)})
    paths = set()
    books = set()
    authors = dict(prior_authors)
    for book in corpus["books"]:
        year = book.get("publication_year") or book.get("first_published") or book.get("edition_year")
        if not isinstance(year, int):
            raise ValueError(f"{book['book_id']} has no publication year")
        book.update(publication_year=year, era="modern" if year >= 1980 else
                    "midcentury" if year >= 1925 else "classic")
        book_id = book["book_id"]
        genre = book["genre"]
        raw = Path(book["raw_path"])
        if not re.fullmatch(r"[a-z0-9-]+", book_id) or not re.fullmatch(r"[a-z0-9-]+", genre):
            raise ValueError(f"Invalid book ID or genre: {book_id}")
        if raw.parts[:2] != ("raw", genre) or len(raw.parts) != 3 or raw.suffix.lower() not in {".epub", ".pdf"}:
            raise ValueError(f"Invalid raw path: {raw}")
        if book_id in books or raw in paths:
            raise ValueError(f"Duplicate book ID or raw path: {book_id}")
        split = book.setdefault("split", "reference_pool")
        if split not in SPLITS or prior_books.get(book_id, split) != split:
            raise ValueError(f"Invalid or changed split for {book_id}: {split}")
        for author in author_keys(book):
            if authors.setdefault(author, split) != split:
                raise ValueError(f"Author crosses splits: {book['author']}")
        books.add(book_id)
        paths.add(raw)


def audit_prepared_book(root, book):
    clean_file = root / book["clean_txt_path"]
    clean_bytes = clean_file.read_bytes()
    if hashlib.sha256(clean_bytes).hexdigest() != book["clean_sha256"]:
        raise ValueError("clean text checksum mismatch")
    clean = clean_bytes.decode("utf-8")
    paragraphs = clean.removesuffix("\n").split("\n\n")
    char_offsets = list(accumulate((len(p) + 2 for p in paragraphs), initial=0))
    word_offsets = list(accumulate((len(WORD.findall(p)) for p in paragraphs), initial=0))
    if word_offsets[-1] != book["clean_word_count"] or len(book["excerpts"]) != book["excerpt_count"]:
        raise ValueError("clean word count or excerpt count disagrees with the manifest")
    previous_end = 0
    digests = set()
    for row in book["excerpts"]:
        text = (root / row["excerpt_path"]).read_text(encoding="utf-8").removesuffix("\n")
        meta = json.loads((root / row["excerpt_json_path"]).read_text(encoding="utf-8"))
        first = row["first_paragraph"] - 1
        last = row["last_paragraph"]
        start, end = row["char_start"], row["char_end"]
        before, after = word_offsets[first], word_offsets[-1] - word_offsets[last]
        digest = hashlib.sha256(normalize(text).encode("utf-8")).hexdigest()
        if (
            any(row[key] != value for key, value in meta.items())
            or any(row[key] != book[key] for key in (*IDENTITY, "clean_txt_path"))
            or not 0 <= previous_end <= first < last <= len(paragraphs)
            or (start, end) != (char_offsets[first], char_offsets[last] - 2)
            or clean[start:end] != text or digest in digests
            or not 500 <= row["word_count"] == word_offsets[last] - before <= 1500
            or (before, after) != (row["words_before"], row["words_after"])
            or not row["has_1000w_context"] or min(before, after) < CONTEXT_WORDS
            or row["dialogue_ratio"] != round(sum(dialogue_words(p) for p in paragraphs[first:last])
                                               / row["word_count"], 4)
        ):
            raise ValueError(f"invalid or duplicate excerpt: {row['excerpt_id']}")
        previous_end = last
        digests.add(digest)
    return digests


def select_benchmark_scenes(books, limit):
    seed = "novel-prose-infilling-v1:"
    candidates = [row for book in books if book["era"] == "modern" for row in book["excerpts"]]
    genres = Counter()
    authors = Counter()
    selected = []
    while candidates and len(selected) < limit:
        row = min(candidates, key=lambda item: (
            genres[item["genre"]], authors[item["author"]],
            {"full section": 0, "one section boundary": 1}.get(item["boundary"], 2),
            hashlib.sha256((seed + item["excerpt_id"]).encode()).hexdigest(),
        ))
        candidates.remove(row)
        genres[row["genre"]] += 1
        authors[row["author"]] += 1
        selected.append(dict(row))
    return selected


def make_split(books, previous):
    groups = {split: [] for split in SPLITS}
    for book in sorted(books, key=lambda b: (b["genre"], b["book_id"])):
        groups[book["split"]].append(book)
    reference_cells = defaultdict(list)
    for book in groups["reference_pool"]:
        reference_cells[book["era"], book["genre"]].append(book["book_id"])
    result = {
        "schema_version": 1,
        "offset_convention": OFFSET_CONVENTION,
        "minimum_context_words_each_side": CONTEXT_WORDS,
        "selection_policy": "Modern only. Prefer genre and author balance, then scene boundaries and stable SHA-256 order.",
        "reference_policy": "Only use reference_pool books. Match both era and genre. An empty list means no eligible style references.",
        "scene_targets": SCENE_TARGETS,
    }
    for split, items in groups.items():
        result[split] = [
            {key: b[key] for key in (*IDENTITY, "clean_txt_path", "clean_sha256", "excerpt_count")}
            | {key: b[key] for key in ("additional_authors", "name_variants") if key in b}
            for b in items
        ]
    for split, key in (("benchmark_dev", "dev_excerpts"), ("benchmark_test", "test_excerpts")):
        if previous.get("scene_targets_met"):
            if result[split] != previous[split]:
                raise ValueError(f"Frozen {split} books changed")
            current = {row["excerpt_id"]: row for book in groups[split] for row in book["excerpts"]}
            result[key] = []
            for frozen in previous[key]:
                record = {key: value for key, value in frozen.items() if key != "reference_book_ids"}
                if current.get(record["excerpt_id"]) != record:
                    raise ValueError(f"Frozen {split} excerpt changed: {record['excerpt_id']}")
                result[key].append(record)
        else:
            result[key] = select_benchmark_scenes(groups[split], SCENE_TARGETS[split])
        for row in result[key]:
            row["reference_book_ids"] = reference_cells[row["era"], row["genre"]]
    result["scene_targets_met"] = all(
        len(result[key]) == SCENE_TARGETS[split]
        for split, key in (("benchmark_dev", "dev_excerpts"), ("benchmark_test", "test_excerpts"))
    )
    missing_reference_cells = {
        (row["era"], row["genre"]) for key in ("dev_excerpts", "test_excerpts")
        for row in result[key] if not row["reference_book_ids"]
    }
    result["missing_reference_cells"] = [
        {"era": era, "genre": genre} for era, genre in sorted(missing_reference_cells)
    ]
    return result


def verify_local_edition(path, book):
    """Catch an unrelated EPUB placed at the name of a pending book."""
    if path.suffix.lower() != ".epub":
        return
    edition = epub.read_epub(str(path), options={"ignore_ncx": True})
    def metadata_tokens(value):
        normalized = unicodedata.normalize("NFKC", value).casefold()
        return " ".join(WORD.findall(normalized.replace("’", "'").replace("&", " and ")))
    titles = [metadata_tokens(title) for title, _ in edition.get_metadata("DC", "title")]
    creators = {
        token for name, _ in edition.get_metadata("DC", "creator")
        for token in metadata_tokens(name).split()
    }
    author_names = [book["author"], *book.get("name_variants", [])]
    if (not any(metadata_tokens(book["title"]) in title for title in titles)
            or not any(set(metadata_tokens(name).split()) <= creators for name in author_names)):
        raise ValueError("EPUB title or creator does not match the manifest")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--references", type=Path,
                        default=Path(__file__).resolve().parents[1] / "references")
    parser.add_argument("--excerpts", type=int, choices=range(5, 11), default=7,
                        metavar="5–10")
    args = parser.parse_args()
    root = args.references
    manifest = root / "manifest.json"
    split_path = root / "split_manifest.json"
    corpus = json.loads(manifest.read_text(encoding="utf-8"))
    previous = json.loads(split_path.read_text(encoding="utf-8")) if split_path.exists() else {}
    validate_registry(corpus, previous)
    frozen_books = {
        b["book_id"]: b["clean_sha256"]
        for split in ("benchmark_dev", "benchmark_test") for b in previous.get(split, [])
        if previous.get("scene_targets_met")
    }
    if frozen_books.keys() - {book["book_id"] for book in corpus["books"]}:
        raise ValueError("A frozen benchmark book is missing from the corpus registry")
    corpus.update(schema_version=2, offset_convention=OFFSET_CONVENTION,
                  minimum_context_words_each_side=CONTEXT_WORDS)
    failures = []
    pending = []
    prepared = []
    clean_digests = set()
    excerpt_digests = set()
    for book in corpus["books"]:
        raw = root / book["raw_path"]
        if not raw.is_file() and not book.get("clean_sha256"):
            book.update(download_status="awaiting_local_epub", preparation_status="pending")
            pending.append(book["raw_path"])
            continue
        try:
            if raw.is_file():
                raw_digest = hashlib.sha256(raw.read_bytes()).hexdigest()
                if book.get("raw_sha256") and book["raw_sha256"] != raw_digest:
                    raise ValueError("raw edition checksum changed")
                if not book.get("raw_sha256"):
                    verify_local_edition(raw, book)
                    book.setdefault("download_method", "User-supplied local edition")
                book.update(raw_sha256=raw_digest, download_status="fetched")
                if book["book_id"] not in frozen_books:
                    prepare_book(root, book, args.excerpts)
            if book["book_id"] in frozen_books and book.get("clean_sha256") != frozen_books[book["book_id"]]:
                raise ValueError("frozen clean text checksum changed")
            digests = audit_prepared_book(root, book)
            if book["clean_sha256"] in clean_digests or digests & excerpt_digests:
                raise ValueError("duplicate clean book or excerpt from another book")
        except Exception as error:
            book.update(preparation_status="failed", preparation_error=str(error))
            failures.append(f"{book['title']} — preparation failed: {error}")
        else:
            book["preparation_status"] = "prepared"
            book.pop("preparation_error", None)
            prepared.append(book)
            clean_digests.add(book["clean_sha256"])
            excerpt_digests.update(digests)

    registered = {(book["genre"], book["book_id"]) for book in corpus["books"]}
    outputs = root / "excerpts"
    stems = {p.with_suffix("") for p in outputs.glob("*/*") if p.suffix in {".json", ".txt"}}
    for stem in sorted(stems):
        if ((stem.parent.name, stem.name.rsplit("__", 1)[0]) not in registered
                or not stem.with_suffix(".txt").is_file() or not stem.with_suffix(".json").is_file()):
            failures.append(f"Unregistered or unpaired artifact: {stem.relative_to(root)}")
    result = make_split(prepared, previous)
    result["verification_errors"] = failures
    result["ready_for_infilling"] = result["scene_targets_met"] and not failures
    result["ready_for_same_genre_style_scoring"] = (
        result["ready_for_infilling"] and not result["missing_reference_cells"]
    )
    write_json(manifest, corpus)
    write_json(split_path, result)
    write_text(root / "missing_epubs.txt", "".join(f"{path}\n" for path in sorted(pending)))

    counts = Counter((book["genre"], book["era"]) for book in prepared)
    pending_counts = Counter(b["genre"] for b in corpus["books"] if b["preparation_status"] == "pending")
    print("| Genre | Classic | Midcentury | Modern | Awaiting EPUB |")
    print("|---|---:|---:|---:|---:|")
    eras = ("classic", "midcentury", "modern")
    for genre in sorted({book["genre"] for book in corpus["books"]}):
        row = [counts[genre, era] for era in eras] + [pending_counts[genre]]
        print(f"| {genre} | " + " | ".join(map(str, row)) + " |")
    print("\n| Split | Books | Modern books | Benchmark scenes |")
    print("|---|---:|---:|---:|")
    for name, key in zip(SPLITS, ("", "dev_excerpts", "test_excerpts"), strict=True):
        items = result[name]
        modern = sum(book["era"] == "modern" for book in items)
        print(f"| {name} | {len(items)} | {modern} | {len(result[key]) if key else '—'} |")
    print(f"\nContext-qualified excerpts: {sum(book['excerpt_count'] for book in prepared)}")
    print(f"Benchmark scene targets met: {result['scene_targets_met']}")
    print(f"Missing EPUBs: {len(pending)} (see references/missing_epubs.txt)")
    for failure in failures:
        print(f"- {failure}")
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
