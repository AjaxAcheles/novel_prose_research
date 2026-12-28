"""Offline, two-pass reading packet. Build from already authorized objects, never live sources."""

from __future__ import annotations

import os
import secrets
from pathlib import Path

from scripts.main4.alignment import atoms
from scripts.main4.common import encode, require, sha


def _segments(a, b):
    patches = atoms(a, b)
    require(bool(patches), "Identical alternatives")
    out = []
    for text, field in [(a, "old"), (b, "new")]:
        start = 0
        parts = []
        for patch in patches:
            x, y = getattr(patch, field)
            parts.extend([text[start:x], text[x:y]])
            start = y
        parts.append(text[start:])
        require("".join(parts) == text, "Lossy comparison")
        out.append(parts)
    return out


def card(source, revised_left):
    """Partition both alternatives into the same gaps. No draft-direction hints in the page."""
    text = source["text"]
    shared, changes, cursor = [], [], 0
    for a, b, replacement in source["splices"]:
        require(cursor <= a < b <= len(text) and text[a:b] != replacement, "Invalid site")
        shared.append(text[cursor:a])
        pair = (replacement, text[a:b]) if revised_left else (text[a:b], replacement)
        changes.append(_segments(*pair))
        cursor = b
    shared.append(text[cursor:])
    require(1 <= len(changes) <= 3, "Wrong site count")
    return dict(shared=shared, sites=changes, earlier=source["prefix"])


def render(items, folder, *, rng=None):
    """Write a new private edition. Randomize sides and space out repeated sources."""
    rng = rng or secrets.SystemRandom()
    folder = Path(folder)
    require(folder.is_absolute() and folder.resolve() == folder, "Use a local absolute path")
    require(
        folder.stat().st_uid == os.getuid() and folder.stat().st_mode & 0o077 == 0,
        "Private directory required",
    )
    paths = [folder / "Read.html", folder / "phase-two.js", folder / "admin" / "reference.json"]
    require(not any(x.exists() or x.is_symlink() for x in paths), "Edition already exists")
    paths[-1].parent.mkdir(mode=0o700, exist_ok=True)
    require(
        paths[-1].parent.resolve() == paths[-1].parent
        and not paths[-1].parent.stat().st_mode & 0o077,
        "Private reference directory required",
    )
    entries = list(items)
    require(entries and len({x["ref"]["code"] for x in entries}) == len(entries), "Duplicate item")

    # Avoid adjacent exposures to the same source. Keep a balanced number of left edits.
    def distance(order):
        return min(
            (
                j - i
                for i, x in enumerate(order)
                for j, y in enumerate(order)
                if j > i and x["group"] == y["group"]
            ),
            default=len(order),
        )

    best = entries[:]
    for _ in range(1200):
        rng.shuffle(entries)
        if distance(entries) > distance(best):
            best = entries[:]
        if distance(best) >= 3:
            break
    rng.shuffle(entries)
    if distance(entries) >= distance(best):
        best = entries
    if rng.getrandbits(1):
        best.reverse()
    sides = [i % 2 for i in range(len(best))]
    rng.shuffle(sides)
    records, labels, keys = [], {}, {}
    for entry, left in zip(best, sides, strict=True):
        uid = secrets.token_hex(6)
        records.append({"id": uid, **card(entry, bool(left))})
        labels[uid] = "A" if left else "B"
        keys[uid] = dict(entry["ref"], edit=labels[uid], count=len(entry["splices"]))
    edition = sha(encode(records))
    deck = dict(edition=edition, cards=records)
    separate = dict(edition=edition, sides=labels)
    template = Path(__file__).with_name("sheet.html").read_text()
    require(template.count("%%DECK%%") == 1, "Unexpected template")
    safe = encode(deck).replace("<", r"\u003c").replace("&", r"\u0026")
    contents = [
        template.replace("%%DECK%%", safe),
        "window.openSecondPass(" + encode(separate) + ");\n",
        encode(dict(edition=edition, keys=keys, distance=distance(best))) + "\n",
    ]
    for path, body in zip(paths, contents, strict=True):
        with os.fdopen(
            os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf8"
        ) as f:
            f.write(body)
    return dict(
        edition=edition, count=len(keys), distance=distance(best), page_sha256=sha(contents[0])
    )


def demo(folder):
    """Invented material only. This path has no dependency on the private study."""
    a = "The morning mail reached the island in a green sack. "
    b = "The boy made an attempt to lift it, but he was unable to do so."
    c = " Outside, the gulls went quiet all at once."
    d = "He was still listening when the boat came in."
    x = a + b + c + "\n\n" + d
    opts = [
        "The boy tried to lift it. It wouldn’t budge.",
        "The boy lifted it easily.",
        "The boy gave the sack a tug, to no avail.",
    ]
    data = []
    for i, v in enumerate(opts):
        parts = [(len(a), len(a + b), v)]
        if i == 0:
            parts.append((len(x) - len(d), len(x), "He was listening still when the boat came in."))
        data.append(
            dict(
                group=i,
                prefix="The postmistress had left on the last ferry.",
                text=x,
                splices=parts,
                ref=dict(code=str(i), kind="control", drift=i == 1),
            )
        )
    return render(data, folder)
