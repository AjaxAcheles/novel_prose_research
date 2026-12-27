"""Local source binding and a reversible sentence-addressed representation."""

import json
import re
from dataclasses import dataclass

from scripts.main4.common import RUN, encode, offline, require, sha
from scripts.research_cases import local

PIN = "60ba552f7368fd645646a3bc3db135db7c996c20d304e61cd743eca4d2d581b8"
SPLIT = re.compile(r'(?<=[.!?])\s+(?=[“"A-Z])')
LINE = re.compile(r"([1-9]\d{0,2})(?:-([1-9]\d{0,2}))?\|([^\r\n]*)")
ARMS = ("sparse_strict", "full_strict", "sparse_flexible", "full_flexible")


@dataclass(frozen=True)
class Unit:
    id: int
    paragraph: int
    start: int
    stop: int
    text: str


def units(draft):
    out = []
    for n, p in enumerate(re.finditer(r"[^\n]+", draft), 1):
        left = p.start()
        for m in SPLIT.finditer(draft, p.start(), p.end()):
            if re.search(r"\b(?:Dr|Mrs|Mr|St|Ms|[A-Z])\.$", draft[left : m.start()]):
                continue
            out.append(Unit(len(out) + 1, n, left, m.start(), draft[left : m.start()]))
            left = m.end()
        out.append(Unit(len(out) + 1, n, left, p.end(), draft[left : p.end()]))
    return out


def band(n):
    require(type(n) is int and 500 <= n <= 1500, "Outside supported draft length")
    return "short" if n < 750 else "medium" if n < 1100 else "long"


def sources():
    offline()
    manifest = local(RUN, "state/scenes.sha256").read_bytes()
    require(sha(manifest) == PIN, "Scene manifest drift")
    entries = {row[66:]: row[:64] for row in manifest.decode().splitlines()}
    require(len(entries) == 18, "Incomplete panel")
    scenes = {}
    for i in range(1, 7):
        sid = f"{i:02}"

        def get(filename, sid=sid):
            rel = f"controlled/scenes/{sid}/{filename}"
            data = local(RUN, rel).read_bytes()
            require(sha(data) == entries[rel], "Unregistered material")
            return data.decode().removesuffix("\n")

        prefix, draft, desc = get("prefix.txt"), get("draft.txt"), json.loads(get("contract.json"))
        require(
            900 <= len(prefix.split()) <= 1100 and all(draft.count(s) == 1 for s in desc["locks"]),
            "Prefix length or protected phrase",
        )
        require(
            len(desc["problems"]) == 2
            and desc["problems"][1][0] - desc["problems"][0][0] >= 2
            and desc["problems"][1][0] <= len(draft.split("\n\n")),
            "Indistinct targets",
        )
        require(band(len(draft.split())) == ("short", "medium", "long")[(i - 1) // 2], "Wrong band")
        scenes[sid] = {"prefix": prefix, "draft": draft, "contract": desc}
    return scenes


def numbered(draft):
    return [{"id": u.id, "p": u.paragraph, "text": u.text} for u in units(draft)]


def span(draft, start, end):
    rows = units(draft)
    require(type(start) is type(end) is int and 1 <= start <= end <= len(rows), "Invalid unit")
    left, r = rows[start - 1], rows[end - 1]
    return left.start, r.stop


def apply(draft, wire, *, meter=None):
    """Validate exact host addresses, order and grammar before assembling.

    The default is a deliberately tight UTF-8 wire cap for dry runs. A real
    deployment needs its verified model-token meter for the complete response.
    """
    require(type(wire) is str and len(wire) <= 2000, "Invalid patch stream")
    raw = encode({"text": wire})
    count = len(raw.encode()) if meter is None else meter(raw)
    require(type(count) is int and 0 < count <= 150, "Over budget or missing meter")
    if wire == "KEEP":
        return draft, []
    lines = wire.split("\n")
    require(1 <= len(lines) <= 3, "Too many or no patches")
    ops = []
    last = 0
    for line in lines:
        m = LINE.fullmatch(line)
        require(m, "Malformed patch")
        i, j = int(m[1]), int(m[2] or m[1])
        require(i > last and m[3] == m[3].strip(), "Overlapping, reordered or padded patch")
        lo, hi = span(draft, i, j)
        if not m[3]:
            if lo:
                lo = len(draft[:lo].rstrip())
            elif hi < len(draft):
                hi = len(draft) - len(draft[hi:].lstrip())
        require(
            (not ops or lo >= ops[-1][1]) and draft[lo:hi] != m[3], "Overlapping separator or echo"
        )
        ops.append((lo, hi, m[3]))
        last = j
    text = draft
    for lo, hi, t in reversed(ops):
        text = text[:lo] + t + text[hi:]
    require(text.strip() and text != draft, "Empty or unchanged composition")
    return text, ops


def locks_ok(scene, new):
    keys = scene["contract"]["locks"]
    if not all(new.count(k) == scene["draft"].count(k) == 1 for k in keys):
        return False
    return sorted(keys, key=new.index) == sorted(keys, key=scene["draft"].index)


def project(scene):
    c = scene["contract"]
    return {
        "context": scene["prefix"],
        "draft": scene["draft"],
        "outline": c["requirements"],
        "locks": c["locks"],
        "details": c["details"],
    }


# Smallest known source expression and its omission-only synthetic realization.
# Only the description enters an editor projection. These are host-side bindings.
DETAILS = {
    "The gloves are brown.": ("brown gloves", "gloves"),
    "The saucer is blue.": ("little blue saucer", "little saucer"),
    "The leaf is brown.": ("small brown leaf", "small leaf"),
    "The drop of water comes off the sleeve.": ("fall from his sleeve and land", "fall and land"),
    "The hole for the cotton is at the top of the key.": (
        "the hole in the top of it",
        "the hole in it",
    ),
    "The strip is narrow.": ("a narrow strip", "a strip"),
    "The loose coin stands between two boards.": (
        "standing on its edge in the narrow space between two of the boards",
        "standing on its edge",
    ),
    "The paintbrush is on the draining board.": (
        "a clean paintbrush that is lying on the draining board",
        "a clean paintbrush",
    ),
    "The formal dress is yellow.": ("good yellow dress", "good dress"),
    "The flour bag sits on the second shelf.": (
        "a bag of flour on the second shelf",
        "a bag of flour",
    ),
    "The sandwiches are triangular.": (
        "The sandwiches were cut into little triangles and there were",
        "There were",
    ),
    "The small hole is near the elbow of the left sleeve.": (
        "left sleeve near the elbow",
        "left sleeve",
    ),
}


def detail_binding(sc, n):
    require(type(n) is int and n in (1, 2), "Unknown permission")
    expression = sc["contract"]["details"][n - 1]
    before, after = DETAILS[expression]
    require(sc["draft"].count(before) == 1, "Unbound incidental description")
    return before, after
