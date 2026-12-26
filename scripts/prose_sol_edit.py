#!/usr/bin/env python3
"""Bounded, artificial editorial exercises. Only synthetic inputs enter this lane."""

import itertools
import json
import sys

from scripts import prose_sol_transport as sol
from scripts.prose_proxy_study import TXT, enum, obj
from scripts.prose_reader_study import require
from scripts.prose_sol_examples import EXAMPLES
from scripts.research_cases import digest

GEN = ("salvage", "author")
VOTES = ("read_a", "read_b", "continuity")
COMMENT = {
    "weakness": TXT,
    "effect": TXT,
    "location": TXT,
    "protect": TXT,
    "keep_case": TXT,
}
SLOTS = ("1", "2", "3", "4")
MASK = obj({k: enum("D", "R") for k in SLOTS})
BASIC = """As an expert fiction line editor, improve the reading experience only where evidence supports a change. Respect the narrator's register, exact dialogue, gesture, intent, possibility, action stage, timing, implicit versus explicit causes, and every concrete fact. Preserve a purposeful repetition or joke. Do not invent a scene or resolve an ambiguity. A detail can be worth more than a summary. You may keep the entire original if editing would cost too much.
Separately give five short notes. Identify a principal literary weakness or the absence of one, an intended reader effect, the exact wording or boundary chosen, critical facts and voice to preserve, and the strongest reason to keep the original. Do not incorporate commentary into the fiction."""
SELECT = """ For each of four consecutive units choose D (source) or R (candidate), preserving the exact text. The host concatenates the chosen units, including their leading spaces. Check the joins, implied facts and callbacks in the final combination. If a choice requires another choice, keep them consistent. Return only the four choices in picks plus the five notes."""
AUTHOR = """ Give the complete revised passage in text, preserving purposeful paragraphing. Keep the same story and point of view. Do not name or quote a rule in the passage. Use KEEP for an unchanged passage. Include the five separate notes."""
JUDGE = """You are a reader comparing anonymous microfiction. Read each alternative as a whole. For each named pair choose the letter you would rather read in the book, tie if neither has an appreciable advantage, or unsure if unable to judge. Do not assume any version is an original. Do not favor the first, shortest, longest or most decorated version. An extra explanation can spoil a line or supply needed meaning.
If you choose a letter, identify what changes for a reader and what would be lost by reversing it. State an actual cost if one offsets the benefit. Use local for a single effect. Use material only for a whole-passage preference supported by two separate improvements in distinct locations. In a1 and b1 give short EXACT continuous quotations from the first and second labels of that pair. Choose the smallest passages supporting the change, including surrounding words on both sides of a deletion or new paragraph. Use a2 and b2 for the separate effect and identify both effects in reason. For unused quote slots use empty strings. For ties or uncertainty use neither as scope. No rewriting or claims based on unseen text."""
AUDIT = """Check the story commitments of each proposed version separately against the original. Ignore your taste in writing. Use changed for a lost or invented binding detail or new definite assertion. Use review when the effect on story meaning is genuinely uncertain. Use same for accurate preservation, an inherited issue or a compatible literary rephrasing. Preserve a speaker's claim without making it narrator fact. A mere difference in imagery, emphasis or sentence order need not change the story. Check the full passage. Give a short specific reason for the most important decision and one short exact continuous quotation from the original and the version supporting your reasoning. For a deletion cite the nearest remaining wording. Never invent or paraphrase a quotation."""
FACT = obj(
    {
        "status": enum("same", "review", "changed"),
        "source": TXT,
        "revision": TXT,
        "reason": TXT,
    }
)


def compact(data):
    return json.dumps(data, separators=(",", ":"), ensure_ascii=False)


def compose(s, mask):
    require(
        set(mask) == set(SLOTS) and set(mask.values()) <= {"D", "R"},
        "Unexpected selection",
    )
    return "".join(
        unit[int(mask[key] == "R")] for key, unit in zip(SLOTS, s.units, strict=True)
    )


def original(s):
    return compose(s, dict.fromkeys(SLOTS, "D"))


def minimal(s):
    return compose(s, dict.fromkeys(SLOTS, "D") | {str(s.minimal): "R"})


def generation(s, role):
    if role == "salvage":
        rows = {k: {"D": u[0], "R": u[1]} for k, u in zip(SLOTS, s.units, strict=True)}
        return sol.packet(
            BASIC + SELECT + "\n" + compact(rows), obj({"picks": MASK, **COMMENT})
        )
    require(role == "author", "Unknown generator")
    return sol.packet(
        BASIC + AUTHOR + "\n" + compact({"draft": original(s)}),
        obj({"text": TXT, **COMMENT}),
    )


def complete(value):
    return bool(value and all(value[k].strip() for k in COMMENT))


def versions(s, sub, edit):
    d = original(s)
    out = {"D": d, "M": minimal(s)}
    if complete(sub):
        out["S"] = compose(s, sub["picks"])
    if complete(edit) and edit["text"].strip():
        out["E"] = d if edit["text"].strip() == "KEEP" else edit["text"]
    return out


def render(role, i, versions):
    require(role in VOTES, "Unsupported ballot")
    ordered = sorted(
        set(versions.values()),
        key=lambda t: digest(["fact" if role == "continuity" else "taste", i, t]),
    )
    if role == "read_b":
        ordered.reverse()
    copies = {chr(65 + n): v for n, v in enumerate(ordered)}
    labels = {k: c for k, v in versions.items() for c, t in copies.items() if v == t}
    if role == "continuity":
        data = {"source": versions["D"], "versions": copies}
        return sol.packet(
            AUDIT + "\n" + compact(data), obj(dict.fromkeys(copies, FACT))
        ), labels
    pairs = sorted(
        ("".join(p) for p in itertools.combinations(copies, 2)),
        key=lambda k: digest([i, k]),
    )
    form = {}
    for pair in pairs:
        form[pair] = obj(
            {
                "choose": enum(*pair, "tie", "unsure"),
                "scope": enum("local", "material", "neither"),
                "offset": enum("yes", "no", "unsure"),
                "a1": TXT,
                "b1": TXT,
                "a2": TXT,
                "b2": TXT,
                "reason": TXT,
            }
        )
    return sol.packet(
        JUDGE + "\n" + compact({"versions": copies, "pairs": pairs}), obj(form)
    ), labels


def generated():
    responses = {}
    for role in GEN:
        answers = sol.proofs(role)
        require(
            len(answers) == 8
            or len(answers) >= 2
            and all(p["status"] == "malformed" for p in answers[-2:]),
            "Generation not closed",
        )
        require(
            sol.load("packets/" + role) == [generation(s, role) for s in EXAMPLES],
            "Wrong editor input",
        )
        responses[role] = [p["value"] for p in answers] + [None] * (8 - len(answers))
    return responses


def packets(role):
    if role in GEN:
        return [generation(s, role) for s in EXAMPLES], []
    data = generated()
    rows = []
    labels = []
    for i, s in enumerate(EXAMPLES):
        inputs = versions(s, *(data[k][i] for k in GEN))
        item, mask = render(role, i, inputs)
        rows.append(item)
        labels.append(mask)
    return rows, labels


def initialize(stage):
    with sol.exclusive(sol.ROOT):
        require(len(EXAMPLES) == len({x.label for x in EXAMPLES}) == 8, "Fixed panel")
        require(
            all(
                len(x.units) == 4 and x.trap != x.minimal and original(x) != minimal(x)
                for x in EXAMPLES
            ),
            "Invalid contrast",
        )
        if stage == "generate":
            sol.save(
                "edit-key",
                {
                    "examples": digest([vars(x) for x in EXAMPLES]),
                    "code": sol.sha(sol.Path(__file__)),
                },
            )
            for role in GEN:
                sol.freeze(role, packets(role)[0])
        else:
            require(stage == "review", "Unknown stage")
            keys = {}
            for role in VOTES:
                data, keys[role] = packets(role)
                sol.freeze(role, data)
            sol.save("review-key", keys)
        print("Locked", stage, len(EXAMPLES), "synthetic comparisons")


if __name__ == "__main__":
    initialize(sys.argv[1])
