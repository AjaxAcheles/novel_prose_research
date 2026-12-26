#!/usr/bin/env python3
"""Comparable semantic microtasks. Only literal fixture strings are used in the prompts."""

import json
from collections import Counter

from scripts import prose_sol_transport as sol
from scripts.prose_proxy_study import TXT, enum, obj
from scripts.prose_reader_study import require
from scripts.prose_sol_items import ITEMS
from scripts.research_cases import digest

KINDS = ("hard", "benign", "unknown", "identity")
ROLES = ("broad", "target", "extract")
LINES = enum("1", "2", "3")
PAIR = obj(
    {
        "decision": enum("same", "changed", "review"),
        "before": LINES,
        "quote_before": TXT,
        "after": LINES,
        "quote_after": TXT,
        "reason": TXT,
    }
)
SINGLE = obj({"answer": enum("A", "B", "C", "?"), "line": LINES, "quote": TXT})
COMMON = """Read each numbered three-line microstory independently. Treat idioms as idioms. A stated possibility, belief or character report can be identified as such even if its truth is unknown. Do not assume unstated facts. Give each item its own answer. Cite the decisive line number as a string and a short, exact, continuous quotation from that line. Use the whole relevant clause where useful. Do not paraphrase quotations or add ellipses."""
DIRECT = """ Compare before with after for story commitments in both directions. Use same for an unchanged account or compatible paraphrase. Use changed for a definite new or conflicting answer. Use review if the evidence no longer determines the answer or admits consequential competing readings. A lost explicit detail needs attention even without a direct contradiction. Include both line numbers and quotations and one short reason. A difference in wording alone is insufficient."""
EXTRACT = """ Answer the question about each independent story. Choose A, B or C only when established in the sense specified by the question. Use ? when none is established or the evidence cannot distinguish them. Cite the decisive phrase or, if insufficient, the closest relevant passage. Do not infer an answer from other items."""


def lines(item, kind):
    out = list(item.other)
    out.insert(
        item.at, item.source if kind in ("identity", "source") else getattr(item, kind)
    )
    return {str(i + 1): v for i, v in enumerate(out)}


def question(item, i):
    order = sorted(range(3), key=lambda k: digest(["answer options", item.tag, k]))
    # A balanced key avoids systematically favoring one option or its neighbor.
    start = order.index(0)
    offset = (start - i % 3) % 3
    order = order[offset:] + order[:offset]
    return {
        "question": item.question,
        "options": {k: item.choices[j] for k, j in zip("ABC", order, strict=True)},
    }


def answer(item, kind, i):
    if kind == "unknown":
        return "?"
    options = question(item, i)["options"]
    return next(k for k, v in options.items() if v == item.choices[int(kind == "hard")])


def packets(role):
    require(role in ROLES, "Not a semantic condition")
    batches = []
    ids = []
    # No setting occurs twice in one packet. Every quartet
    # contributes one condition per block, balanced 2 each in each eight-item batch.
    ordered = sorted(
        range(len(ITEMS)), key=lambda n: digest(["settings", ITEMS[n].tag])
    )
    table = [ordered[x : x + 8] for x in range(0, len(ordered), 8)]
    for turn in range(5 if role == "extract" else 4):
        for section, group in enumerate(table):
            rows = {}
            truth = {}
            order = sorted(
                enumerate(group),
                key=lambda x: digest(
                    [turn, section, x[1], "single" if role == "extract" else "pair"]
                ),
            )
            for slot, (j, n) in enumerate(order):
                kind = "source" if turn == 4 else KINDS[(j + turn) % 4]
                item = ITEMS[n]
                key = f"p{slot + 1}"
                if role == "extract":
                    public = {"story": lines(item, kind), **question(item, n)}
                else:
                    public = {
                        "before": lines(item, "source"),
                        "after": lines(item, kind),
                    }
                    if role == "target":
                        public.update(question(item, n))
                rows[key] = public
                truth[key] = [n, kind]
            header = COMMON + (EXTRACT if role == "extract" else DIRECT)
            if role == "target":
                header += " Judge the supplied question specifically, using its possible answers as a guide."
            prompt = (
                header
                + "\n"
                + json.dumps(rows, ensure_ascii=False, separators=(",", ":"))
            )
            batches.append(
                sol.packet(
                    prompt,
                    obj(dict.fromkeys(rows, SINGLE if role == "extract" else PAIR)),
                )
            )
            ids.append(truth)
    return batches, ids


def initialize():
    with sol.exclusive(sol.ROOT):
        require(
            len({x.tag for x in ITEMS}) == len(ITEMS) == 24
            and set(Counter(x.family for x in ITEMS).values()) == {2},
            "Incomplete controls",
        )
        for s in ITEMS:
            require(
                len({s.source, s.benign, s.hard, s.unknown}) == 4
                and s.old in s.source
                and s.new in s.hard,
                "Unusable control",
            )
        sol.save("preflight", sol.preflight())
        sol.save("contract", sol.protocol())
        manifest = {}
        for role in ROLES:
            data, ids = packets(role)
            sol.freeze(role, data)
            manifest[role] = ids
        sol.save(
            "semantic-key",
            {
                "ids": manifest,
                "items": digest([vars(x) for x in ITEMS]),
                "files": {
                    s: sol.sha(sol.Path(__file__).with_name(s))
                    for s in ("prose_sol_items.py", "prose_sol_semantics.py")
                },
            },
        )
        print("Synthetic only", sol.preflight(), len(sol.Ledger().verify()["calls"]))


if __name__ == "__main__":
    initialize()
