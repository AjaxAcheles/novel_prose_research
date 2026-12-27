"""Block-local addresses, exact same-source pointers and held-work phrase tags."""

import json
import re
from collections import Counter

from scripts.main4 import alignment as al
from scripts.main4 import forms
from scripts.main4_redesign import codec as c
from scripts.main4_redesign.common import (
    RUN,
    check,
    controls,
    data,
    encode,
    freeze,
    require,
    size,
)


def dictionary(all_plans, held):
    occurrences = Counter(
        x.text for k, ops in all_plans.items() if k != held for x in ops if x.text
    )
    return sorted(
        (s for s, n in occurrences.items() if n >= 2 and size(encode(s)) > 3),
        key=lambda s: (-occurrences[s] * (size(encode(s)) - 3), s),
    )[:32]


def pointers(source, text):
    tokens = c.units(text)
    n = len(tokens)
    if not n:
        return None
    begin = next(
        (i for i, b in enumerate(source) if b == tokens[0] and source[i : i + n] == tokens), None
    )
    if begin is not None:
        return f"@{begin:03x}{n:03x}"
    return None


def wire(ops, source, table, *, copy=False):
    out = []
    for op in ops:
        choices = [encode(op.text)]
        if op.text in table:
            choices.append(f"#{table.index(op.text):02x}")
        if copy and size(choices[0]) > 7:
            pointer = pointers(source, op.text)
            if pointer:
                choices.append(pointer)
        out.append(f"{op.start:03x}{op.count:03x}" + min(choices, key=size) + "\n")
    return "".join(out)


def read(stream, src, table):
    require(not stream or stream.endswith("\n"), "Truncated")
    ops = []
    for line in stream.split("\n")[:-1]:
        require(re.fullmatch(r'[0-9a-f]{6}(?:".*"|#[0-9a-f]{2}|@[0-9a-f]{6})', line), "Bad record")
        code = line[6:]
        if code.startswith("@"):
            a, n = int(code[1:4], 16), int(code[4:], 16)
            require(n and a + n <= len(src), "Bad pointer")
            text = "".join(src[a : a + n])
        elif code.startswith("#"):
            i = int(code[1:], 16)
            require(i < len(table), "Bad tag")
            text = table[i]
        else:
            text = json.loads(code)
            require(encode(text) == code, "Bad literal")
        ops.append(c.Change(int(line[:3], 16), int(line[3:6], 16), text))
    return ops


def blocked(sc, table=(), copy=False):
    src = c.units(sc["draft"])
    blocks = [f"{i // 16:02x}:" + "".join(src[i : i + 16]) for i in range(0, len(src), 16)]
    datum = {
        "prefix": sc["prefix"],
        "outline": sc["contract"]["requirements"],
        "locks": sc["contract"]["locks"],
        "details": sc["contract"]["details"],
        "draft": blocks,
    }
    task = (
        "Preserve compatible commitments and voice. Use KEEP if unsure. Copy all untouched units verbatim. "
        "Each block contains 16 units except the last. A unit is a word or punctuation with leading space. "
        "Output ascending replacement lines. The first two hex digits identify a block, the third its "
        "zero-based unit position. Then three hex digits give the deletion length in units. Follow with "
        "an inserted JSON string and one LF. Addresses always refer to the source."
    )
    if copy:
        task += (
            " A payload @ with three start and three length hex digits copies exact source units."
        )
    if table:
        task += " A payload # with two hex digits gives a zero-based insert index."
        datum["insert_table"] = table
    return size(forms.packet(task, datum, forms.obj(text=forms.TXT)))


def execute(verify=False):
    check()
    cases = list(controls())
    detailed = []
    result = {}
    for variant in ("broad", "compact", "subset"):
        plans = {
            k: c.parse(
                data(f"representation/case-{k}.json")["variants"][variant]["methods"]["attached"][
                    "best_wire"
                ]
            )
            for k, *_ in cases
        }
        for sid, sc, compact, broad, _ in cases:
            a = sc["draft"]
            b = {
                "broad": broad,
                "compact": compact,
                "subset": (RUN / f"representation/subset-{sid}.txt").read_text().removesuffix("\n"),
            }[variant]
            src = c.units(a)
            table = dictionary(plans, sid)
            info = al.plan(a, b)
            row = {
                "case": sid,
                "target": variant,
                "records": len(plans[sid]),
                "atoms": len(info["patches"]),
                "heuristic_groups": len(info["groups"]),
                "catalog_size": len(table),
            }
            for method, book, pointer in (
                ("literal", [], False),
                ("pointer", [], True),
                ("vocabulary", table, False),
                ("both", table, True),
            ):
                stream = wire(plans[sid], src, book, copy=pointer)
                records = read(stream, src, book)
                require(records == plans[sid], "Changed action plan")
                exact, receipt = c.transaction(a, "attached", records)
                require(b == exact and c.undo(b, receipt) == a, "Failed indexed assembly")
                row[method] = {
                    "raw": size(stream),
                    "input": blocked(sc, book, pointer),
                    "framed": size({"text": stream}),
                    "copy": sum(line[6] == "@" for line in stream.split("\n")[:-1]),
                    "tags": sum(line[6] == "#" for line in stream.split("\n")[:-1]),
                }
            detailed.append(row)
        rows = [r for r in detailed if r["target"] == variant]
        result[variant] = {
            m: {k: sum(r[m][k] for r in rows) for k in rows[0][m]}
            for m in ("literal", "pointer", "vocabulary", "both")
        }
        result[variant]["counts"] = {
            k: sum(r[k] for r in rows) for k in ("records", "atoms", "heuristic_groups")
        }
    freeze("representation/block-index.json", {"summary": result, "cases": detailed}, verify)
    return result


if __name__ == "__main__":
    print(execute())
