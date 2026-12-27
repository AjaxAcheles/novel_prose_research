"""Paid reconstruction frontiers and precision-preserving control alternatives."""

import base64
from statistics import median

from scripts.main4 import editorial, expression, forms, operations, scenes
from scripts.main4.alignment import risks
from scripts.main4.measurement import EVIDENCE
from scripts.main4_redesign import codec as c
from scripts.main4_redesign.common import (
    check,
    controls,
    encode,
    freeze,
    old,
    require,
    sha,
    size,
)

SABLE = [
    (48, 1015, 1447),
    (50, 993, 1443),
    (79, 1251, 1962),
    (63, 1382, 1949),
    (116, 1908, 2952),
    (116, 2444, 3488),
]
SITES = {
    "01": [(4, 4, 5, 7), (11, 11, 15, 16)],
    "02": [(1, 2, 1, 4), (14, 14, 18, 19)],
    "03": [(5, 5, 7, 8), (18, 18, 25, 27)],
    "04": [(3, 3, 4, 6), (18, 18, 25, 26)],
    "05": [(5, 5, 7, 8), (21, 21, 28, 28)],
    "06": [(13, 13, 13, 14), (24, 24, 27, 28)],
}
LAYOUT = [
    ("He opened the mail. A ticket fell out.", "He opened the mail.\n\nA ticket fell out."),
    ("The rule said NO VISITORS", "The rule said “NO VISITORS”."),
    ("Wait for me.\r\nI ran.", "Wait for me.\n\nI ran."),
    ("Rain came, and stayed.", "Rain came. And stayed."),
    ("“You did it.” Mara smiled.", "“You did it.”\n\nMara smiled."),
    ("Anna left. Anna came back.", "Anna left. She came back."),
]


def shape(text):
    return {"bytes": size(text), "chars": len(text), "paragraphs": text.count("\n\n") + 1}


def framed(sc, source, mode, *, explicit):
    obj = {
        "prefix": sc["prefix"],
        "outline": sc["contract"]["requirements"],
        "locks": sc["contract"]["locks"],
        "details": sc["contract"]["details"],
    }
    inst = "Preserve compatible commitments and voice. Use KEEP if unsure. "
    if mode == "whole":
        inst += "Return the complete scene, including paragraph separators."
        obj["draft"] = source
    else:
        inst += (
            "Copy all untouched units verbatim. Emit ascending patches on the "
            + mode
            + " units. Each line is a three-hex-digit zero-based source start, three-hex-digit deletion count, "
            "a JSON string of inserted text and a final LF. Preserve separators. Source addresses never shift."
        )
        obj["draft"] = (
            [f"{i:03x}" + t for i, t in enumerate(c.units(source, mode))] if explicit else source
        )
    return size(forms.packet(inst, obj, forms.obj(text=forms.TXT)))


def measure(source, target, mode, cap, amount, ops):
    src = c.units(source, mode)
    wire = c.serialize(ops)
    require(size(wire) == amount, "Wire cost disagreement")
    require(
        c.apply(source, mode, wire, sha(source), cap=cap, expected=sha(target)) == target,
        "Failed serialization",
    )
    assembled, undo = c.transaction(source, mode, ops)
    require(assembled == target and c.undo(assembled, undo) == source, "Failed inverse")
    delta, binary = c.alternate(ops)
    require(c.unpack(delta) == c.unpack(binary, binary=True) == ops, "Other wire mismatch")
    payload = sum(size(x.text) for x in ops)
    escaped = sum(size(encode(x.text)) - 2 for x in ops)
    require(amount == escaped + 9 * len(ops), "Header accounting")
    deleted = sum(size("".join(src[x.start : x.start + x.count])) for x in ops)
    require(size(source) - deleted + payload == size(target), "Copy coverage")
    repeated = sum(
        1 for x in ops if x.count and source.count("".join(src[x.start : x.start + x.count])) > 1
    )
    return {
        "records": len(ops),
        "raw_insert": payload,
        "escapes": escaped - payload,
        "header": 9 * len(ops),
        "deleted": deleted,
        "copied": size(target) - payload,
        "raw_wire": amount,
        "json_wrapper": size({"text": wire}),
        "delta_array": size(delta),
        "varint_bytes": len(binary),
        "base64": len(base64.b64encode(binary)),
        "receipt_bytes": size(undo),
        "ambiguous_deleted_strings": repeated,
        "zero_width_insertions": sum(x.count == 0 for x in ops),
        "transaction_hash": sha(wire),
    }


def compare(sc, target, mode, source):
    x, y = c.units(source, mode), c.units(target, mode)
    front = c.bounded(x, y)
    return {
        "source_units": len(x),
        "target_units": len(y),
        "copy_floor": c.payload_floor(x, y),
        "indexed_input": framed(sc, source, mode, explicit=True),
        "implicit_input": framed(sc, source, mode, explicit=False),
        "costs": {
            k: measure(source, target, mode, None if k == "free_count" else int(k), amt, ops)
            for k, (amt, ops) in front.items()
        },
        "best_wire": c.serialize(front["free_count"][1]),
    }


def subset(sid, sc, broad):
    qa = sc["draft"].split("\n\n")
    qb = broad.split("\n\n")
    choices = []
    for n, (i, j, left, right) in enumerate(SITES[sid]):
        val = "\n\n".join(qb[left - 1 : right])
        if sid == "01" and n == 0:
            val = val[val.index("My first attempt") :]
        if sid == "04" and n == 1:
            val = qa[17].split(". ", 1)[0] + ".\n\n" + val
        require(EVIDENCE[sid][n][2] in val, "Missing targeted effect")
        choices.append((i, j, val))
    for i, j, val in reversed(choices):
        qa[i - 1 : j] = [val]
    out = "\n\n".join(qa)
    require(
        scenes.locks_ok(sc, out)
        and expression.QUOTES.findall(out) == expression.QUOTES.findall(sc["draft"]),
        "Subset exact lock or speech changed",
    )
    require(not risks(out) - risks(sc["draft"]), "Introduced mechanical seam")
    return out, choices


def study_case(sid, sc, compact, broad):
    text = sc["draft"]
    subset_text, chosen = subset(sid, sc, broad)
    automatic = operations.choose(
        operations.propose(text, sc["prefix"], tuple(sc["contract"]["locks"])), 3
    )
    prepared = operations.paint(text, automatic)
    require(scenes.locks_ok(sc, prepared), "Cleanup changed locks")
    inputs = framed(sc, text, "whole", explicit=False)
    details = {
        "source": shape(text),
        "whole_input": inputs,
        "hybrid_prepass": {
            "count": len(automatic),
            "after": sha(prepared),
            "bytes": size(prepared),
        },
        "illustrative_selection": [[a, b] for a, b, t in chosen],
        "variants": {},
    }
    for label, target in (("broad", broad), ("compact", compact), ("subset", subset_text)):
        obj = details["variants"][label] = {
            "target": shape(target),
            "whole_wire": size({"text": target}),
            "methods": {},
            "layout_only_possible": c.layout(text, target) is not None,
        }
        for mode in c.SHAPES if label != "subset" else ("attached",):
            obj["methods"][mode] = compare(sc, target, mode, text)
        obj["methods"]["hybrid"] = (
            compare(sc, target, "attached", prepared) if automatic else obj["methods"]["attached"]
        )
        if label == "compact":
            actual = encode({"text": editorial.PATCH[sid]})
            obj["prior_sparse"] = {
                "bytes": size(actual),
                "calls": 0,
                "regions": len(editorial.PATCH[sid].splitlines()),
                "input_bytes": size(old(f"controlled/packets/{sid}-writer-sparse_strict.json")),
            }
        if label == "broad":
            old_cost = old("illustrations/costs.json")[sid]["broad"]
            checked = expression.measures(sc, target)
            require(checked == old_cost, "Old cost drift")
            obj["relaxed_three"] = checked["min_new_bytes_by_intervals"][-1]
            obj["free_byte_subsequence"] = checked["new_bytes_unbounded"]
            obj["free_word_subsequence"] = checked["emitted_word_tokens_at_least"]
            obj["ratio_mixed_units"] = obj["relaxed_three"] / obj["free_byte_subsequence"]
            best = obj["methods"]["attached"]["costs"]["free_count"]
            require(
                (best["records"], best["raw_insert"] + best["escapes"], best["raw_wire"])
                == SABLE[int(sid) - 1],
                "Different tie or grammar",
            )
    return details, subset_text


def summarize(cases):
    out = {}
    for label in ("compact", "broad", "subset"):
        rows = [v["variants"][label] for v in cases.values()]
        methods = tuple(rows[0]["methods"])
        section = out[label] = {
            "raw_full": sum(r["target"]["bytes"] for r in rows),
            "framed_full": sum(r["whole_wire"] for r in rows),
            "full_with_input": sum(
                v["whole_input"] + v["variants"][label]["whole_wire"] for v in cases.values()
            ),
        }
        for mode in methods:
            vals = [r["methods"][mode] for r in rows]
            entries = {}
            for k in [*map(str, c.BUDGETS), "free_count"]:
                entries[k] = {
                    m: sum(v["costs"][k][m] for v in vals)
                    for m in vals[0]["costs"][k]
                    if m != "transaction_hash"
                }
                entries[k]["median_framed_output_saving"] = median(
                    1 - v["costs"][k]["json_wrapper"] / r["whole_wire"]
                    for v, r in zip(vals, rows, strict=True)
                )
                entries[k]["indexed_total"] = sum(
                    v["indexed_input"] + v["costs"][k]["json_wrapper"] for v in vals
                )
                entries[k]["implicit_total"] = sum(
                    v["implicit_input"] + v["costs"][k]["json_wrapper"] for v in vals
                )
            section[mode] = {"copy_floor": sum(v["copy_floor"] for v in vals), "frontier": entries}
    return out


def execute(verify=False):
    check()
    cases = {}
    for sid, sc, sm, br, _ in controls():
        cases[sid], sub = study_case(sid, sc, sm, br)
        freeze(f"representation/case-{sid}.json", cases[sid], verify)
        freeze(f"representation/subset-{sid}.txt", sub + "\n", verify)
    total = summarize(cases)
    layout = []
    for a, b in LAYOUT:
        wire = c.layout(a, b)
        if wire is not None:
            require(c.apply_layout(a, wire, sha(a)) == b, "Layout failed")
        layout.append(
            {
                "before": a,
                "after": b,
                "wire": wire,
                "exact": wire is not None,
                "wire_bytes": size(wire) if wire is not None else None,
                "meaning_checked": False,
            }
        )
    freeze("representation/layout.json", layout, verify)
    freeze("representation/summary.json", total, verify)
    return total


if __name__ == "__main__":
    results = execute()
    for k, v in results.items():
        print(k, v["raw_full"], v["framed_full"], v["full_with_input"])
        for name, r in v.items():
            if isinstance(r, dict):
                print(
                    name,
                    r["copy_floor"],
                    [
                        (b, c["records"], c["raw_wire"], c["json_wrapper"])
                        for b, c in r["frontier"].items()
                    ],
                )
