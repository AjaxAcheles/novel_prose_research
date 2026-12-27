"""Freeze a personal reading edition. No tools, requests, scoring or prose in logs."""

import argparse
import base64
import difflib
import json
import random
import re
import secrets

from scripts.main4.common import (
    AREA,
    MODULE,
    RUN,
    encode,
    freeze,
    offline,
    one,
    pinned,
    require,
    sha,
)
from scripts.research_cases import digest, local

PICKS = (
    ("Ana", 4, "base"),
    ("Marina", 66, "incumbent"),
    ("Akamba", 63, "base"),
    ("Tony", 72, "challenger"),
    ("René", 69, "base"),
    ("Nina", 14, "base"),
    ("Noah", 1, "hybrid"),
)
PINS = {
    "archive": "d42751d724afb19510e81001187433fb123eb519de452c9a55ba9e2fcfa45f09",
    "offline-reference": "2cb10fea5c6673d6851ea5792d8857e286e4f56f3af42e8a3e46c3db00547db3",
}
SIDES = ("A", "B")
BLIND = {
    "preference": ["A", "B", "equal", "unable"],
    "confidence": ["high", "medium", "low"],
    "meaning": ["same", "different", "unsure"],
    "familiar": ["no", "maybe", "yes"],
    "attention": ["voice", "rhythm", "clarity", "feeling", "interest", "event", "other", "none"],
}
REVIEW = {
    "effect": ["break", "texture", "compression", "positive", "neutral", "unsure"],
    "extent": ["local", "wider", "neither", "unsure"],
    "polish": ["yes", "no", "context"],
    "rewrite": ["yes", "no", "context"],
}
EXTRA = {
    "choose": ["draft", "full", "short", "equal", "unable"],
    "polish": REVIEW["polish"],
    "rewrite": REVIEW["rewrite"],
}


def checked(name):
    obj = json.loads(pinned(f"sol-calibration-01/{name}.json", PINS[name]))
    require(obj["receipt"] == digest(obj["content"]), "Mismatched prior wrapper")
    return obj["content"]


def source_copy(group, rows, n):
    loop = local(AREA, f"codex-sprint-01/campaigns/sprint-{n:06}/loop.json")
    w = json.loads(loop.read_bytes())["contract"]["watch"]
    signature = w["inputs"][w["tasks"].index(group)]
    candidates = [
        r for r in rows if r["edit"] == 0 and digest({"ai_draft": r["text"]}) == signature
    ]
    require(len({r["output"] for r in candidates}) == 1, "Unbound original")
    return candidates[0]


def cases():
    from scripts import prose_reader_study as prior
    from scripts.prose_sol_archive import demonstrations, undo
    from scripts.prose_sol_craft import TRIALS
    from scripts.prose_sol_examples import EXAMPLES

    archive = local(AREA, prior.ARCHIVE)
    groups, _ = prior.archive_rows(archive)
    primary, optional = [], []
    for story, n, arm in PICKS:
        row = one(
            r
            for rows in groups.values()
            for r in rows
            if (r["story"], r["n"], r["arm"]) == (story, n, arm)
        )
        group = row["task"]
        original = source_copy(group, groups[group], n)
        require(row["text"] != original["text"], "No contrast")
        primary.append(
            (
                {
                    "case": group,
                    "addresses": [original["receipt"], row["receipt"]],
                    "name": story,
                    "checkpoint": n,
                    "arm": arm,
                    "type": "exposed",
                },
                original["text"],
                row["text"],
                None,
            )
        )
    a, b = TRIALS[6].exception
    primary.append(({"case": "control7", "type": "exception"}, a, b, None))
    sketch = EXAMPLES[2]
    a = "".join(u[0] for u in sketch.units)
    b = "".join(u[int(i == sketch.minimal)] for i, u in enumerate(sketch.units, 1))
    require(a.split() == b.split() and a != b, "Layout changed wording")
    primary.append(({"case": "control3", "type": "layout"}, a, b, None))
    a = "".join(u[0] for u in EXAMPLES[0].units)
    phrase = " I meant it as a joke, and the joke was that my marriage was fragile."
    require(a.count(phrase) == 1, "Control drift")
    primary.append(
        (
            {"case": "control1", "type": "intent"},
            a,
            a.replace(phrase, ""),
            a.replace(phrase, " I meant it as a joke."),
        )
    )
    demos = demonstrations()
    require(demos == checked("archive")["demonstrations"], "Different comparator nomination")
    for row in checked("offline-reference")["cases"]:
        if row["diagnostics"]["veto"]:
            continue
        d = one(d for d in demos if d["group"] == row["task"])
        require(row["addresses"] == d["edits"], "Restoration addresses differ")
        for key, path in d["edits"].items():
            r = one(r for r in groups[d["group"]] if r["receipt"] == path)
            require(r["text"] == d["texts"][key], "Wrong receipt text")
            require(
                source_copy(d["group"], groups[d["group"]], r["n"])["text"] == d["texts"]["D"],
                "Source projection mismatch",
            )
        proof = json.loads(local(archive, d["edits"]["R"]).read_bytes())
        require(proof.pop("receipt") == digest(proof), "Broken receipt")
        a = d["texts"]["D"]
        restored = undo(a, d["texts"]["R"], proof["judge"]["story_audit"]["findings"]["introduced"])
        require(restored == row["restoration"], "Different restoration")
        # Check coverage and both joins, including separators. No fluency claim.
        edges = [0, 0]
        for unit in restored["units"]:
            require(edges == [unit[k][0] for k in ("D", "R")], "Noncontiguous source")
            edges = [unit[k][1] for k in ("D", "R")]
        require(edges == [len(a), len(d["texts"]["R"])], "Missing tail")
        require(len({a, d["texts"]["H"], restored["text"]}) == 3, "Repeated alternative")
        optional.append(
            (
                {
                    "case": d["group"],
                    "addresses": d["edits"],
                    "type": "recovery",
                    "name": d["name"],
                    "restored_units": restored["removed"],
                },
                d["texts"]["H"],
                restored["text"],
                a,
            )
        )
    require(
        len(primary) == 10
        and len(optional) == 4
        and len({r[0]["case"] for r in primary + optional}) == 14,
        "Panel size or independence mismatch",
    )
    return primary, optional


def delta(a, b):
    """Diff spans in Unicode code points. Whitespace remains addressable."""
    x, y = [re.findall(r"\s+|\w+|[^\w\s]", t) for t in (a, b)]

    def edges(tokens):
        p = [0]
        for t in tokens:
            p.append(p[-1] + len(t))
        return p

    left, r = edges(x), edges(y)
    require("".join(x) == a and "".join(y) == b, "Lost content")
    return [
        [left[i], left[j], r[k], r[m]]
        for tag, i, j, k, m in difflib.SequenceMatcher(None, x, y, autojunk=False).get_opcodes()
        if tag != "equal"
    ]


def bundle(panels, seed, demo=False):
    rng = random.Random(seed)
    entries, key, manifest = [], {}, []
    for block, panel in enumerate(panels):
        order = list(panel)
        rng.shuffle(order)
        positions = list(range(len(order)))
        rng.shuffle(positions)
        for idx, (record, left, right, other) in zip(positions, order, strict=True):
            ident = f"{rng.getrandbits(64):016x}"
            require(ident not in key and len({left, right}) == 2, "Aliased item")
            pair = dict(zip(SIDES, (left, right) if idx % 2 == 0 else (right, left), strict=True))
            source = other if block else left
            targets = list(SIDES) if block else [SIDES[1 - idx % 2]]
            reveal = {"source": source, "diffs": {v: delta(source, pair[v]) for v in targets}}
            if not block and other:
                reveal.update(extra=other, extraDiff=delta(source, other))
            opaque = base64.b64encode(encode(reveal).encode()).decode("ascii")
            entries.append({"id": ident, "block": block, **pair, "second": opaque})
            manifest.append(
                {
                    "id": ident,
                    "block": block,
                    **{s: sha(t) for s, t in pair.items()},
                    "stage2": sha(opaque),
                }
            )
            key[ident] = {
                **record,
                "target": SIDES[1 - idx % 2],
                "draft_sha256": sha(source),
                "extra": bool(other and not block),
                "block": block,
                "extra_sha256": sha(other) if other and not block else None,
            }
    edition = ("practice-" if demo else "paper-") + sha(encode(manifest))[:16]
    public = {
        "edition": edition,
        "items": entries,
        "blind": BLIND,
        "review": REVIEW,
        "extra": EXTRA,
    }
    return public, {"edition": edition, "items": manifest}, {"edition": edition, "keys": key}


def html(public):
    template = (MODULE / "reader.html").read_text()
    require(template.count("%%DECK%%") == 1, "Missing template slot")
    return template.replace(
        "%%DECK%%",
        encode(public).replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026"),
    )


def practice():
    sample = "Moss grew along the chipped rim.\n\nIn the morning the bowl was dry. “One,” he said."
    return bundle(
        (
            [
                ({"case": "toy"}, sample, sample.replace("morning", "evening"), sample + " 🌱"),
                ({"case": "two"}, sample, sample.replace("rim.\n\n", "rim. "), None),
            ],
            [
                ({"case": "test"}, sample + " A", sample + " B", sample),
                ({"case": "control"}, sample + " —", sample + " !", sample),
            ],
        ),
        1234,
        True,
    )


def build(verify):
    offline()
    secret = local(RUN, "reader/admin/seed.txt")
    if not verify and not secret.exists():
        freeze("reader/admin/seed.txt", secrets.token_hex(32) + "\n")
    seed = secret.read_text().strip()
    public, manifest, key = bundle(cases(), seed)
    assert all(
        sum(t["target"] == "B" for t in key["keys"].values() if t["block"] == b) == n
        for b, n in enumerate((5, 2))
    )
    for name, data in (
        ("admin/key.json", key),
        ("manifest.json", manifest),
        ("READ.html", html(public)),
    ):
        freeze(f"reader/{name}", data, verify=verify)
    print(
        "Verified 14 pairs, 14 distinct sources, balanced orientation, all exact joins and digests."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze", action="store_true")
    build(not parser.parse_args().freeze)
