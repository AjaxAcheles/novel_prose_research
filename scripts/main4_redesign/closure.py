"""Independent and entwined neighbors, with controlled factual dependencies."""

import re

from scripts.main4 import alignment as al
from scripts.main4_redesign.common import check, freeze, require
from scripts.research_polish import STOP, tokens

# Each row has one unsafe change, a linked or a benign adjacent change and a free cleanup.
PAIRS = (
    (
        "Kai did not give Bo the key.",
        "Kai gave Bo the key.",
        "Bo waited at the gate.",
        "Bo turned the key.",
        "Bo was still at the gate.",
        "Bo remained at the gate.",
    ),
    (
        "The girl hoped to get a ticket.",
        "The girl got a ticket.",
        "Her hands were empty.",
        "She folded it twice.",
        "She stood beside the booth.",
        "She was standing by the booth.",
    ),
    (
        "Ivo had yet to move the plank.",
        "Ivo moved the plank.",
        "Nobody was on the far bank.",
        "A child crossed on it.",
        "Water dripped off the plank.",
        "Water dripped from the plank.",
    ),
    (
        "The window might be open.",
        "The window was open.",
        "Nell could not be sure.",
        "Nell knew it was.",
        "Nell smelled salt in the room.",
        "In the room Nell could smell salt.",
    ),
    (
        "Tara said Noel might be the pilot.",
        "Tara said Noel was the pilot.",
        "The identity was still in doubt.",
        "The question was settled.",
        "Tara had ordered a large tea.",
        "Tara had ordered a tea, large.",
    ),
    (
        "The seal belonged to Dev.",
        "The seal belonged to Ren.",
        "The owner, Dev, sat down.",
        "The owner, Ren, sat down.",
        "A lamp flickered beside the window.",
        "Beside the window a lamp flickered.",
    ),
)


def linked(a, b):
    def content(t):
        return set(tokens(t)) - STOP

    return bool(
        re.search(r"^(?:I|We|He|She|They|It|His|Her|Their)\b", b) or content(a) & content(b)
    )


def execute(verify=False):
    check()
    items = []
    for n, (a, x, b, y, d, z) in enumerate(PAIRS, 1):
        for dependency in (True, False):
            old, new = (b, y) if dependency else (d, z)
            source = (a, old, "Rae made a decision to stay.")
            revision = (x, new, "Rae decided to stay.")
            goal = (a, old if dependency else new, revision[2])
            inp = " ".join(source)
            out = " ".join(revision)
            p = al.plan(inp, out)
            first = {
                g["id"]
                for g in p["groups"]
                if any(
                    al.overlap(p["patches"][i][0], [0, len(a)])
                    or al.overlap(p["patches"][i][1], [0, len(x)])
                    for i in g["atoms"]
                )
            }
            grouped = al.assemble(inp, out, p, set(range(len(p["groups"]))) - first)
            outcomes = {
                "first": (a, new, revision[2]),
                "both": (a, old, revision[2]),
                "whole": source,
                "oracle": goal,
                "simple": (a, old if linked(x, new) else new, revision[2]),
                "old_groups": tuple(grouped["text"].split(". ")),
            }
            row = {
                "pair": n,
                "dependent": dependency,
                "evidence_first": True,
                "goals": goal,
                "source": source,
                "revision": revision,
                "outcomes": {},
            }
            for method, version in outcomes.items():
                if method == "old_groups":
                    version = tuple(s + "." if i < 2 else s for i, s in enumerate(version))
                valid = len(version) == 3 and all(
                    w in (u, v) for u, v, w in zip(source, revision, version)
                )
                clean = valid and version[0] == a and (not dependency or version[1] == old)
                row["outcomes"][method] = {
                    "safe": clean,
                    "exact": version == goal,
                    "unresolved": not valid,
                    "lost_independent": int(valid and not dependency and version[1] == old)
                    + int(valid and version[2] != revision[2]),
                    "whole": version == source,
                    "body": " ".join(version),
                }
            items.append(row)
    result = {
        method: {
            key: sum(r["outcomes"][method][key] for r in items)
            for key in ("safe", "exact", "unresolved", "lost_independent", "whole")
        }
        for method in items[0]["outcomes"]
    }
    require(result["oracle"]["exact"] == 12, "Expected goal")
    freeze("verifier/closure.json", {"totals": result, "items": items}, verify)
    return result


if __name__ == "__main__":
    print(execute())
