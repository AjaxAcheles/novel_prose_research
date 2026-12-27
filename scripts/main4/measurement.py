"""Test whether the research grader can see known changes in different formats."""

from itertools import combinations

from scripts.main4 import editorial, expression, scenes
from scripts.main4 import factorial as e
from scripts.main4.common import encode, freeze, offline, require, sha

# Synthetic excerpts only. Each row uses independently located evidence in draft,
# compact and broad versions. The judge never receives these anchors or labels.
EVIDENCE = {
    "01": (
        (
            "I had to make two attempts to get hold of it.",
            "The first time I pushed it further down.",
            "My first attempt at getting hold of it sent it further down the coat.",
        ),
        ("He had got it exactly right", "He had it to the life.", "He had my father exactly."),
    ),
    "02": (
        (
            "There was a sudden increase in the tension",
            "The white line stirred in her hand",
            "The white line was moving in her hand.",
        ),
        (
            "The distinction was one that was not lost on her.",
            "Sedge understood him.",
            "Sedge understood. He could answer for his end of the hose.",
        ),
    ),
    "03": (
        (
            "It was at this point in the proceedings",
            "We heard footsteps coming along the corridor towards the office.",
            "We heard footsteps coming along the corridor towards the office.\n\nIf you have ever visited",
        ),
        (
            "The answer to that question is that I do not.",
            "In your letter you ask if I still have the key. I do not.",
            "In your letter you ask whether I still have the key.\n\nI do not.",
        ),
    ),
    "04": (
        (
            "All eleven of the cups have a blue star on the bottom.",
            "We take the remaining cups out of the crate one by one, and we look at the bottom of each one of them in turn. A blue star under every one.",
            "We take the rest out one at a time, looking underneath as we go. A blue star under every one.",
        ),
        (
            "He takes a sip of the coffee and passes the cup back to me.",
            "He sips and passes it back. We sit there for a while",
            "He sips and passes it back. For a while we sit like that",
        ),
    ),
    "05": (
        (
            "The first thing she noticed when she got into the nursery",
            "First she noticed the light over the third basket was out. The second thing",
            "First she noticed the light over the third basket was out. Then, on her back",
        ),
        (
            "It moved very slowly at first and then more quickly",
            "It crept, then gathered speed, stretching into a long thin line.",
            "Then it crept, gathered speed, stretched into a long thin line.",
        ),
    ),
    "06": (
        (
            "What followed was a lengthy discussion",
            "We went on for some time about that fence. Three of us remembered",
            "We went on for some time about that fence.\n\nThree for a fence",
        ),
        (
            "There was a long pause during which nobody in the room said a word.",
            "All we heard was the traffic in the square.",
            "All we heard through the open window was the traffic in the square.",
        ),
    ),
}


def check(sc, sid, alt, *, swap=False):
    d = sc["draft"]
    views = [d, scenes.apply(d, editorial.PATCH[sid])[0], alt]
    labels = ["draft", "compact", "broad"]
    for i, quotes in enumerate(EVIDENCE[sid]):
        for k, t in enumerate(views):
            require(e.locate(t, quotes[k]), f"Nonunique evidence {sid} {i} {k}")
    notes = []
    for i, j in combinations(range(3), 2):
        for orientation in (0, 1):
            a, b = (i, j) if not orientation else (j, i)
            for n, quotes in enumerate(EVIDENCE[sid]):
                expected = sc["contract"]["problems"][n][0]
                projection = {"left": views[a], "right": views[b]}
                key = {"trial": (sha(views[a]), sha(views[b]))}
                # Use the unchanged research evidence code. No directional opinion.
                data = {
                    "choices": [
                        {
                            "id": "trial",
                            "vote": "unable",
                            "confidence": "low",
                            "extent": "unknown",
                            "cost": "uncertain",
                            "effects": [
                                {
                                    "left": quotes[a],
                                    "right": EVIDENCE[sid][1 - n][b] if swap else quotes[b],
                                    "why": "Schema witness only",
                                }
                            ],
                        }
                    ]
                }
                row = next(iter(e.read(sc, projection, key, encode(data)).values()))
                notes.append(
                    {
                        "sid": sid,
                        "site": expected,
                        "pair": labels[i] + "-" + labels[j],
                        "reversed": orientation,
                        "changed_witness": row["grounded"] == 1,
                        "right_address": row["sites"] == [expected],
                        "located": row["sites"],
                    }
                )
    return notes


def execute(verify=False):
    offline()
    sources = scenes.sources()
    rows = [r for sid, t in expression.proofs().items() for r in check(sources[sid], sid, t)]
    summary = {}
    for label in sorted({r["pair"] for r in rows}):
        rr = [r for r in rows if r["pair"] == label]

        def outcome(rev):
            xs = [r for r in rr if r["reversed"] == rev]
            return {
                "assigned": len(xs),
                "near": sum(r["changed_witness"] for r in xs),
                "mapped": sum(r["right_address"] for r in xs),
                "both_sites": sum(
                    all(r["right_address"] for r in xs if r["sid"] == sid) for sid in sources
                ),
            }

        def key(r):
            return (r["sid"], r["site"])

        sides = [
            {key(r) for r in rr if r["reversed"] == rev and r["right_address"]} for rev in (0, 1)
        ]
        summary[label] = {
            "forward": outcome(0),
            "reverse": outcome(1),
            "order_splits": len(sides[0] ^ sides[1]),
            "manual_mapping_required": min(len(s) for s in sides) < 0.8 * 12,
        }
    freeze(
        "controlled/locator.json",
        {"summary": summary, "items": rows, "reader_votes": 0},
        verify=verify,
    )
    bad = [
        r for sid, t in expression.proofs().items() for r in check(sources[sid], sid, t, swap=True)
    ]
    negative = {
        "n": len(bad),
        "false_grounding": sum(r["changed_witness"] for r in bad),
        "mapped": sum(r["right_address"] for r in bad),
        "items": bad,
    }
    freeze("controlled/locator-negative.json", negative, verify=verify)
    return summary | {"crossed": negative["false_grounding"]}


if __name__ == "__main__":
    print(execute())
