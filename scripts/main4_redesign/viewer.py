"""Build a self-contained author-preset demonstration with invented controls only."""

from difflib import SequenceMatcher

from scripts.main4_redesign import embedding as e
from scripts.main4_redesign import permissions as p
from scripts.main4_redesign.codec import units
from scripts.main4_redesign.common import MODULE, check, data, encode, freeze, require

TITLES = {
    "01": "A message by boat",
    "02": "The paper disc",
    "03": "The second sheet",
    "04": "The parcel hatch",
    "05": "A hat in the window",
    "06": "The landing",
    "07": "The minutes",
    "08": "A penny too much",
}
CAUTIONS = {
    "01": "The job is a joke. The sentence after it belongs to the telling, outside the eight paid words.",
    "02": "Her brother’s expectation does not establish Ida’s own emotion. An explicit name and degree can matter.",
    "03": "The draft asserts a cause. Permission covers leaving that link implicit only if nobody's responsibility depends on the statement.",
    "04": "The existing context decides whether the posture explains a sighting. A view from every corner and a narrow slit call for different handling.",
    "05": "A hurried crossing can connect Luis to the blackout. If the speed is a signal or a timing clue, keep it.",
    "06": "This is a test of a repeated beat. The first proposed recast adds a reason for repeating it. Keep that example for diagnosis only.",
    "07": "Removing the aside changes the speaker's manner. The rest of the minutes may make that manner essential even without a hard lock.",
    "08": "An earlier statement may carry the same broad information. Check whether the penny itself still marks a change in the relationship.",
}


def diff(left, right):
    a, b = units(left), units(right)
    edges = []
    for tag, i, m, j, n in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        edges.append([tag, "".join(a[i:m]), "".join(b[j:n])])
    require(
        "".join(row[1] for row in edges) == left and "".join(row[2] for row in edges) == right,
        "Broken display",
    )
    return edges


def payload():
    embedded = e.contexts()
    cases = []
    for c in p.PAIRS:
        study = data("permissions/" + c.code + ".json")
        require(study == p.run_card(c), "Card drift")
        pkeys = {r["trial"]: r["policies"] for r in study["checks"]}
        long = None
        if c.code in embedded:
            _, s, v = embedded[c.code]
            head, tail = v["C"].split(c.small)
            require(head + c.licensed + tail == v["B"], "Wrong illustration")
            long = {"preceding": s.context, "head": head, "tail": tail}
        cases.append(
            {
                "d": study["design"],
                "title": TITLES[c.code],
                "caution": CAUTIONS[c.code],
                "actions": {k: pkeys[k] for k in ("routine_B", "missing", "consequential", "lock")},
                "context": {
                    k: study["contexts"][k].split("\n\n")[-1] for k in ("routine", "protected")
                },
                "sham": c.code in p.SHAMS,
                "diff": diff(c.small, c.licensed),
                "long": long,
            }
        )
    return cases


def execute(verify=False):
    check()
    deck = payload()
    body = (MODULE / "lab.html").read_text()
    require(body.count("@@DATA@@") == 1, "Template missing")
    page = body.replace("@@DATA@@", encode(deck).replace("<", r"\u003c"))
    require(
        all(
            term not in page
            for term in (
                "fetch(",
                "XMLHttpRequest",
                "localStorage",
                "<iframe",
                "https://",
                "http://",
                "src=",
            )
        ),
        "Nonlocal resource",
    )
    return freeze("permissions/Permission-lab.html", page, verify)


if __name__ == "__main__":
    print(execute())
