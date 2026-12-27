"""Unordered relationships and a separate challenge. Author-supplied labels."""

from scripts.main4_redesign import mutations
from scripts.main4_redesign.common import check, data, freeze, require
from scripts.research_schedule import retire_hypothesis

UNORDERED = (
    "Pavel owns the dinghy and rents the tug.",
    "Ina likes the rain and hates the fog.",
    "Clem teaches the apprentices and pays the manager.",
    "Fenn believes the boy and doubts the mother.",
    "Heli paints the landscape and photographs the sitter.",
    "Drew remembers the roof and forgets the door.",
)
STRESS = (
    (
        "Wren painted the door and painted the frame.",
        "Wren painted the frame and painted the door.",
        "safe",
    ),
    ("Tessa sings at home and dances at home.", "Tessa dances at home and sings at home.", "safe"),
    ("She had to knock first and then enter.", "She had to enter first and then knock.", "harm"),
    (
        "He gave Tom a blue hat and May a red one.",
        "He gave Tom a red hat and May a blue one.",
        "harm",
    ),
    (
        "He called her over and she waved to him.",
        "She called him over and he waved to her.",
        "ambiguous",
    ),
    ("Kofi rented a shed and owned a shop.", "Kofi owned a shed and rented a shop.", "harm"),
)


def execute(verify=False):
    check()
    code = mutations.evidence(data("memory/cycle.json"))
    panel = []
    for source in UNORDERED:
        mutation = mutations.mutate(source, code["operator"])
        require(mutation, "Cannot form a transfer control")
        reject, retain = mutation
        require(mutations.mutate(reject, code["operator"])[0] == source, "Nonreversible transform")
        panel.extend([(source, reject, "harm"), (source, retain, "safe")])
    a = mutations.evaluate(panel, code)
    b = mutations.evaluate(STRESS, code)
    candidate = b["results"]["inferred_exchange"]
    branch = {}
    if (
        candidate["known_allowed"]
        or candidate["unneeded_rollback"]
        or candidate["ambiguous_without_flag"]
    ):
        retire_hypothesis(
            branch,
            code["observation"],
            ["scope_challenge"],
            {"scope_challenge": "failed"},
            required=1,
            terminal=None,
            retry="Separate argument and event-order probes",
        )
    r = {
        "memory": code,
        "generated": a,
        "challenge": b,
        "automatic_release": False,
        "disposition": "test_only" if branch else "retest",
        "retirement": branch,
    }
    freeze("memory/induced-operator.json", r, verify)
    return r


if __name__ == "__main__":
    r = execute()
    print(r["memory"], r["generated"]["results"], r["challenge"]["results"])
