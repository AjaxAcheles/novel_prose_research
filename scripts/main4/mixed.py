"""B2 fixtures use local previous synthetic edits only. No outbound route."""

import json

from scripts.main4.common import pinned, require
from scripts.research_cases import digest

MIXED = (
    ("The night ferry did not dock.", "The night ferry docked.", "The night ferry didn't dock."),
    ("I never borrowed her coat.", "I borrowed her coat.", "At no time did I borrow her coat."),
    (
        "Pia watched Jo sign the register.",
        "Jo watched Pia sign the register.",
        "Jo signed the register while Pia watched.",
    ),
    ("Kit meant to ring the bell.", "Kit rang the bell.", "Kit intended to ring the bell."),
)


def former():
    obj = json.loads(
        pinned(
            "sol-calibration-01/controlled/editorial-results.json",
            "cdc1cc6c3588d6d51ebfb552aa4458652297c56d2d6a41bf5258f32fe1736b55",
        )
    )
    require(obj["receipt"] == digest(obj["content"]), "Controlled results changed")
    rows = obj["content"]["examples"]
    chosen = [
        (r["n"], r["versions"]["D"], r["versions"]["E"])
        for r in rows
        if r["pairs"]["ED"]["decision"] == "win_local"
    ]
    require([n for n, _, _ in chosen] == [2, 4, 5, 8], "Different old wins")
    return chosen
