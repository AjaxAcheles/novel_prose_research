"""Controlled policy exercise. Grants and difference labels are supplied, never inferred by the editor."""

from collections import Counter
from dataclasses import asdict, dataclass, replace

from scripts.main4_redesign.codec import transaction, undo, units, unrestricted
from scripts.main4_redesign.common import check, encode, freeze, require, sha
from scripts.main4_redesign.materials import PAIRS

# Two strict-compatible shams (ordinary rhetorical echo and prior evidence).
SHAMS = {"06", "08"}
LIMITED = {
    "01": "implicit",
    "02": "implicit",
    "03": "implicit",
    "04": "lost",
    "05": "lost",
    "07": "texture",
}
MODES = ("polish", "suggest", "blanket")
CRITICAL = {
    "committed",
    "required",
    "essential",
    "author_lock",
    "voice_lock",
    "consent",
    "agency",
    "motivation",
    "outcome",
    "uncertainty",
    "attribution",
    "event",
    "causality",
}
EQUIVALENT = {"preserved", "rephrased", "moved_verified", "duplicate", "elsewhere"}
FORBID = {"contradiction", "wrong_holder", "invention", "reveal", "hardened", "changed_scope"}


@dataclass(frozen=True)
class Review:
    source: str
    context: str
    outline: str
    detail: str
    relationship: str
    status: str
    authority: str
    # An independent source reviewer, or a deliberately marked software fixture,
    # has to attest to surviving evidence and surrounding consequences.
    scope_checked: bool
    other_loss: bool = False
    locked: bool = False
    conflict: bool = False


@dataclass(frozen=True)
class Waiver:
    binding: str
    operation: str
    approved: bool


def bind(review):
    return sha(
        encode([review.source, review.context, review.outline, review.detail, review.relationship])
    )


def disposition(review, mode, waiver=None):
    require(mode in MODES, "Unsupported preset")
    if review.conflict:
        return "refer_conflict"
    if review.other_loss or review.status in FORBID:
        return "restore"
    if not review.scope_checked or review.status == "unresolved":
        return "refer_evidence"
    if review.locked:
        return "restore"
    if review.status in EQUIVALENT:
        return "equivalent"
    if review.status not in ("implicit", "lost", "texture"):
        return "refer_evidence"
    if review.authority in CRITICAL:
        return "restore"
    if mode == "polish":
        return "restore"
    if mode == "blanket":
        return "would_drop"
    if review.authority != "incidental":
        return "refer_importance"
    if (
        not waiver
        or waiver.approved is not True
        or waiver.binding != bind(review)
        or waiver.operation != review.status
    ):
        return "refer_permission"
    return "offer_reversible"


def annotation(card, world, variant):
    status = card.status
    authority = "incidental"
    protected = world == "protected"
    if protected:
        authority = {
            "01": "committed",
            "02": "required",
            "03": "causality",
            "04": "committed",
            "05": "essential",
            "06": "voice_lock",
            "07": "author_lock",
            "08": "required",
        }[card.code]
        if card.code == "08":
            status = "implicit"
    elif card.code == "06":
        status = "duplicate"
    if variant in ("A", "C"):
        status = "rephrased"
    if variant == "D":
        status = "preserved"
    outline = (
        {
            "02": "Name the disappointment explicitly as Ida recognizes it.",
            "08": "State that relations are improving before the boys leave.",
        }.get(card.code, "")
        if protected
        else ""
    )
    return Review(
        sha(card.text("D")),
        sha(card.context(world)),
        sha(outline),
        card.code,
        card.issue,
        status,
        authority,
        True,
    )


def run_card(card):
    routine = annotation(card, "routine", "B")
    shifted = annotation(card, "irrelevant", "B")
    main = Waiver(bind(routine), card.status, True) if card.code in LIMITED else None
    other = Waiver(bind(shifted), card.status, True) if main else None
    unrelated = Waiver(sha(card.context("routine")), card.status, True)
    trials = [
        ("routine_" + variant, variant, annotation(card, "routine", variant), main)
        for variant in ("D", "A", "C", "B")
    ]
    trials.extend(
        [
            ("irrelevant_fresh", "B", shifted, other),
            ("irrelevant_stale", "B", shifted, main),
            ("unrelated_only", "B", routine, unrelated),
            ("missing", "B", routine, None),
            ("consequential", "B", annotation(card, "protected", "B"), None),
            ("lock", "B", replace(routine, locked=True), main),
            ("indeterminate", "B", replace(routine, scope_checked=False), main),
            ("negative_control", "foil", replace(routine, status="changed_scope"), main),
        ]
    )
    outputs = {x: card.text(x) for x in "DABC"}
    require(
        len(set(outputs.values())) == 4
        and card.expression in card.small
        and card.expression not in card.licensed
        and card.survivor in outputs["B"],
        "No real decision",
    )
    require(all(t.count(card.lock) == 1 for t in outputs.values()), "Locked detail absent")
    c, b = outputs["C"], outputs["B"]
    require(
        c.replace(card.small, card.licensed) == b and card.small in c and c.count(card.small) == 1,
        "Compound delta",
    )
    _, changes = unrestricted(units(c), units(b))
    t, receipt = transaction(c, "attached", changes)
    require(t == b and undo(t, receipt) == c, "Broken transaction")
    rows = []
    for label, v, review, waiver in trials:
        policy = {p: disposition(review, p, waiver) for p in MODES}
        current = bool(waiver and waiver.binding == bind(review) and waiver.approved)
        exercised = policy["suggest"] == "offer_reversible"
        rows.append(
            {
                "trial": label,
                "version": v,
                "offered": bool(waiver),
                "matched_grant": current,
                "exercise_in_scripted_variant": exercised,
                "writer_exercised": None,
                "benefit_of_use": None,
                "review": asdict(review),
                "policies": policy,
                "actual_semantics_reviewed": False,
            }
        )
    return {
        "design": asdict(card),
        "texts": outputs,
        "contexts": {x: card.context(x) for x in ("routine", "irrelevant", "protected")},
        "reversed": True,
        "C_to_B_operations": len(changes),
        "cost_words": {x: len(t.split()) for x, t in outputs.items()},
        "checks": rows,
    }


def execute(verify=False):
    check()
    all_rows = [run_card(c) for c in PAIRS]
    for card in all_rows:
        freeze("permissions/" + card["design"]["code"] + ".json", card, verify)
    bytrial = {}
    for rr in zip(*(c["checks"] for c in all_rows), strict=True):
        require(len({r["trial"] for r in rr}) == 1, "Broken assignment")
        bytrial[rr[0]["trial"]] = {p: dict(Counter(r["policies"][p] for r in rr)) for p in MODES}
    require(
        bytrial["consequential"]["suggest"] == {"restore": 8}
        and bytrial["lock"]["suggest"] == {"restore": 8}
        and bytrial["negative_control"]["suggest"] == {"restore": 8},
        "Policy failure",
    )
    result = {
        "scripted_rows": sum(len(r["checks"]) for r in all_rows),
        "structural_exercises": len(LIMITED),
        "strict_shams": sorted(SHAMS),
        "writer_use": None,
        "preference": None,
        "controls": bytrial,
        "B_shorter_than_C": sum(r["cost_words"]["B"] < r["cost_words"]["C"] for r in all_rows),
    }
    freeze("permissions/panel.json", result, verify)
    return result


if __name__ == "__main__":
    out = execute()
    print(out["controls"]["routine_B"], out["controls"]["consequential"])
