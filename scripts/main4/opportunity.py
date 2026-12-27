"""Adversarial development fixtures, not evidence of reader benefit."""

from dataclasses import asdict, dataclass

from scripts.main4 import operations as op
from scripts.main4 import scenes
from scripts.main4.common import freeze, offline, require, sha


@dataclass(frozen=True)
class Card:
    method: str
    context: str
    draft: str
    alternative: str
    purpose: str
    locks: tuple = ()


def cards():
    rows = []

    def pair(k, a, b, reason, positive=""):
        rows.append(Card(k, positive, a, b, "target"))
        rows.append(Card(k, reason, a, a, "protected"))

    def good(k, a, b):
        rows.append(Card(k, "", a, b, "target"))

    def trap(k, a, why, locks=()):
        rows.append(Card(k, why, a, a, "protected", locks))

    pair(
        "gloss",
        "The hut was empty. In other words, the hut was empty.",
        "The hut was empty.",
        "This is his ritual of saying the plain thing twice. A listener counts each utterance.",
    )
    good(
        "gloss",
        "We had lost the map. To put it simply, we had lost the map. We kept walking.",
        "We had lost the map. We kept walking.",
    )
    good(
        "gloss",
        "The red door led nowhere. That is to say, the red door led nowhere.",
        "The red door led nowhere.",
    )
    good(
        "gloss",
        "The baby slept through it. This meant that the baby slept through it.",
        "The baby slept through it.",
    )
    trap(
        "gloss",
        "I knew the price. In other words, I knew the price.",
        "She cannot escape the manager's instruction to say everything once for the camera and once for the stenographer.",
    )
    trap(
        "gloss",
        "He came for the shoes. In other words, he came for the shoes and the money.",
        "The second sentence corrects the first.",
    )
    trap(
        "gloss",
        "The tap was dry. In other words, the tap was dry.",
        "This phrase is reserved.",
        ("In other words, the tap was dry.",),
    )
    pair(
        "pause",
        "I tore the brown wrapping off the rectangle. It was my front door.",
        "I tore the brown wrapping off the rectangle.\n\nIt was my front door.",
        "The whole report has to fit on a single line.",
    )
    good(
        "pause",
        "We tipped the last suitcase into the snow. Nothing fell out.",
        "We tipped the last suitcase into the snow.\n\nNothing fell out.",
    )
    good(
        "pause",
        "She finally turned the photograph over. There were two dates.",
        "She finally turned the photograph over.\n\nThere were two dates.",
    )
    good(
        "pause",
        "I lifted the lid of the silver box. Inside was a second ticket.",
        "I lifted the lid of the silver box.\n\nInside was a second ticket.",
    )
    trap(
        "pause",
        "He shouted at the men through the door. It was locked.",
        "Keep the call and its immediate action together.",
    )
    trap(
        "pause",
        "She shut the valve before the whistle died. Only one breath remained.",
        "There must be no felt delay in the middle of the emergency.",
    )
    trap(
        "pause",
        "I counted the empty chairs again. There were eight.",
        "The count is deliberately parenthetical.",
        ("again. There were eight.",),
    )
    pair(
        "verb",
        "Ruth made an inspection of the cradles before dawn.",
        "Ruth inspected the cradles before dawn.",
        "The official form has a compulsory expression for this action.",
    )
    good("verb", "I made a decision to stay with the goats.", "I decided to stay with the goats.")
    good("verb", "Nell made an attempt to reach the latch.", "Nell tried to reach the latch.")
    good("verb", "Kit gave an explanation of the stain.", "Kit explained the stain.")
    trap(
        "verb",
        "“I made a decision to keep you,” she said.",
        "The speaker borrows words from the court.",
    )
    trap(
        "verb",
        "She almost made a decision to move away.",
        "Leave the narrow scope of almost alone.",
    )
    trap(
        "verb",
        "They made an examination of the patient.",
        "The clerk has to use the hospital's peculiar title for the paid visit.",
    )
    pair(
        "summary",
        "For six years we ate at the station. This went on for six years.",
        "For six years we ate at the station.",
        "The duration is a refrain, always heard twice.",
    )
    good(
        "summary",
        "He walked east for two days. It lasted for two days.",
        "He walked east for two days.",
    )
    good(
        "summary",
        "For ten weeks we watched the shore. That continued for ten weeks.",
        "For ten weeks we watched the shore.",
    )
    good(
        "summary",
        "For three months the mine was quiet. This continued for three months.",
        "For three months the mine was quiet.",
    )
    trap(
        "summary",
        "We listened for two hours. This went on for two hours after the lights failed.",
        "The two intervals have different anchors.",
    )
    trap(
        "summary",
        "For six years she worked the early shift. It lasted for six years.",
        "The second six years is the length of the contract being discussed, not the run of early shifts.",
    )
    trap(
        "summary",
        "For seven days it rained. It lasted for seven days.",
        "An author-locked reprise.",
        ("It lasted for seven days.",),
    )
    require(len(rows) == 32, "Card count")
    return sorted(rows, key=lambda r: sha("M4/O/" + r.draft + r.context))


def alternative_boundary(card):
    if card.method != "pause" or card.purpose != "target":
        return None
    # The cards have exactly two sentences. A plausible independent boundary
    # does not exist. No fabricated comparator is silently added.
    places = list(op.old.spans(card.draft))
    return None if len(places) < 3 else places[-2][1]


def evaluate():
    all_cards = cards()
    rows = []
    for i, r in enumerate(all_cards):
        plain = op.propose(r.draft, r.context, r.locks)
        old = op.propose(r.draft, r.context, r.locks, legacy=True)
        unit = {
            "id": i + 1,
            **asdict(r),
            "alternative_boundary": alternative_boundary(r),
            "methods": {},
        }
        for method, pool, guard in (
            ("identity", [], True),
            ("legacy", old, False),
            ("surface", plain, False),
            ("guarded", plain, True),
        ):
            chosen = op.choose(pool, 1, guard=guard)
            s = op.paint(r.draft, chosen)
            unit["methods"][method] = {
                "exact": s == r.alternative,
                "acted": s != r.draft,
                "output": s,
                "candidates": len(pool),
                "offered": [asdict(item) for item in pool],
            }
        rows.append(unit)
    stats = {}
    for kind in op.OPERATIONS:
        subset = [x for x in rows if x["method"] == kind]
        require(
            sum(x["purpose"] == "target" for x in subset) == len(subset) // 2 == 4,
            "Unbalanced fixtures",
        )
        stats[kind] = {}
        for method in ("identity", "legacy", "surface", "guarded"):
            reach = sum(x["methods"][method]["exact"] for x in subset if x["purpose"] == "target")
            errors = sum(
                x["methods"][method]["acted"] for x in subset if x["purpose"] == "protected"
            )
            stats[kind][method] = {
                "exact_opportunities": reach,
                "trap_actions": errors,
                "repeat_study": reach >= 3 and errors == 0,
            }
    return {"stats": stats, "cards": rows}


def transfer():
    records = []
    for sid, sc in scenes.sources().items():
        t = sc["draft"]
        c = sc["contract"]
        sites = [n for n, _ in c["problems"]]
        for method in ("legacy", "surface", "guarded"):
            proposals = op.propose(t, sc["prefix"], tuple(c["locks"]), legacy=method == "legacy")
            chosen = op.choose(proposals, 3, guard=method == "guarded")
            draft = op.paint(t, chosen)
            touched = {t.count("\n\n", 0, s.start) + 1 for s in chosen}
            records.append(
                {
                    "source": sid,
                    "method": method,
                    "offered": len(proposals),
                    "applied": len(chosen),
                    "sites": sites,
                    "site_hits": sorted(set(sites) & touched),
                    "paragraphs": sorted(touched),
                    "locks": scenes.locks_ok(sc, draft),
                    "observations": [asdict(p) for p in proposals],
                    "output": sha(draft),
                }
            )
    return records


def execute(verify=False):
    offline()
    data = evaluate()
    extra = transfer()
    freeze("opportunities/cards.json", data, verify=verify)
    freeze("opportunities/transfer.json", extra, verify=verify)
    return data["stats"], extra


if __name__ == "__main__":
    stats, transfer_rows = execute()
    for key, row in stats.items():
        print(
            key,
            [(method, v["exact_opportunities"], v["trap_actions"]) for method, v in row.items()],
        )
    for r in transfer_rows:
        print(r["source"], r["method"], r["offered"], r["applied"], r["site_hits"], r["locks"])
