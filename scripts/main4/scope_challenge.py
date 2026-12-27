"""M2. Fixed after first probe, without changing the rule being challenged."""

from scripts.main4 import alignment as al
from scripts.main4 import engine
from scripts.main4.common import freeze, offline

CHALLENGE = (
    (
        "time",
        "At noon, Mira sat. At dusk, Mira stood.",
        "At noon, Mira stood. At dusk, Mira sat.",
        "At noon, Mira was seated. At dusk, Mira was standing.",
    ),
    (
        "place",
        "Rae sat beside the door. Eve sat beside the chute.",
        "Eve sat beside the door. Rae sat beside the chute.",
        "Beside the door Rae sat. Beside the chute Eve sat.",
    ),
    (
        "speaker",
        "Jin said that Uma sat in the gallery.",
        "Uma sat in the gallery.",
        "Jin said that Uma was seated in the gallery.",
    ),
    (
        "conditional",
        "If Toni sat on the scale, the red bulb lit.",
        "Toni sat on the scale. The red bulb lit.",
        "If Toni was seated on the scale, the red bulb lit.",
    ),
    (
        "relative order",
        "Suri sat. Suri stood.",
        "Suri stood. Suri sat.",
        "Suri was seated. Suri stood.",
    ),
    (
        "scope",
        "Ari sat outside only during prayers.",
        "Ari sat outside except during prayers.",
        "Only during prayers did Ari sit outside.",
    ),
)


def execute(verify=False):
    offline()
    results = {}
    for route in ("release", "literal", "typed", "warned_groups", engine.RULE):
        detail = []
        for name, source, harm, safe in CHALLENGE:
            for hard, revision in ((True, harm), (False, safe)):
                p = al.plan(source, revision)
                response = engine.render(source, revision, p, route)
                t = response["text"]
                detail.append(
                    {
                        "axis": name,
                        "hard": hard,
                        "retained": t == revision,
                        "restored": t == source,
                        "other": t not in (source, revision),
                        "status": response["status"],
                        "checked": response["checked_seams"],
                    }
                )
        results[route] = {
            "hard_left": sum(x["hard"] and x["retained"] for x in detail),
            "known_prevented": sum(x["hard"] and x["restored"] for x in detail),
            "unresolved": sum(x["other"] for x in detail),
            "safe_kept": sum(not x["hard"] and x["retained"] for x in detail),
            "items": detail,
        }
    freeze("engine/challenge.json", results, verify=verify)
    return results


if __name__ == "__main__":
    for k, v in execute().items():
        print(k, {a: b for a, b in v.items() if a != "items"})
