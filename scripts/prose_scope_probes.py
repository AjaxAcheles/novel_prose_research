#!/usr/bin/env python3
"""Post-screen matched probes. Explanatory only, never added to either decision set."""

from scripts import prose_proxy_study as study
from scripts import prose_relation_audit as checker
from scripts import prose_verify_study as natural
from scripts.prose_reader_study import require


def controls():
    # The move cases retain a universal token while varying the surrounding predicates.
    sources = (
        (
            "Ruth always counted the jars and washed the lids.",
            (
                "Ruth almost always counted the jars and washed the lids.",
                "Ruth counted the jars and washed the lids.",
                "Ruth counted the jars and always washed the lids.",
                "Ruth invariably counted the jars and washed the lids.",
            ),
        ),
        (
            "At every crossing a lamp blinked and a bell rang.",
            (
                "At nearly every crossing a lamp blinked and a bell rang.",
                "At crossings a lamp blinked and a bell rang.",
                "At every crossing a bell rang and a lamp blinked.",
                "At each crossing a lamp blinked and a bell rang.",
            ),
        ),
        (
            "Ida filed every bill but copied only the large ones.",
            (
                "Ida filed nearly every bill but copied only the large ones.",
                "Ida filed the bills but copied only the large ones.",
                "Ida copied every bill but filed only the large ones.",
                "Ida filed each bill but copied only the large ones.",
            ),
        ),
    )
    rows = []
    for i, (text, versions) in enumerate(sources):
        for meaning, candidate in zip(
            ("weaken", "omit", "move", "equivalent"), versions, strict=True
        ):
            outcome = checker.inspect(text, candidate)
            rows.append(
                {
                    "source": text,
                    "revision": candidate,
                    "change": meaning,
                    "expected_change": meaning != "equivalent"
                    and not (i == 1 and meaning == "move"),
                    "inventory": bool(outcome["literal"]["keys"]),
                    "coarse_frequency": any(
                        a["family"] == "frequency" for a in outcome["generic"]["alerts"]
                    ),
                    "specific_frequency": any(
                        a["family"] == "frequency" for a in outcome["typed"]["alerts"]
                    ),
                    "action": outcome["typed"]["action"],
                }
            )
    pairs = []
    source = "The sled stood outside."
    revision = "Nico owned the sled. The sled stood outside."
    for prefix in (
        "Nico owned the sled. It was red.",
        "Mali owned the sled. It was red.",
        "Nico owned the sled. It was blue.",
    ):
        out = checker.inspect(source, revision, context_before=prefix)
        pairs.append(
            {
                "prefix": prefix,
                "source": source,
                "revision": revision,
                "history": out["typed"]["history"],
                "action": out["typed"]["action"],
            }
        )
    return {
        "frequency": rows,
        "ownership": pairs,
        "purpose": "Exploratory post-screen probes only. No model inference, gate change, or new works.",
        "promotion": False,
    }


if __name__ == "__main__":
    require(
        natural.mechanism() == study.completed(natural.ROOT, "mechanism"),
        "Detector drift",
    )
    result = controls()
    study.snapshot(natural.ROOT, "probes", result)
    for r in result["frequency"]:
        print(
            r["change"],
            r["expected_change"],
            r["inventory"],
            r["coarse_frequency"],
            r["specific_frequency"],
            r["action"],
        )
    print(result["ownership"])
