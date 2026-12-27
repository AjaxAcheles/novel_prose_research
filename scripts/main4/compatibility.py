"""Compatibility diagnostics on X. Never run or modify global scoring or a model."""

import json

from scripts.main4 import editorial, expression, scenes
from scripts.main4.common import freeze, offline, require, sha
from scripts.prose_relation_audit import inspect
from scripts.research_markers import compare, matches
from scripts.research_split import LOCK


def execute(verify=False):
    offline()
    registry = json.loads(LOCK.read_bytes())["portfolio_acquisition"]
    require(
        all(registry[k]["user_authorized"] is True for k in ("antislop", "slop-forensics")),
        "No eligible lexicons",
    )
    examples = expression.proofs()
    results = []
    for sid, sc in scenes.sources().items():
        draft = sc["draft"]
        variants = {
            "simple": editorial.simple(sid, draft),
            "compact": scenes.apply(draft, editorial.PATCH[sid])[0],
            "full": examples[sid],
        }
        for method, text in variants.items():
            out = compare(draft, text)
            typed = inspect(
                draft,
                text,
                context_before=sc["prefix"],
                outline=" ".join(sc["contract"]["requirements"]),
            )
            delta = out["changes"]["corrected"]
            new = [
                {"start": a, "stop": b, "phrase": p}
                for a, b, p, _ in matches(text, corrected=True)
                if p in delta["added"]
            ]
            results.append(
                {
                    "source": sid,
                    "variant": method,
                    "target": sha(text),
                    "veto": out["veto"],
                    "raw_count": out["before"]["corrected"]["count"],
                    "final_count": out["after"]["corrected"]["count"],
                    "density_delta": delta["density"],
                    "added": delta["added"],
                    "matching_locations": new,
                    "shorter_review": out["shorter_review"],
                    "typed": typed["typed"]["action"],
                    "typed_alerts": len(typed["typed"]["alerts"]),
                    "literal": typed["literal"]["action"],
                    "v5": None,
                    "craft": None,
                    "WQRM": None,
                }
            )
    freeze("illustrations/compatibility.json", results, verify=verify)
    return results


if __name__ == "__main__":
    for row in execute():
        print(
            row["source"],
            row["variant"],
            row["raw_count"],
            row["final_count"],
            row["veto"],
            row["added"],
            row["literal"],
            row["typed"],
        )
