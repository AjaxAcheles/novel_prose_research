"""Offline opportunity check. No passage, advice, vote or manuscript leaves this process."""

from __future__ import annotations

import re
from collections import Counter

from scripts.datasets.local_research.readers import LOCK, preferences, read_json
from scripts.main4 import forms
from scripts.main4.common import encode, require
from scripts.main4_readers import discovery as d


def trial(index):
    rows = list(preferences(read_json(LOCK)["portfolio_acquisition"], Counter()))
    counts = Counter()
    for task in ("ranked", "professional"):
        for e, r in index.rows(rows, "replay", task=task):
            data = dict(ai_draft=r.texts[0], context_before="")
            counts[task + "_assigned"] += 1
            for scope in ("intact", "window"):
                try:
                    case = d.source(e.group, data, scope=scope)
                except ValueError as e1:
                    require(
                        str(e1) in ("No three-sentence window", "No common eligible region"),
                        "Invalid source",
                    )
                    continue
                counts[task + "_" + scope] += 1
                if e.partition != "development":
                    continue
                # No other variant or preference is consulted in choosing or constructing the method.
                require(
                    index.project(r, "develop", "editor") == dict(ai_draft=data["ai_draft"]),
                    "Source leak",
                )
                a, b = case["region"]["start"], case["region"]["end"]
                draft = data["ai_draft"]
                target = draft[a:b]
                require(d.match(case, "slots") == d.match(case, "paragraph"), "Mismatch")
                for method in ("slots", "paragraph"):
                    payload = forms.projected(d.writer(case, method))
                    require(
                        payload["ai_draft"] == draft
                        and payload["paragraph_start"] == a
                        and set(payload)
                        == {"ai_draft", "context_before", "target", "paragraph_start"},
                        "Unexpected payload",
                    )
                    fields = payload["target"]
                    require(all(v in target for v in fields.values()), "Wrong region")
                    keep = encode(dict.fromkeys(fields, "KEEP"))
                    assembled = d.assemble(case, method, keep)
                    require(
                        assembled["status"] == "keep" and assembled["text"] == draft, "Failed KEEP"
                    )
                counts[task + "_matched_development"] += 1
                # A low-risk-looking substitution is only a proposal. No validated safety evidence.
                out = re.sub(r"\bin order to\b", "to", target)
                out = re.sub(r"\bdue to the fact that\b", "because", out)
                if out != target:
                    proposal = d.assemble(case, "paragraph", encode(dict(paragraph=out)))
                    counts[task + "_compression_" + proposal["status"]] += 1
                    require(
                        proposal["text"].startswith(draft[:a])
                        and proposal["text"].endswith(draft[b:]),
                        "Broken joins",
                    )
    return dict(counts=counts, live=0, credited=0, production=False)
