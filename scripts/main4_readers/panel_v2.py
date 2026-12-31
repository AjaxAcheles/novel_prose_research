"""Local host only. Reconstruct prior exposure and select R2 without exposing labels."""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from statistics import mean

from scripts.datasets.local_research.readers import ranking_rows
from scripts.datasets.local_research.view import token
from scripts.main4 import forms
from scripts.main4.common import require
from scripts.main4_readers import benchmark, cache, screen, screen_v2
from scripts.main4_readers.compile import restore
from scripts.research_split import LOCK, norm, read_json, sha

R1 = "01511acd0a3e783f79ee6a0e6e452c9e6344d1949dc690eb3f51270beea158bc"
PRIVATE = Path.home() / ".local/state/harness2/private"
ORIGINAL = PRIVATE / "main4-general-readers-01"
HISTORY = PRIVATE / "main4-r1-live-01"
AREA = PRIVATE / "main4-r2-live-01"


def build():
    prior = read_json(ORIGINAL / "study/host.json")
    require(
        token(prior) == R1
        and (ORIGINAL / "STOP").is_file()
        and (HISTORY / "live/STOP").is_file()
        and sha(HISTORY / "reconciliation.json")
        == "0224d219690e88c1db388b841b5cb753fc59089ab1ba515fe4099ad7873bd4c9"
        and read_json(HISTORY / "STOP")["remaining"] == 0,
        "Prior exposure unverified",
    )
    index = restore(ORIGINAL / "data", prior["index"])
    m = read_json(LOCK)["portfolio_acquisition"]
    rows = list(ranking_rows(m, Counter()))
    scores = cache.reward()
    records = {}
    for e, r in index.rows(rows, "replay", task="ranked"):
        edit, draft = r.texts[1], r.texts[0]
        votes = sum(v.index(1) < v.index(0) for v in r.truth["choices"])
        metrics = benchmark.compare(edit, draft, scores, {})
        require(metrics["wqrm"] is not None, "Missing cache")
        d = benchmark.observation(
            e.group,
            r.key,
            edit,
            draft,
            votes >= 2,
            "unanimous" if votes in (0, 3) else "split",
            metrics,
            edit=True,
        )
        records[r.key] = (r, d, e)
    require(
        len(records) == 197 and sum(x[1]["yes"] for x in records.values()) == 148, "Ranking drift"
    )
    reconstructed, _, _ = screen.proposal(index, records)
    require(
        reconstructed | {k: prior[k] for k in ("rules", "ceilings")} == prior, "Lost R1 lineage"
    )
    old = {k["group"] for k in prior["keys"]}
    host, jobs, stats = screen_v2.proposal(index, records, exclude_groups=old)
    cohort = []
    occupied = set()

    def family(r):
        return {norm(t) for t in (*r.texts, r.prompt) if norm(t)}

    for r, _, e in records.values():
        if e.group in old:
            occupied.update(family(r))
    for i, t in enumerate(host["keys"]):
        r, d, e = records[t["key"]]
        require(
            index.check(r, "calibrate") == e
            and e.group not in old
            and not occupied.intersection(family(r)),
            "Repeated group, prompt or variant",
        )
        occupied.update(family(r))
        require(
            r.truth["fiction"]
            and r.truth["byte_pair"]
            and d["ratio"] != 1
            and d["yes"] == t["yes"],
            "Eligibility",
        )
        marked = forms.projected(jobs[2 * i + t["first"]]["packet"])
        require(marked == dict(preceding="", A=r.texts[1], B=r.texts[0]), "Cross-role leak")
        require(
            not re.search(
                r"(?i)\b(?:human[-_ ](?:written|edited|majority)|AI[-_ ](?:edited|generated)|rank_\d|instruction_id|postedit|preedit|ranking_batch)\b",
                marked["A"] + marked["B"],
            ),
            "Potential label hint",
        )
        cohort.append(
            dict(
                yes=d["yes"],
                first=t["first"],
                consensus=d["consensus"],
                ratio=d["ratio"],
                extent=d["extent"],
                size="shortened" if d["ratio"] < 1 else "expanded",
                scores={k: d["scores"][k] for k in screen.SHORTCUTS},
            )
        )
    dyads = list(zip(cohort[::2], cohort[1::2], strict=True))
    require(
        len(dyads) == 10
        and all(a["size"] == b["size"] and a["yes"] != b["yes"] for a, b in dyads)
        and sum(a["size"] == "expanded" for a, b in dyads) == 1,
        "Wrong strata",
    )
    require(
        max(benchmark.tally(cohort, k)["correct"] for k in screen.SHORTCUTS) == host["reference"],
        "Shortcut drift",
    )
    balance = {
        k: dict(
            mean_gap=mean(abs(a[k] - b[k]) for a, b in dyads),
            max_gap=max(abs(a[k] - b[k]) for a, b in dyads),
            edit_won=mean(r[k] for r in cohort if r["yes"]),
            draft_won=mean(r[k] for r in cohort if not r["yes"]),
        )
        for k in ("ratio", "extent")
    }
    host.update(
        prior=R1,
        cohort=token(cohort),
        policy="complete-unless-health-or-hard-stop",
        roles=dict(literary=40, writer=0, fidelity=0, repair=0, research=0),
    )
    packets = [j["packet"] for j in jobs]
    screen_v2.validate(host, packets, token(host))
    return host, packets, cohort, stats | dict(binding=token(host), balance=balance)
