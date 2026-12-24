"""Aggregate-only diagnostics. Never read by promotion or research memory."""
import random
from collections import Counter, defaultdict
from statistics import mean

from scripts.datasets.isolation import fingerprint
from scripts.datasets.registry import canonical
from scripts.prose_common import RUNS, write_json, write_atomic


def summarize(rows, results):
    complete = [(r,results[r["id"]]) for r in rows if r["id"] in results]
    out = dict(selected=len(rows), complete=len(complete), missing=len(rows)-len(complete))
    if not complete:
        return out
    raw = Counter(side for _,v in complete for side in v["raw"])
    decisions = Counter(v["decision"] for _,v in complete)
    groups = defaultdict(list)
    for r,v in complete:
        groups[r["group"]].append(int(v["decision"] == "candidate"))
    rng = random.Random(17)
    units = list(groups.values())
    samples = sorted(sum(map(sum, draw))/sum(map(len, draw))
                     for draw in (rng.choices(units,k=len(units)) for _ in range(2000)))
    n = len(complete)
    return dict(out, groups=len(units), tiny=len(units)<10,
                correct=decisions["candidate"], reverse=decisions["other"],
                aggregate_ties=decisions["Tie"], raw_votes=raw, tie_rate=raw["Tie"]/(2*n),
                accuracy=decisions["candidate"]/n, ci95=[samples[49],samples[1949]],
                vote_agreement=mean(x for _,v in complete for x in v["normalized"]),
                disagreement=mean(v["normalized"][0]!=v["normalized"][1] for _,v in complete),
                same_side=sum(v["raw"][0]==v["raw"][1]!="Tie" for _,v in complete))


def lengths(rows):
    pairs = [r["counts"] for r in rows]
    if not pairs:
        return {"n":0}
    return dict(n=len(rows), mean_ratio=mean(a/b for a,b in pairs),
                ratio_of_totals=sum(a for a,b in pairs)/sum(b for a,b in pairs),
                whitespace_mean_ratio=mean(r["whitespace"][0]/r["whitespace"][1] for r in rows),
                upstream_disagreements=sum(r["upstream"] is not None and r["upstream"] != r["counts"] for r in rows))


def publish(rows, excluded, sample, config, results, errors, attempts):
    key = fingerprint(canonical(config))
    passed = len(results)==40
    report = dict(config=config, version=key, scope="smoke", complete=passed,
                  attempts=attempts, errors=errors, excluded=excluded, quarantined_wpb=39,
                  full_calibration=False, promotion_authority=False, sources={})
    lines = ["# Public judge calibration · smoke only", "",
             f"{len(results)}/40 pairs complete. {sum(attempts.values())}/96 CLI attempts.",
             "Independent Codex subscription, empty reader profile, both orders. No promotion authority.", "",
             "| Source | Complete | Correct | Reverse | Ties | Accuracy (95% interval) | Vote agreement | Order disagreement | A/B/Tie votes |",
             "|---|---:|---:|---:|---:|---|---:|---:|---|"]
    for source in ("lamp","wpb"):
        pool = [r for r in rows if r["source"]==source]
        selected = [r for r in sample if r["source"]==source]
        strata = defaultdict(list)
        for r in selected:
            strata[r["length"]].append(r)
            strata["model/"+" vs ".join(r["models"])].append(r)
            if source == "wpb":
                shorter = r["counts"][0] < r["counts"][1]
                same = all(r["models"]) and len(set(r["models"])) == 1
                for name, condition in (("shorter_chosen",shorter),("same_model",same),("both",same and shorter)):
                    if condition:
                        strata[name].append(r)
            else:
                strata["edits_1_to_5" if r["edits"] <= 5 else "edits_over_5"].append(r)
        if source == "wpb":
            for name in ("shorter_chosen","same_model","both"):
                strata.setdefault(name,[])
        main = summarize(selected, results)
        report["sources"][source] = dict(primary=main, strata={k:summarize(v,results) for k,v in strata.items()},
              genres=Counter(r["genre"] for r in pool), unfiltered_after_quarantine=lengths(pool),
              selected_lengths=lengths(selected), fiction=lengths([r for r in pool if r["genre"]=="fiction"]),
              eligible_fiction=sum(r["genre"]=="fiction" and (source=="lamp" or r["length"]=="within") for r in pool))
        if main["complete"]:
            a,b=main["ci95"]
            raw = main["raw_votes"]
            lines.append(f"| {source.upper()} | {main['complete']}/20 | {main['correct']} | {main['reverse']} | "
                         f"{main['aggregate_ties']} | {main['accuracy']:.1%} ({a:.1%}–{b:.1%}) | "
                         f"{main['vote_agreement']:.1%} | {main['disagreement']:.1%} | {raw['A']}/{raw['B']}/{raw['Tie']} |")
        else:
            lines.append(f"| {source.upper()} | 0/20 | — | — | — | — | — | — | — |")
    lines += ["", "LAMP measures professional-edit direction, a proxy. WPB measures chosen-response preference on length-controlled fiction. The production story-preservation instruction may penalize different stories. No writing brief or source labels were sent.",
              "", "Aggregate ties count as misses. Individual ties earn half credit. Missing votes are excluded. Order disagreement compares the two votes after reversing the displayed sides. Intervals use 2,000 seeded group bootstrap draws. Small stratified samples limit generalization.",
              "", "The JSON includes slice coverage, length diagnostics and attempts. Full calibration remains paused."]
    for path in (RUNS/"portfolio"/key/"REPORT", RUNS/"calibration"/"public_judge_calibration"):
        write_json(path.with_suffix(".json"), report)
        write_atomic(path.with_suffix(".md"), "\n".join(lines)+"\n")
