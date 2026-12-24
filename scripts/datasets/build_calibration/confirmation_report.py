"""Read-only confirmation replay and aggregate-only statistics."""
import json
import math
import random
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from statistics import mean, median

from scripts.datasets.ingest import digest
from scripts.datasets.isolation import fingerprint
from scripts.datasets.registry import canonical, require
from scripts.prose_common import RUNS, write_atomic, write_json
from .bias_report import Offline
from .confirm import (BANDS, CAP, FOLDER, SEED, SOURCES, TASKS, freeze, noise,
                      plan, run_one, series, threshold)

OUTPUT = RUNS / "calibration" / "confirmation"
METHODS = ("pair", "one", "two")


def wilson(success, n):
    z = 1.959963984540054
    p = success/n
    mid = (p+z*z/(2*n))/(1+z*z/n)
    radius = z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return [max(0,mid-radius),min(1,mid+radius)]


def gap(values,n):
    return mean(values[:2*n:2])-mean(values[1:2*n:2])


def verdict(delta,limit):
    return "Tie" if abs(delta)<=limit else "candidate" if delta>0 else "other"


def limits_summary(controls,limits):
    seq=[series(controls[k]) for k in sorted(controls)]
    output={}
    for n in (1,2):
        gaps=sorted(x/100 for s in seq for x in noise(s,n))
        diff=[gap(s,n) for s in seq]
        limit=limits[str(n)]
        loo=[threshold(seq[:i]+seq[i+1:],n) for i in range(len(seq))]
        def rates(thresh):
            return dict(false_improvements=sum(x>t for x,t in zip(diff,thresh)),
                        false_differences=sum(abs(x)>t for x,t in zip(diff,thresh)),
                        all_splits_difference_rate=mean(mean(d>t for d in noise(s,n))
                                                        for s,t in zip(seq,thresh)))
        output[str(n)]=dict(passages=len(seq), contrasts=len(gaps), inclusive_tie=limit/100,
            mean_abs=mean(gaps), median_abs=median(gaps), maximum=max(gaps),
            rms=math.sqrt(mean(d*d for d in gaps)), histogram=Counter(f"{x:.3f}" for x in gaps),
            zero=rates([0]*len(seq)), locked=rates([limit]*len(seq)), leave_one_out=rates(loo),
            loo_threshold_range=[min(loo)/100,max(loo)/100])
    # Common-threshold sensitivity: resample passages, never overlapping contrasts.
    common=limits["2"]
    risks=[tuple(mean(t>common for t in noise(scores,n)) for n in (1,2)) for scores in seq]
    rng=random.Random(SEED)
    change=sorted(mean(b-a for a,b in rng.choices(risks,k=len(risks))) for _ in range(2000))
    output["common_threshold"]=dict(threshold=common/100,
        one=mean(a for a,b in risks),two=mean(b for a,b in risks),
        two_minus_one_bootstrap95=[0 if abs(x)<1.e-12 else x for x in (change[49],change[1949])])
    pairs=[v["pair"] for v in controls.values()]
    output["pair"]=dict(passages=len(pairs),false_improvements=sum(p["decision"]=="candidate" for p in pairs),
                        false_differences=sum(p["decision"]!="Tie" for p in pairs),
                        disagreement=sum(p["scores"][0]!=p["scores"][1] for p in pairs),
                        raw=Counter(x for p in pairs for x in p["raw"]))
    return output


def assess(rows,results,limits):
    observations=[]
    for r in rows:
        values=results[r["id"]]
        scores=series(values)
        p=values["pair"]
        observations.append(dict(source=r["source"],band=r["band"],pair=p["decision"],
            one=verdict(gap(scores,1),limits["1"]),two=verdict(gap(scores,2),limits["2"]),
            disagreement=p["scores"][0]!=p["scores"][1], raw=p["raw"]))
    return observations


def stats(rows):
    out={}
    for method in METHODS:
        n=len(rows)
        correct=sum(r[method]=="candidate" for r in rows)
        ties=sum(r[method]=="Tie" for r in rows)
        out[method]=dict(n=n,correct=correct,ties=ties,opposite=n-correct-ties,
                         accuracy=correct/n,wilson95=wilson(correct,n))
    out["pair"].update(order_disagreement=sum(r["disagreement"] for r in rows),
                       votes=Counter(v for r in rows for v in r["raw"]))
    return out


def bootstrap(rows):
    # Resample intact matched groups within each source and ratio band.
    rng=random.Random(SEED)
    cells=defaultdict(list)
    for r in rows:
        cells[r["source"],r["band"]].append(r)
    draws=defaultdict(list)
    for _ in range(2000):
        sample=[r for group in cells.values() for r in rng.choices(group,k=len(group))]
        score={k:mean(r[k]=="candidate" for r in sample) for k in METHODS}
        for k in METHODS:
            draws[k].append(score[k])
        for a,b in (("one","pair"),("two","pair"),("two","one")):
            draws[a+"_minus_"+b].append(score[a]-score[b])
    return {k:[sorted(v)[49],sorted(v)[1949]] for k,v in draws.items()}


def frozen():
    records=(OUTPUT/"frozen.sha256").read_text().splitlines()
    require(len(records)==19,"missing freeze evidence")
    from pathlib import Path
    for line in records:
        sha,path=line.split("  ",1)
        require(digest(Path(path))==sha,"baseline modified")


def replay():
    frozen()
    controls,fresh,config=plan()
    require(json.loads((FOLDER/"config.json").read_text())==config,"configuration drift")
    version=fingerprint(canonical(config))
    saved={}
    calls=Counter()
    with closing(sqlite3.connect(f"file:{FOLDER}/votes.sqlite?mode=ro",uri=True)) as db:
        require(db.execute("pragma integrity_check").fetchone()==("ok",),"ledger integrity")
        counts=dict(db.execute("SELECT state,count(*) FROM attempts GROUP BY state"))
        require(counts.get("valid")==config["nominal"] and sum(counts.values())<=CAP and
                set(counts)<={"valid","invalid","quota"},"incomplete ledger")
        reader=Offline(db)
        for stage,rows in [("controls",controls),("fresh",fresh)]:
            data={}
            for r in rows:
                data[r["id"]]={}
                for task in TASKS:
                    arm="pair" if task=="pair" else "first" if task.endswith("0") else "repeat"
                    reader.arm=stage+"_"+arm
                    calls[reader.arm]+=2 if arm=="pair" else 1
                    data[r["id"]][task]=run_one(r,task,reader,version)
            require(data==json.loads((FOLDER/(stage+".json")).read_text()),"changed scores")
            saved[stage]=data
            if stage=="controls":
                limits=freeze(data)
                require(limits==json.loads((FOLDER/"thresholds.json").read_text()),"threshold drift")
                version=fingerprint(canonical([version,limits]))
        require(reader.keys=={row[0] for row in db.execute("SELECT DISTINCT vote FROM attempts")},
                "unexpected ledger entries")
    observed=assess(fresh,saved["fresh"],limits)
    slices={"all":observed}
    for key,labels in (("source",SOURCES),("band",BANDS)):
        for label in labels:
            slices[label]=[r for r in observed if r[key]==label]
    return dict(config=config,attempts=counts,nominal_by_stage=calls,retries=reader.repairs,
                controls=limits_summary(saved["controls"],limits),
                results={k:stats(v) for k,v in slices.items()},
                stratified_bootstrap95={k:bootstrap(slices[k]) for k in ("all",*SOURCES)},
                promotion_allowed=False,full_calibration=False,verified_frozen_files=19)


def publish(r):
    lines=["# Judge confirmation · bounded diagnostic", "",
           f"Independent {r['config']['model']} judging. All {r['attempts']['valid']} responses validated. "
           f"{sum(r['attempts'].values())}/{CAP} CLI attempts. Full calibration paused.",
           "", "## Repeatability on 12 identical passages", "",
           "| Calls per side | Mean absolute difference | Median | RMS | Inclusive tie cutoff | Max |",
           "|---|---:|---:|---:|---:|---:|"]
    c=r["controls"]
    for k in ("1","2"):
        a=c[k]
        lines.append(f"| {k} | {a['mean_abs']:.3f} | {a['median_abs']:.3f} | {a['rms']:.3f} | {a['inclusive_tie']:.3f} | {a['maximum']:.3f} |")
    lines += ["", "Four isolated scores per passage. Each rating uses the six production weights on a 1–7 scale. "
              "Use all six single-score contrasts and three disjoint two-vs-two splits per passage to estimate the absolute noise distribution. "
              "These contrasts share ratings. The independent unit is the passage. Cutoffs are the smallest gaps covering at least 90% of the respective empirical noise. "
              "A gap equal to the cutoff is a tie. Both cutoffs were frozen before the comparison calls.",
              "", "### Identical-text errors", "",
              "Each cell shows false improvements / differences in either direction, out of 12 fixed comparisons.",
              "", "| Method | No tolerance | Locked tolerance | Leave-one-passage-out tolerance |",
              "|---|---:|---:|---:|"]
    def cell(v):
        return f"{v['false_improvements']} / {v['false_differences']}"
    lines.append(f"| Evidence first | {cell(c['pair'])} | — | — |")
    for k in ("1","2"):
        lines.append(f"| {k} per side | "+" | ".join(cell(c[k][v]) for v in ("zero","locked","leave_one_out"))+" |")
    sensitivity=c["common_threshold"]
    lo,hi=sensitivity["two_minus_one_bootstrap95"]
    lines += ["", f"Using the same {sensitivity['threshold']:.3f} cutoff for both, the fraction of splits showing any false difference "
              f"was {sensitivity['one']:.1%} for single ratings and {sensitivity['two']:.1%} for averages. "
              f"The paired bootstrap interval for the change was {100*lo:.1f} to {100*hi:.1f} percentage points. "
              "This sensitivity check reuses the control set and treats the cutoff as fixed."]
    lines += ["", "The first call for each side is the prespecified one-call comparison. The two-call comparison averages both scores per side. "
              "Leave-one-out estimates recompute the threshold on the other 11 passages. Raw and thresholded split-averaged risks are included in the JSON.",
              "", "## Fresh comparisons", "",
              "Correct / total with 95% Wilson intervals. A tie counts as a miss. Ratio is professional edit / original or chosen / rejected, using the project tokenizer.",
              "", "| Sample | Evidence first | Independent ×1 | Independent ×2 | Order disagreement |",
              "|---|---|---|---|---|"]
    labels={"all":"Balanced sample","lamp":"LAMP test","wpb":"WPB EN fiction",
            "shorter":"<0.90×","within":"0.90–1.10×","longer":">1.10×"}
    for k,v in r["results"].items():
        cells=[]
        for method in METHODS:
            a=v[method]
            lo,hi=a["wilson95"]
            cells.append(f"{a['correct']}/{a['n']} · {a['accuracy']:.1%} ({lo:.1%}–{hi:.1%})")
        lines.append(f"| {labels[k]} | "+" | ".join(cells)+f" | {v['pair']['order_disagreement']}/{v['pair']['n']} |")
    all_rows=r["results"]["all"]
    lines+=["", "Aggregate ties and opposite decisions", ""]
    for label,key in zip(("Evidence first","Independent ×1","Independent ×2"),METHODS):
        a=all_rows[key]
        lines.append(f"- {label} had {a['ties']} ties and {a['opposite']} opposite decisions.")
    lines+=["", "Evidence first uses both orders, actual newlines, and evidence before preference. "
            "Order disagreement includes a Tie in only one order. Independent ratings have no pair position. "
            "The JSON also reports 2,000 stratified paired group-bootstrap draws, including accuracy differences. "
            "Intervals condition on the locked thresholds. Small strata and the balanced design limit generalization. "
            "LAMP measures professional-edit direction as a proxy. WPB measures chosen responses and the two stories may differ. "
            "The combined row is a design average, with no promotion authority.",
            "", "## CLI accounting", "", "| Stage and task | Valid | Repairs |", "|---|---:|---:|"]
    for k,n in sorted(r["nominal_by_stage"].items()):
        lines.append(f"| {k.replace('_',' ')} | {n} | {r['retries'].get(k,0)} |")
    lines+=["", "First and repeat are independent calls. Single-call scores reuse the first half of the two-call experiment. "
            "For three distinct cached references, scoring a new candidate costs one or two isolated calls, compared with six paired calls for both orders. "
            "Cold independent setup adds three or six reference calls per scene. These costs exclude repairs and separate fidelity checks. "
            "The CLI invocation count is measured directly. No writer calls, training, external scoring API or full calibration.",
            "", f"All {r['verified_frozen_files']} frozen files matched. Offline replay verified every request and verdict. No production or promotion changes."]
    lo,hi=r["stratified_bootstrap95"]["all"]["two_minus_pair"]
    lines+=["", "## Recommendation for a later full calibration", "",
            "Use two independent ratings per passage and treat absolute weighted gaps up to and including 0.35 as ties. "
            "Require a strict excess over the cutoff before assigning direction. Keep fidelity separate. "
            "This selects an experimental method for measuring calibration and confers no production authority.",
            "", f"Two scores matched one more reference than evidence-first and produced two more opposite decisions. "
            f"The paired stratified 95% bootstrap interval for the accuracy difference spans {100*lo:.1f} to {100*hi:.1f} percentage points. "
            "The rationale is reduced exposure to order effects and cheaper reuse, with uncertain accuracy gains. "
            "The original separator issue deserves a separately versioned fix before any new production baseline. "
            "Correcting it in the experimental prompt still left 12 order disagreements.",
            "", "Do not tune on these cases. Keep previously exposed groups identified separately in future calibration reports."]
    write_json(OUTPUT/"results.json",r)
    write_atomic(OUTPUT/"REPORT.md","\n".join(lines)+"\n")


if __name__=="__main__":
    publish(replay())
