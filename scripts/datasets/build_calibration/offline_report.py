"""Read-only Phase 1 replay with retrospective discrimination diagnostics."""
import json
import sqlite3
from bisect import bisect_left, bisect_right
from collections import defaultdict
from contextlib import closing
from statistics import mean
from unittest.mock import patch

from scripts.datasets.registry import ROOT, require, canonical
from scripts.datasets.isolation import fingerprint
from scripts.prose_common import RUNS, write_json, write_atomic
from scripts.prose_reward import DIMENSIONS
from . import full
from .bias_report import Offline, Missing
from .full_recheck import exhausted


def recover():
    previous=defaultdict(list)

    class Capture(Offline):
        def request(self, judge, prompt, label, validate):
            def checked(reply):
                total=validate(reply)
                text=json.loads(prompt.split("\n\n",1)[1])["passage"]
                previous[fingerprint(text)].append((total,reply["scores"]))
                return total
            return super().request(judge,prompt,label,checked)

    # Use the original cache traversal to preserve duplicate-text and repeat ordering.
    with patch.object(full,"Offline",Capture):
        rows,tasks,known,config=full.plan()
    require(json.loads((full.STORE/"config.json").read_text())==config,"config drift")
    version=fingerprint(canonical(config))
    scores={k:previous[k[0]][k[1]] for k in known}
    require(all(scores[k][0]==v for k,v in known.items()),"cache order")
    with closing(sqlite3.connect(":memory:")) as db:
        with closing(sqlite3.connect(f"file:{full.STORE}/votes.sqlite?mode=ro",uri=True)) as source:
            source.backup(db)
        db.execute("CREATE INDEX vote_key ON attempts(vote)")
        reader=Capture(db)
        for stage,key,text in tasks:
            try:
                total=full.request(reader,version,key,text)
            except Missing:
                require(exhausted(db,version,key,text),"unexpected missing rating")
                total=full.request(reader,version+"/recheck",key,text)
            scores[key]=previous[key[0]][-1]
            require(scores[key][0]==total,"score mismatch")
    require(len(scores)==2600 and len(rows)==658,"incomplete replay")
    return rows,{k:{axis:(v[axis]+scores[k,1][1][axis])/2 for axis in DIMENSIONS}
                 | {"weighted":(s+scores[k,1][0])/200} for (k,i),(s,v) in scores.items() if i==0}


def analyze(pairs):
    n=len(pairs)
    negatives=sorted(b for a,b in pairs)
    auc=sum(bisect_left(negatives,a)+bisect_right(negatives,a) for a,b in pairs)/(2*n*n)
    gaps=[round(a-b,10) for a,b in pairs]
    thresholds={}
    for t in (0,.05,.1,.2,.3,.35,.4,.5,.6,.75,1):
        wins=sum(g>t for g in gaps)
        losses=sum(g< -t for g in gaps)
        decisive=wins+losses
        thresholds[str(t)]=dict(correct=wins,opposite=losses,ties=n-decisive,
            accuracy=wins/n,coverage=decisive/n,conditional=wins/decisive if decisive else None)
    return dict(n=n,auc=auc,mean_gap=mean(gaps),paired=(thresholds["0"]["correct"]+
                .5*thresholds["0"]["ties"])/n,thresholds=thresholds)


def main():
    rows,values=recover()
    model=json.loads((ROOT/"offline_v1/wqrm.json").read_text())
    require(model["scores"].keys()==values.keys(),"passage mismatch")
    for k,v in values.items():
        v["WQRM"]=model["scores"][k]
    cohorts=defaultdict(list)
    for r in rows:
        pair=[values[fingerprint(t)] for t in r["sides"]]
        cohorts["all"].append(pair)
        if r["source"]=="lamp":
            cohorts["lamp_test"].append(pair)
        else:
            cohorts["wpb_"+r["genre"]].append(pair)
            if r["stage"]=="primary":
                cohorts["wpb_locked"].append(pair)
    results={name:{axis:analyze([(a[axis],b[axis]) for a,b in pairs])
                  for axis in ["weighted","WQRM",*DIMENSIONS]} for name,pairs in cohorts.items()}
    original=json.loads((full.DEST/"REPORT.json").read_text())
    for cohort in ("lamp_test","wpb_locked","wpb_fiction"):
        prior=original["results"]["wpb_all_fiction" if cohort=="wpb_fiction" else cohort]["total"]
        require(all(prior[k]==results[cohort]["weighted"]["thresholds"]["0.35"][k]
                    for k in ("correct","opposite","ties")),"frozen result mismatch")
    full.check_frozen()
    out=RUNS/"calibration/offline"
    write_json(out/"REPORT.json",dict(results=results,model={k:v for k,v in model.items() if k!="scores"},
        api_calls=0,passages=len(values),promotion_authority=False))
    lines=["# Phase 1 retrospective","",
        "658 pairs, 1,300 distinct passages, 2,600 cached ratings, zero API calls. No fitting or threshold selection.",
        "LAMP uses professional editing as a preference proxy. WPB locked is a subset of fiction. Pooled results mix tasks.",
        "ROC AUC compares each preferred score against all other-side scores in its cohort, counting ties half. Paired concordance compares matched passages with half tie credit. Pairwise counts below use strict wins.",
        "WQRM uses the local Salesforce regression head on paragraph representations (0–10), averaging paragraphs equally and length-weighting 512-token chunks within each. Codex uses two scores averaged per passage (1–7). Thresholds across models differ in scale. WQRM exposure to related evaluation data cannot be ruled out.",
        "The JSON includes full threshold sweeps for every dimension and cohort. These exploratory diagnostics confer no promotion authority.",""]
    for name,axes in results.items():
        lines.extend([f"## {name} ({axes['weighted']['n']})","",
            "|Score|ROC AUC|Paired concordance|Mean gap|Wins / ties / losses at zero|",
            "|---|---:|---:|---:|---:|"])
        for axis,r in axes.items():
            z=r["thresholds"]["0"]
            lines.append(f"|{axis}|{r['auc']:.3f}|{r['paired']:.3f}|{r['mean_gap']:+.3f}|{z['correct']} / {z['ties']} / {z['opposite']}|")
        lines.extend(["","|Score|Tie band ±|Accuracy|Decided|Accuracy when decided|","|---|---:|---:|---:|---:|"])
        for axis in ("weighted","WQRM"):
            for t,s in axes[axis]["thresholds"].items():
                cond="—" if s["conditional"] is None else f"{s['conditional']:.1%}"
                lines.append(f"|{axis}|{t}|{s['accuracy']:.1%}|{s['coverage']:.1%}|{cond}|")
        lines.append("")
    write_atomic(out/"REPORT.md","\n".join(lines))


if __name__=="__main__":
    main()
