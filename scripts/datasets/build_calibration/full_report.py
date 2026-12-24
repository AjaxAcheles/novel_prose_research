"""Offline ledger replay. Only aggregate results leave the private store."""
from collections import Counter, defaultdict
from contextlib import closing
import json
import random
import sqlite3
from statistics import mean, median

from scripts.datasets.ingest import digest
from scripts.datasets.isolation import fingerprint
from scripts.datasets.registry import canonical, require
from scripts.prose_common import RUNS, write_json, write_atomic
from . import length_slice, load, MODEL
from .bias_report import Offline, Missing
from .full_recheck import exhausted
from .confirmation_report import verdict, wilson
from .full import DEST, STORE, LIMIT, check_frozen, plan, request
from .report import lengths

DRAWS = 2000
SEED = 3511


def decide(row, scores):
    keys = [(fingerprint(t),i) for t in row["sides"] for i in (0,1)]
    if any(k not in scores for k in keys):
        return None
    a,b,c,d = [scores[k] for k in keys]
    delta = (a+b-c-d)/2
    return dict(decision=verdict(delta,LIMIT),delta=delta/100,
                repeat_disagreement=verdict(a-c,LIMIT)!=verdict(b-d,LIMIT),
                mean_repeat_gap=(abs(a-b)+abs(c-d))/200)


def bootstrap(groups):
    rng=random.Random(SEED)
    units=[(sum(g),len(g)) for _,g in sorted(groups.items())]
    draws=[]
    for _ in range(DRAWS):
        sample=rng.choices(units,k=len(units))
        draws.append(sum(g[0] for g in sample)/sum(g[1] for g in sample))
    draws.sort()
    return [draws[49],draws[1949]]


def summary(rows, decisions):
    complete=[(r,decisions[r["id"]]) for r in rows if decisions.get(r["id"]) is not None]
    n=len(complete)
    totals=Counter(v["decision"] for r,v in complete)
    groups=defaultdict(list)
    for r,v in complete:
        groups[r["group"]].append(v["decision"]=="candidate")
    correct=totals["candidate"]
    ties=totals["Tie"]
    opposite=totals["other"]
    result=dict(eligible=len(rows),complete=n,missing=len(rows)-n,groups=len(groups),
                tiny=len(groups)<10,correct=correct,ties=ties,opposite=opposite)
    if n:
        result.update(accuracy=correct/n,ci95=bootstrap(groups),wilson95=wilson(correct,n),
                      group_equal_weight_accuracy=mean(mean(g) for g in groups.values()),
                      decisive_agreement=correct/(n-ties) if n>ties else None,
                      half_tie_credit=(correct+0.5*ties)/n,
                      mean_gap=mean(v["delta"] for r,v in complete),
                      median_gap=median(v["delta"] for r,v in complete),
                      repeat_disagreement=sum(v["repeat_disagreement"] for r,v in complete),
                      mean_abs_repeat_gap=mean(v["mean_repeat_gap"] for r,v in complete))
    return result


def breakdown(rows,decisions):
    subsets=defaultdict(list)
    for r in rows:
        subsets["prior" if r["prior"] else "unseen"].append(r)
        subsets["genre/"+r["genre"]].append(r)
        subsets["ratio/"+length_slice("lamp",*r["counts"])].append(r)
        if r["source"]=="lamp":
            n=r["edits"]
            subsets["edits/"+("0" if n==0 else "1–5" if n<=5 else "6–10" if n<=10 else "11+")].append(r)
            subsets["model/"+r["models"][0]].append(r)
        else:
            for field,model in zip(("chosen","rejected"),r["models"]):
                subsets[field+"/"+model].append(r)
            shorter=r["counts"][0]<r["counts"][1]
            same=all(r["models"]) and len(set(r["models"]))==1
            for label,ok in (("shorter_chosen",shorter),("same_model",same),("shorter_same",same and shorter)):
                if ok:
                    subsets[label].append(r)
    for key in ("prior","unseen","ratio/shorter","ratio/within","ratio/longer"):
        subsets.setdefault(key,[])
    if rows and rows[0]["source"]=="wpb":
        for key in ("same_model","shorter_chosen","shorter_same"):
            subsets.setdefault(key,[])
    return dict(total=summary(rows,decisions), lengths=lengths(rows),
                strata={k:summary(v,decisions) for k,v in sorted(subsets.items())})


def replay():
    rows,tasks,scores,config=plan()
    require(json.loads((STORE/"config.json").read_text())==config,"configuration drift")
    version=fingerprint(canonical(config))
    missing=Counter()
    exhausted_count=0
    recovered=0
    stage_counts=Counter()
    with closing(sqlite3.connect(":memory:")) as db:
        with closing(sqlite3.connect(f"file:{STORE}/votes.sqlite?mode=ro",uri=True)) as source:
            source.backup(db)
        require(db.execute("PRAGMA integrity_check").fetchone()==("ok",),"ledger integrity")
        db.execute("CREATE INDEX vote_key ON attempts(vote)")
        counts=dict(db.execute("SELECT state,count(*) FROM attempts GROUP BY state"))
        require(sum(counts.values())<=config["cap"],"exceeded cap")
        reader=Offline(db)
        for stage,key,text in tasks:
            reader.arm=stage
            try:
                scores[key]=request(reader,version,key,text)
            except Missing:
                if exhausted(db,version,key,text):
                    exhausted_count+=1
                    try:
                        scores[key]=request(reader,version+"/recheck",key,text)
                    except Missing:
                        missing[stage]+=1
                    else:
                        stage_counts[stage]+=1
                        recovered+=1
                else:
                    missing[stage]+=1
            else:
                stage_counts[stage]+=1
        require({r[0] for r in db.execute("SELECT DISTINCT vote FROM attempts")}<=reader.keys,
                "unrecognized attempt")
        require(len(scores)==config["reused"]+counts.get("valid",0),"missing validated response")
    decisions={r["id"]:decide(r,scores) for r in rows}
    lamp=[r for r in rows if r["source"]=="lamp"]
    wpb=[r for r in rows if r["source"]=="wpb"]
    fiction=[r for r in wpb if r["genre"]=="fiction"]
    locked=[r for r in fiction if r["stage"]=="primary"]
    cohorts={"lamp_test":lamp,"wpb_locked":locked,"wpb_all_fiction":fiction,
             "wpb_whitespace_lock":[r for r in fiction if length_slice("wpb",*r["whitespace"])=="within"]}
    cohorts["wpb_below_lock"]=[r for r in fiction if r["length"]=="shorter"]
    cohorts["wpb_above_lock"]=[r for r in fiction if r["length"]=="longer"]
    for genre in ("role","script","poetry","nonfiction"):
        cohorts["wpb_"+genre]=[r for r in wpb if r["genre"]==genre]
    original,excluded=load()
    retained=[r for r in original if r["source"]=="wpb"]
    complete=sum(d is not None for d in decisions.values())
    check_frozen()
    return dict(version=version,config=config,initially_exhausted=exhausted_count,recovered=recovered,attempts=counts,valid_by_stage=stage_counts,
                invalid_by_stage=reader.repairs,missing_ratings=missing,
                complete=complete==len(rows) and not missing,eligible=len(rows),completed=complete,
                scope="full Phase 1 independent scoring",order_disagreement=None,
                promotion_authority=False,bootstrap_draws=DRAWS,seed=SEED,
                wpb_retained_lengths=lengths(retained),
                exclusions=dict(excluded,wpb_quarantined=39,wpb_outside_reviewed_tags=len(retained)-len(wpb)),
                results={k:breakdown(v,decisions) for k,v in cohorts.items()})


def percent(value):
    return "—" if value is None else f"{value:.1%}"


def line(label,s):
    ci=s.get("ci95")
    interval=f"{percent(ci[0])}–{percent(ci[1])}" if ci else "—"
    return (f"| {label} | {s['complete']}/{s['eligible']} | {s['groups']} | {s['correct']} | {s['ties']} | "
            f"{s['opposite']} | {percent(s.get('accuracy'))} | {interval} |")


def publish(report):
    cfg=report["config"]
    results=report["results"]
    state="complete" if report["complete"] else "partial"
    table=["| Slice | Complete | Groups | Agree | Tie | Opposite | Agreement | 95% CI |",
           "|---|---:|---:|---:|---:|---:|---:|---|"]
    lines=[f"# Full Phase 1 calibration · {state}", "",
        f"{report['completed']}/{report['eligible']} distinct eligible pairs. Independent {MODEL}, "
        "two scores per unique passage using the six existing weights on a 1–7 scale. "
        "An absolute difference of at most 0.35 is a tie. Ties count as misses. Missing pairs are excluded from accuracy.",
        "", "## Primary cohorts", "", *table]
    for name,label in (("lamp_test","LAMP-test"),("wpb_locked","WPB locked fiction")):
        item=results[name]
        lines.append(line(label,item["total"]))
        for key in ("unseen","prior","ratio/shorter","ratio/within","ratio/longer"):
            lines.append(line(label+" · "+key,item["strata"][key]))
    lines+=["","LAMP uses professional edit direction as a proxy. WPB uses chosen over rejected, with an inclusive 0.75–1.30 word-count lock. "
            "The three ratio bands are below 0.90, inclusive 0.90–1.10 and above 1.10. Prior means any group used in smoke, bias or confirmation runs. "
            "Unseen groups provide the cleanest check after choosing the method.",
            "", "## Secondary and sensitivity checks", "",*table]
    for key in ("genre/fiction","genre/nonfiction"):
        if key in results["lamp_test"]["strata"]:
            lines.append(line("LAMP "+key,results["lamp_test"]["strata"][key]))
    for key in ("shorter_chosen","same_model","shorter_same"):
        lines.append(line("WPB locked "+key,results["wpb_locked"]["strata"][key]))
    for k in ("wpb_all_fiction","wpb_below_lock","wpb_above_lock","wpb_whitespace_lock","wpb_role","wpb_script","wpb_poetry","wpb_nonfiction"):
        lines.append(line(k,results[k]["total"]))
    lines.extend(["","## Decision coverage","",
                  "| Set | Decisive / complete | Agreement when decisive | Tie rate | Mean score gap |",
                  "|---|---:|---:|---:|---:|"])
    for key in ("lamp_test","wpb_locked","wpb_all_fiction","wpb_below_lock","wpb_above_lock"):
        stats=results[key]["total"]
        n=stats["complete"]
        if n:
            lines.append(f"| {key} | {n-stats['ties']}/{n} | {percent(stats['decisive_agreement'])} | "
                         f"{percent(stats['ties']/n)} | {stats['mean_gap']:+.3f} |")
    lines.extend(["","Agreement when decisive omits ties. It describes only the subset on which the score gap exceeded the locked threshold. "
                  "The above-lock and below-lock rows use the original inclusive WPB bounds of 0.75 to 1.30. "
                  "These observational slices differ in content as well as length."])
    lengths_all=report["wpb_retained_lengths"]
    lines+=["","Secondary rows overlap the primary cohorts. Nonfiction diagnostics use biography and travel writing. "
            "These genres use the same fiction prompt, so out-of-domain comparisons are exploratory. "
            "The confidence intervals use 2,000 seeded resamples of connected groups within each slice. Interpret fewer than ten groups cautiously.",
            "",f"Across all {lengths_all['n']} retained English WPB pairs, the mean chosen/rejected ratio is "
            f"{lengths_all['mean_ratio']:.3f} and the ratio of total lengths is {lengths_all['ratio_of_totals']:.3f}. "
            f"At least one upstream word count differs on {lengths_all['upstream_disagreements']} pairs. "
            "The lock uses scripts.prose_common.words throughout.",
            "", "## Accounting and boundaries","",
            f"{cfg['passages']} distinct passages. {cfg['reused']} revalidated earlier ratings. "
            f"{sum(report['attempts'].values())}/{cfg['cap']} new CLI attempts, including "
            f"{report['attempts'].get('invalid',0)} invalid replies. Counts are CLI calls, not backend token charges.",
            "", f"Initial ratings that exhausted three attempts totaled {report['initially_exhausted']}. "
            f"The delayed original-prompt pass recovered {report['recovered']}, with unchanged validation and the same overall cap.",
            "", "The JSON records missing work, grouped confidence intervals, model and edit-count breakdowns, and repeatability. "
            "Order disagreement is undefined for isolated ratings. This experiment measures literary direction only. "
            "It does not establish fidelity, material wins, personal verification or promotion eligibility. No production change or Phase 2 work.",
            "", f"Run fingerprint `{report['version']}`."]
    for base in [DEST/"REPORT",RUNS/"portfolio"/report["version"]/"REPORT"]:
        write_json(base.with_suffix(".json"),report)
        write_atomic(base.with_suffix(".md"),"\n".join(lines)+"\n")


if __name__=="__main__":
    result=replay()
    publish(result)
    print(result["completed"],result["attempts"],result["missing_ratings"])
