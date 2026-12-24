"""Bounded confirmation. Score controls, freeze tie thresholds, then unseal paired comparisons."""
import argparse
import fcntl
import json
import os
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import combinations
from pathlib import Path

from scripts.datasets.fetch import budget
from scripts.datasets.ingest import digest, private_store
from scripts.datasets.isolation import fingerprint
from scripts.datasets.registry import ROOT, canonical, require
from scripts.evaluate_prose import pairwise
from scripts.prose_common import write_json
from . import load, select, length_slice, MODEL
from .__main__ import configuration
from .bias import cases, single, variant
from .checkpoints import Ledger, Stop, InvalidVotes

FOLDER = ROOT / "confirmation_v1"
SEED = 7919
CAP = 240
BANDS = ("shorter", "within", "longer")
SOURCES = ("lamp", "wpb")


def assign(rows):
    smoke = select(rows)
    probe = list(cases(rows))
    for folder,items in [("public_calibration",smoke),("position_bias_v1",probe)]:
        private = json.loads((ROOT/folder/"results.json").read_text())
        require(set(private["results" if folder=="public_calibration" else "records"]) ==
                {r["id"] for r in items}, "prior exposure changed")
    seen_ids = {r["id"] for r in smoke+probe}
    seen = {r["group"] for r in rows if r["id"] in seen_ids}
    require(len(seen)==52, "unexpected exposure")
    rng = random.Random(SEED)
    controls, fresh = [], []
    # Sample groups first, then one pair within each group. No score-dependent filtering.
    for source in SOURCES:
        for band in BANDS:
            pool = {}
            for r in rows:
                if (r["source"]!=source or r["group"] in seen or r["genre"]!="fiction"
                    or (source=="wpb" and length_slice("wpb",*r["counts"])!="within")
                    or length_slice("lamp",*r["counts"])!=band):
                    continue
                pool.setdefault(r["group"],[]).append(r)
            require(len(pool)>=6, "insufficient independent groups")
            for i,g in enumerate(rng.sample(sorted(pool),6)):
                r = rng.choice(pool[g])
                sides = r["sides"]
                if i<2:
                    sides = (sides[i],)*2
                item = dict(id=r["id"], source=source, group=g, band=band, sides=sides)
                (controls if i<2 else fresh).append(item)
                seen.add(g)
    require(len(seen)==88 and len(controls)==12 and len(fresh)==24, "group collision")
    return controls,fresh


def noise(scores, repeats):
    # Exact integer hundredths, with half-steps for averaged ratings.
    require(len(scores)==4 and repeats in (1,2),"expected four independent scores")
    if repeats==1:
        return [abs(a-b) for a,b in combinations(scores,2)]
    return [abs(scores[0]+scores[i]-sum(scores[j] for j in range(1,4) if i!=j))/2 for i in range(1,4)]


def threshold(series,repeats):
    gaps=sorted(x for scores in series for x in noise(scores,repeats))
    return gaps[(9*len(gaps)-1)//10]


def order(row,version):
    return fingerprint(canonical([version,row["id"]]))


def run_one(r, task, ledger, version):
    key=order(r,version)
    if task!="pair":
        prompt,validate=single(r["sides"][int(task[0])])
        return ledger.request(None,prompt,key+"-"+task,validate)
    def request(judge,prompt,label,validate):
        def checked(obj):
            require(list(obj)==["evidence","dimensions","margin","preference"],"response order")
            return validate(obj)
        corrected=variant(variant(prompt,"evidence"),"newline")
        require("\n\n{" in corrected, "missing actual separator")
        return ledger.request(None,corrected,label,checked)
    result=pairwise({"metadata":{}},*r["sides"],ledger,key,rng=random.Random(key),
                    calibration="",always_judge=True,always_swap=True,request_json=request)
    votes=result["votes"]
    require(sorted(v["candidate_side"] for v in votes)==["A","B"],"lost swap")
    return dict(scores=[v["candidate_score"] for v in votes],raw=[v["raw_preference"] for v in votes],
                decision=result["decision"])


TASKS=("00","10","01","11","pair")


def series(values):
    return [values[k] for k in TASKS[:4]]


def freeze(results):
    seq=[series(v) for v in results.values()]
    require(len(seq)==12,"incomplete controls")
    return {str(n):threshold(seq,n) for n in (1,2)}


def plan():
    rows,_ = load()
    baseline=configuration(select(rows))
    require(fingerprint(canonical(baseline))==(ROOT/"public_calibration/version").read_text(), "baseline drift")
    controls,fresh=assign(rows)
    config=dict(seed=SEED,model=MODEL,cap=CAP,nominal=216,baseline=fingerprint(canonical(baseline)),
                assignment=fingerprint(canonical([controls,fresh])),
                code=digest(Path(__file__)),bias=digest(Path(__file__).with_name("bias.py")),
                tie="inclusive nearest-rank p90 of all disjoint control differences per repeat count")
    return controls,fresh,config


def pin(name,obj):
    path=FOLDER/name
    if path.exists():
        require(json.loads(path.read_text())==obj,"frozen confirmation drift")
    else:
        write_json(path,obj)


def stage(rows,version,ledger,name):
    tasks=[(r,k) for r in rows for k in TASKS]
    random.Random(SEED+len(rows)).shuffle(tasks)
    results={}
    failures=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs={pool.submit(run_one,r,k,ledger,version):(r,k) for r,k in tasks}
        for job in as_completed(jobs):
            row,k=jobs[job]
            try:
                results.setdefault(row["id"],{})[k]=job.result()
            except (Stop,InvalidVotes) as exc:
                failures.append(str(exc) or "invalid")
                ledger.stop.set()
            except Exception:
                ledger.stop.set()
                raise
            if len(failures)==1 or sum(map(len,results.values()))%5==0:
                print(name,ledger.counts(),failures[:1],flush=True)
    require(not failures and all(len(results.get(r["id"],{}))==5 for r in rows),"stage incomplete")
    pin(name+".json",results)
    return results


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute",action="store_true")
    args=parser.parse_args()
    os.umask(0o077)
    with private_store(ROOT):
        budget(ROOT,60_000_000)
        controls,fresh,config=plan()
        version=fingerprint(canonical(config))
        print(version,len(controls),len(fresh),config["cap"],flush=True)
        if not args.execute:
            return
        FOLDER.mkdir(exist_ok=True)
    with (FOLDER/"lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        pin("config.json",config)
        ledger=Ledger(FOLDER/"votes.sqlite",CAP)
        base=stage(controls,version,ledger,"controls")
        limits=freeze(base)
        pin("thresholds.json",limits)
        print("locked thresholds in hundredths",limits,flush=True)
        stage(fresh,fingerprint(canonical([version,limits])),ledger,"fresh")
        print("confirmation complete",ledger.counts())


if __name__=="__main__":
    main()
