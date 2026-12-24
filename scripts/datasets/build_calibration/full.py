"""Full independent calibration. No production integration or shared report writes."""
import argparse
import fcntl
import json
import math
import os
import random
import sqlite3
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
from pathlib import Path

from scripts.datasets.fetch import budget
from scripts.datasets.ingest import private_store, digest
from scripts.datasets.isolation import fingerprint
from scripts.datasets.registry import ROOT, canonical, require
from scripts.prose_common import RUNS, write_json
from . import MODEL, load, select, locked
from . import bias, confirm
from .bias_report import Offline, Missing
from .checkpoints import Ledger, Stop, InvalidVotes

DEST = RUNS/"calibration/full"
STORE = ROOT/"phase1_full_v1"
LIMIT = 35  # inclusive, in hundredths
STAGES = ("primary","unlocked","secondary")
NONFICTION = {"人物传记", "旅行游记"}


def check_frozen():
    lines=(DEST/"frozen.sha256").read_text().splitlines()
    require(len(lines)==27,"incomplete baseline inventory")
    for line in lines:
        sha,path=line.split("  ",1)
        require(digest(Path(path))==sha,"frozen artifact drift")


def eligible(rows):
    # Keep previously reviewed tag classes and add explicit biography/travel diagnostics.
    categories={}
    for a in locked():
        if a["source"]=="wpb":
            path=ROOT/"raw/wpb"/a["revision"]/a["path"]
            for i,item in enumerate(json.loads(path.read_text())):
                if item["tag"] in NONFICTION:
                    categories[fingerprint(canonical([a["sha256"],str(i)]))]="nonfiction"
    selected=[]
    for r in rows:
        genre=categories.get(r["id"],r["genre"])
        if r["source"]=="lamp":
            stage="primary"
        elif genre=="fiction":
            stage="primary" if r["length"]=="within" else "unlocked"
        elif genre in {"script","role","poetry","nonfiction"}:
            stage="secondary"
        else:
            continue
        selected.append(dict(r,stage=stage,genre=genre))
    require(sum(r["source"]=="lamp" for r in selected)==215 and
            sum(r["source"]=="wpb" and r["stage"]=="primary" for r in selected)==100,
            "changed selection")
    return selected


def cached(rows):
    # Revalidate every reused single-passage response by original key and exact prompt.
    controls,fresh,config=confirm.plan()
    require(json.loads((confirm.FOLDER/"config.json").read_text())==config,"changed confirmation")
    limits=json.loads((confirm.FOLDER/"thresholds.json").read_text())
    require(limits["2"]==LIMIT,"threshold drift")
    previous=defaultdict(list)
    with closing(sqlite3.connect(f"file:{confirm.FOLDER}/votes.sqlite?mode=ro",uri=True)) as db:
        reader=Offline(db)
        version=fingerprint(canonical(config))
        for name,items in [("controls",controls),("fresh",fresh)]:
            saved=json.loads((confirm.FOLDER/(name+".json")).read_text())
            for row in items:
                for task in ("00","01") if name=="controls" else confirm.TASKS[:4]:
                    value=confirm.run_one(row,task,reader,version)
                    require(value==saved[row["id"]][task],"changed score")
                    previous[row["sides"][int(task[0])]].append(value)
            version=fingerprint(canonical([version,limits]))
    probe=list(bias.cases(rows))
    cfg=json.loads((bias.FOLDER/"config.json").read_text())
    require(cfg["implementation"]==config["bias"] and cfg["baseline"]==config["baseline"]
            and cfg["assignments"]==fingerprint(canonical(probe)) and cfg["model"]==MODEL,"probe drift")
    with closing(sqlite3.connect(f"file:{bias.FOLDER}/votes.sqlite?mode=ro",uri=True)) as db:
        reader=Offline(db)
        for row in probe:
            label=fingerprint(canonical([fingerprint(canonical(cfg)),row["id"],"solo"]))
            for i,text in enumerate(row["sides"]):
                if row["kind"]=="damage" and i==1:
                    continue
                prompt,validate=bias.single(text)
                previous[text].append(reader.request(None,prompt,label+str(i),validate))
    ids={r["id"] for r in select(rows)+probe+controls+fresh}
    seen={r["group"] for r in rows if r["id"] in ids}
    require(len(seen)==88,"changed prior groups")
    return previous,seen


def plan():
    check_frozen()
    rows,_=load()
    prev,seen=cached(rows)
    chosen=eligible(rows)
    known={}
    tasks=[]
    visited=set()
    for stage in STAGES:
        group=[r for r in chosen if r["stage"]==stage]
        random.Random("phase1-"+stage).shuffle(group)
        for row in group:
            row["prior"]=row["group"] in seen
            for text in row["sides"]:
                token=fingerprint(text)
                if token in visited:
                    continue
                visited.add(token)
                for i in (0,1):
                    key=(token,i)
                    if i<len(prev[text]):
                        known[key]=prev[text][i]
                    else:
                        tasks.append((stage,key,text))
    config=dict(model=MODEL,method="independent x2",tie_hundredths=LIMIT,
                sources=fingerprint(canonical(chosen)),frozen=digest(DEST/"frozen.sha256"),
                code=digest(Path(__file__)),reused=len(known),passages=len(visited),
                planned=len(tasks),cap=math.ceil(len(tasks)*1.1),
                stages=Counter(s for s,k,t in tasks))
    require(len(tasks)+len(known)==2*len(visited),"inconsistent request plan")
    return chosen,tasks,known,config


def request(ledger,version,key,text):
    prompt,validate=bias.single(text)
    return ledger.request(None,prompt,fingerprint(canonical([version,key])),validate)


def run(tasks,config,workers):
    path=STORE/"config.json"
    if path.exists():
        require(json.loads(path.read_text())==config,"full calibration configuration drift")
    else:
        write_json(path,config)
    version=fingerprint(canonical(config))
    ledger=Ledger(STORE/"votes.sqlite",config["cap"])
    for stage in STAGES:
        pending=[(k,t) for s,k,t in tasks if s==stage]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures=[pool.submit(request,ledger,version,k,t) for k,t in pending]
            for n,future in enumerate(as_completed(futures),1):
                try:
                    future.result()
                except InvalidVotes:
                    print("invalid after three attempts",stage,flush=True)
                except Stop as exc:
                    ledger.stop.set()
                    print("halt",str(exc),ledger.counts(),flush=True)
                    break
                except Exception:
                    ledger.stop.set()
                    raise
                if n%25==0 or n==len(futures):
                    print(stage,n,len(futures),ledger.counts(),flush=True)
        if ledger.stop.is_set():
            print("stopped",ledger.counts(),flush=True)
            raise SystemExit(2)
    check_frozen()
    print("finished",ledger.counts(),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute",action="store_true")
    parser.add_argument("--workers",type=int,choices=range(1,13),default=8)
    args=parser.parse_args()
    os.umask(0o077)
    with private_store(ROOT):
        budget(ROOT,160_000_000)
        rows,tasks,known,cfg=plan()
        print(cfg,Counter((x["source"],x["genre"],x["stage"]) for x in rows),flush=True)
        if not args.execute:
            return
        STORE.mkdir(exist_ok=True)
    with (STORE/"lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(tasks,cfg,args.workers)


if __name__=="__main__":
    main()
