"""One delayed original-payload attempt for every triple-invalid rating, inside the full budget."""
import argparse
import fcntl
import json
import os
import sqlite3
from contextlib import closing

from scripts.datasets.registry import require, canonical
from scripts.datasets.isolation import fingerprint
from scripts.datasets.fetch import budget
from scripts.datasets.ingest import private_store
from . import MODEL, ROOT
from .full import STORE, Ledger, plan, request, Stop
from .bias import single


def vote_key(version,key,text):
    label=fingerprint(canonical([version,key]))
    return fingerprint(canonical([MODEL,label,single(text)[0]]))


def exhausted(db,version,key,text):
    states=[r[0] for r in db.execute("SELECT state FROM attempts WHERE vote=? ORDER BY id",
                                    (vote_key(version,key,text),))]
    return states.count("invalid")==3 and set(states)<={"quota","invalid"}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute",action="store_true")
    args=parser.parse_args()
    os.umask(0o077)
    with private_store(ROOT):
        budget(ROOT,10_000_000)
        _,tasks,_,cfg=plan()
    with (STORE/"lock").open("a") as lock, closing(sqlite3.connect(STORE/"votes.sqlite")) as db:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        require(json.loads((STORE/"config.json").read_text())==cfg,"configuration changed")
        version=fingerprint(canonical(cfg))
        pending=[(s,k,t) for s,k,t in tasks if exhausted(db,version,k,t)]
        valid=db.execute("SELECT count(*) FROM attempts WHERE state='valid'").fetchone()[0]
        require(valid+len(pending)>=len(tasks),"initial run incomplete")
        print("initially exhausted",len(pending))
        for stage,key,text in pending:
            extra=version+"/recheck"
            if db.execute("SELECT 1 FROM attempts WHERE vote=?",(vote_key(extra,key,text),)).fetchone():
                continue
            total=db.execute("SELECT count(*) FROM attempts").fetchone()[0]
            if not args.execute or total>=cfg["cap"]:
                break
            ledger=Ledger(STORE/"votes.sqlite",total+1)
            try:
                request(ledger,extra,key,text)
            except Stop as exc:
                if str(exc)!="budget":
                    raise
                print(stage,"still invalid")
            else:
                print(stage,"recovered")
        print(dict(db.execute("SELECT state,count(*) FROM attempts GROUP BY state")))


if __name__=="__main__":
    main()
