"""Read-only reconstruction of position tests with no live transport."""
import json
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing

from scripts.datasets.registry import canonical, require
from scripts.datasets.isolation import fingerprint
from scripts.prose_common import RUNS, write_json, write_atomic, json_reply
from . import MODEL
from .bias import plan, trial, FOLDER, BASE, CAP, TARGET, ARMS
from .bias_audit import REPAIR

DEST = RUNS / "calibration" / "position_bias"


class Missing(Exception):
    pass


class Offline:
    def __init__(self, db):
        self.db = db
        self.keys = set()
        self.repairs = Counter()
        self.arm = None

    def request(self, judge, prompt, label, validate):
        key = fingerprint(canonical([MODEL,label,prompt]))
        require(key not in self.keys,"duplicate vote key")
        self.keys.add(key)
        rows = self.db.execute("SELECT request,state,reply FROM attempts WHERE vote=? ORDER BY id",
                               (key,)).fetchall()
        for i,(request,state,reply) in enumerate(rows):
            require(request==fingerprint(prompt),"request drift")
            if state=="valid":
                require(i==len(rows)-1,"repeated accepted vote")
                return validate(json_reply(reply))
            require(reply is None,"unexpected cached text")
            if state=="invalid":
                self.repairs[self.arm]+=1
                prompt+=REPAIR
        raise Missing()


def summary(outcomes, arm):
    counts = Counter(x["decision"] for x in outcomes)
    result = dict(n=len(outcomes),reference=counts["candidate"],other=counts["other"],ties=counts["Tie"])
    if arm=="solo":
        return dict(result, absolute_gaps=sorted(abs(v["gap"]) for v in outcomes))
    votes = Counter(c for x in outcomes for c in x["raw"])
    patterns = Counter(x["raw"] for x in outcomes)
    return dict(result, A=votes["A"], B=votes["B"], tie_votes=votes["T"],
                first_displayed=votes["B" if arm=="reverse_keys" else "A"],
                disagreement=sum(x["scores"][0]!=x["scores"][1] for x in outcomes),
                two_correct=sum(x["scores"]==[1,1] for x in outcomes),
                patterns=patterns)


def matched(records):
    # Reversing key order keeps labels fixed in the corresponding call.
    # Match against the OTHER call to keep the physical text order fixed.
    out = Counter()
    for arms in records.values():
        if BASE not in arms or "reverse_keys" not in arms:
            continue
        base = arms[BASE]["raw"]
        reverse = arms["reverse_keys"]["raw"]
        for x,y in zip(base,reverse[::-1]):
            out["orders"]+=1
            if "T" in (x,y):
                out["involving_tie"]+=1
            elif x==y:
                out["same_letter"]+=1
            else:
                out["same_displayed_text"]+=1
    return out


def rebuild():
    tasks, config = plan()
    private = json.loads((FOLDER/"results.json").read_text())
    require(config==private["config"],"changed configuration")
    version = fingerprint(canonical(config))
    groups = defaultdict(list)
    records = defaultdict(dict)
    with closing(sqlite3.connect(f"file:{FOLDER}/votes.sqlite?mode=ro",uri=True)) as db:
        require(db.execute("pragma integrity_check").fetchone()==("ok",),"ledger integrity")
        counts = dict(db.execute("SELECT state,count(*) FROM attempts GROUP BY state"))
        require(sum(counts.values())<=CAP and not counts.get("pending"),"unsettled ledger")
        replay = Offline(db)
        for row,arm in tasks:
            replay.arm = arm
            try:
                value = trial(row,arm,replay,version)
            except Missing:
                require(arm not in private["records"].get(row["id"],{}),"missing checkpoint")
                continue
            require(value==private["records"][row["id"]][arm],"checkpoint mismatch")
            records[row["id"]][arm] = value
            groups[arm,row["kind"]].append(value)
            if row["kind"]=="fresh":
                groups[arm,row["source"]].append(value)
        require({x[0] for x in db.execute("SELECT DISTINCT vote FROM attempts")}<=replay.keys,
                "unrecognized attempt")
    arms = {a:{k:summary(groups[a,k],a) for k in ("identity","damage","fresh","lamp","wpb")} for a in ARMS}
    return dict(config=config, version=version, attempts=counts, rejected_by_arm=replay.repairs,
                comparisons=sum(map(len,records.values())), complete=counts.get("valid")==TARGET,
                results=arms, matched_display_order=matched(records), promotion_allowed=False,
                full_calibration=False)


def publish(report):
    lines=["# Codex position-bias investigation", "",
           f"{report['comparisons']}/48 comparisons with {sum(report['attempts'].values())}/112 CLI attempts. "
           f"Validated {report['attempts'].get('valid',0)}/96 replies.",
           "", "## Six fresh comparisons", "",
           "| Method | Matched reference | Opposite | Aggregate ties | Order disagreement | A / B / Tie votes | First displayed |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for arm,t in report["results"].items():
        r = t["fresh"]
        detail = ("— | — | —" if arm=="solo" else
                  f"{r['disagreement']} | {r['A']} / {r['B']} / {r['tie_votes']} | {r['first_displayed']}")
        lines.append(f"| {arm} | {r['reference']} | {r['other']} | {r['ties']} | {detail} |")
    lines+=["","## Reference direction by source and control performance","",
            "| Method | LAMP professional proxy | WPB chosen | Identity ties | Clean preferred |",
            "|---|---:|---:|---:|---:|"]
    for arm,t in report["results"].items():
        fields = [f"{t[k][key]}/{t[k]['n']}" if t[k]["n"] else "—"
                  for k,key in (("lamp","reference"),("wpb","reference"),("identity","ties"),("damage","reference"))]
        lines.append("| "+arm+" | "+" | ".join(fields)+" |")
    lines+=["", "Each paired comparison used both text orders. Opposing preferences yield an aggregate tie. "
            "The reverse_keys condition presents B first. The newline condition changes only the separator. "
            "Evidence-first requires evidence and dimension scores before preference and explicitly cautions against position bias.",
            "", "Solo uses separate calls with a seven-point scale, comparing weighted scores with exact equality as a tie. "
            "There is no displayed pair. Its order disagreement is undefined. See the JSON for identical-text score gaps.",
            "", "All groups were excluded from the original smoke sample. The controls comprise two identical pairs, "
            "two repeated spans and two word-deletion cases. The six fresh comparisons are exploratory. "
            "Each source has only three pairs. WPB can compare different stories and the production rubric emphasizes preservation.",
            "", "No changes to production judging, human verification, promotion or scheduled transfers. Full calibration remains paused."]
    write_json(DEST/"report.json",report)
    write_atomic(DEST/"REPORT.md","\n".join(lines)+"\n")


if __name__=="__main__":
    result = rebuild()
    publish(result)
    print(result["attempts"], result["matched_display_order"])
