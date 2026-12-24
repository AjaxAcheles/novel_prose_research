"""Local-only diagnostic. No fitting, threshold choice, text export or remote transport."""
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
import json
from unicodedata import normalize

from .offline_report import recover, analyze
from scripts.prose_reward import DIMENSIONS
from scripts.prose_common import RUNS, read_json, write_json
from scripts.datasets.isolation import fingerprint, tokens
from scripts.datasets.ingest import digest
from scripts.datasets.registry import LOCK, ROOT, require

OUT=RUNS/"calibration/wqrm-audit"


def norm(text):
    return " ".join(tokens(normalize("NFKC",text)))


def examples(lines):
    for line in lines.splitlines():
        if not line.strip():
            continue
        msgs=json.loads(line)["messages"]
        inputs,=[item["content"] for item in msgs if item["role"]=="user"]
        body,_,tail=inputs.partition("\n\nYou must produce your answer")
        require(tail,"missing output instruction")
        if "\n\nParagraph 1:\n" in body:
            left,sep,right=body.split("\n\nParagraph 1:\n",1)[1].partition("\n\nParagraph 2:\n")
            require(sep and left and right,"malformed pair")
            yield left,right
        else:
            yield (body.split("\n\nParagraph:\n",1)[1],)


def match(groups,records):
    index=defaultdict(list)
    sides=set()
    pairs=set()
    for record in records:
        fields=tuple(norm(s) for s in record)
        if len(fields)==2:
            pairs.add(tuple(sorted(fields)))
        for t in fields:
            if t in sides:
                continue
            sides.add(t)
            block=shingles(t)
            for g in block:
                index[g].append(t)
    result={}
    for split,items in groups.items():
        hits=Counter()
        for row in items:
            a,b=[norm(row[k]) for k in ("preedit","postedit")]
            hits["pre"]+=a in sides
            hits["post"]+=b in sides
            hits["either"]+=a in sides or b in sides
            hits["both"]+=a in sides and b in sides
            hits["pair"]+=tuple(sorted((a,b))) in pairs
            if split=="test":
                near=False
                for t in (a,b):
                    block=shingles(t)
                    candidates=Counter(v for g in block for v in index[g])
                    if any(n>=.5*min(len(block),len(shingles(v))) for v,n in candidates.items()):
                        near=True
                hits["near_or_exact"]+=near
        result[split]=dict(n=len(items),**hits)
    return dict(rows=len(records),distinct_paragraphs=len(sides),**result)


def shingles(t):
    ts=t.split()
    return {tuple(ts[i:i+8]) for i in range(len(ts)-7)}


def exposure(rows):
    sources=read_json(LOCK)["portfolio_acquisition"]
    lamp=sources["lamp"]
    def source(key):
        ref=lamp["files"][key]
        p=ROOT/ref["path"]
        require(digest(p)==ref["sha256"],"source drift")
        return p.read_text()
    groups=defaultdict(list)
    for row in json.loads(source("Writing_Alignment/LAMP/LAMP-train-val-test.json")):
        groups[row["data-split"]].append(row)
    require(Counter(tuple(sorted((norm(r['preedit']),norm(r['postedit'])))) for r in groups["test"])==
            Counter(tuple(sorted(map(norm,r["sides"]))) for r in rows if r["source"]=="lamp"),"test cohort drift")
    result=dict(lamp_revision=lamp["revision"],wqrm_revision=sources["wqrm"]["revision"])
    records=list(examples(source("WritingRewards/training/Llama/data/lamp-PR/train_dataset.json")))
    require(len(records)==3692,"unexpected PR count")
    result["PR_train"]=match(groups,records)
    result["PR_test"]=match(groups,list(examples(source("WritingRewards/training/Llama/data/lamp-PR/test_dataset.json"))))
    pre=json.loads(source("WritingRewards/content_quality_experiment/lamp_PRE_train.json"))
    base=[r for r in pre if "original_id" in r]
    result["PR_matches_PRE_base"]=Counter(tuple(map(norm,x)) for x in records)==Counter(
        (norm(r["paragraph"]),) if "paragraph" in r else (norm(r["paragraph1"]),norm(r["paragraph2"])) for r in base)
    ids={r["original_id"] for r in base}
    result["base_id_hits"]={k:sum(r["id"] in ids for r in v) for k,v in groups.items()}
    result["split_ids"]={k:len({r["id"] for r in v}) for k,v in groups.items()}
    result["test_ids_also_in_train"]=len({r["id"] for r in groups["test"]}&{r["id"] for r in groups["train"]})
    train_prompts={norm(r["instruction"]) for r in groups["train"]}
    result["test_rows_sharing_train_prompt"]=sum(norm(r["instruction"]) in train_prompts for r in groups["test"])
    wq=json.loads(source("WritingRewards/WQ-benchmark-data/wq_lamp-test.json"))
    result["WQ_benchmark"]=match(groups,[(r["paragraph1"],r["paragraph2"]) for r in wq])
    result["available_modernbert_files"]={k:v["bytes"] for k,v in lamp["files"].items() if "ModernBert" in k}
    return result


def midranks(values):
    order=sorted(values)
    return [(bisect_left(order,x)+bisect_right(order,x)+1)/2 for x in values]


def compare(records):
    out={}
    by_axis={key:[v[key] for pair in records for v in pair] for key in ("WQRM","weighted","without_rhythm")}
    # Both sides pooled without labels. Equal midrank weights, descriptive within each cohort only.
    by_axis["exploratory_mean_rank"]=[(a+b)/2 for a,b in zip(midranks(by_axis["WQRM"]),midranks(by_axis["weighted"]))]
    for key,v in by_axis.items():
        r=analyze(list(zip(v[::2],v[1::2])))
        out[key]={k:r[k] for k in ("n","auc","paired")}|r["thresholds"]["0"]
    agree=[a["WQRM"]>b["WQRM"] for a,b in records if (a["WQRM"]-b["WQRM"])*(a["weighted"]-b["weighted"])>0]
    out["strict_consensus"]=dict(covered=len(agree),correct=sum(agree),coverage=len(agree)/len(records),
                                 accuracy=sum(agree)/len(agree) if agree else None)
    return out


def main():
    rows,values=recover()
    wq=read_json(ROOT/"offline_v1/wqrm.json")
    require(wq["scores"].keys()==values.keys(),"passage drift")
    prior=read_json(RUNS/"calibration/offline/REPORT.json")
    require(wq["revision"]==prior["model"]["revision"],"revision drift")
    for key,v in values.items():
        v["WQRM"]=wq["scores"][key]
        v["without_rhythm"]=round((v["weighted"]-DIMENSIONS["rhythm"]*v["rhythm"])/(1-DIMENSIONS["rhythm"]),10)
    groups=defaultdict(list)
    for r in rows:
        pair=[values[fingerprint(t)] for t in r["sides"]]
        groups["all"].append(pair)
        if r["source"]=="lamp":
            groups["lamp_test"].append(pair)
        else:
            groups["wpb_"+r["genre"]].append(pair)
            if r["stage"]=="primary":
                groups["wpb_locked"].append(pair)
    results={name:compare(data) for name,data in groups.items()}
    for group,out in results.items():
        for key in ("WQRM","weighted"):
            require(all(out[key][m]==prior["results"][group][key][m] for m in ("n","auc","paired")),"offline report drift")
    stats=exposure(rows)
    write_json(OUT/"audit.json",dict(api_calls=0,exposure=stats,results=results,promotion_authority=False))
    print(stats)
    for name in ("lamp_test","wpb_locked","wpb_fiction","all"):
        print(name,[(k,round(r["paired"],4),round(r["auc"],4)) for k,r in results[name].items() if "paired" in r],
              results[name]["strict_consensus"])


if __name__=="__main__":
    main()
