"""Bounded five-work pilot. Use outlines, then pilot with the reviewed input digest."""
import argparse
import os
from scripts.datasets.ingest import private_store
from scripts.datasets.registry import ROOT, canonical, require
from scripts.datasets.isolation import fingerprint
from scripts.prose_common import RUNS, words, read_json, write_json
from . import WORK, select
from .review import freeze, outlines, review_key, assess, passes, Ledger, MODEL
from .writers import Writer, MODELS, SYNTHETIC, generate
from .drafting import pilot_gate

DEST=RUNS/"tmas-pilot"


def pilot(scenes,infos,reviewed):
    require(review_key(scenes,infos)==reviewed,"grounding review absent or stale")
    ledger=Ledger(WORK/"codex.sqlite",24)
    writer=Writer()
    summary=dict(outliner_and_judge=MODEL,workers=1,temperature=.9,token_cap=6548,split="train",
                 inventory=read_json(WORK/"reservation.json")["stats"],routes={},expanded=False,
                 review="pending",pilot_exit_gate_passed=False)
    for model in MODELS:
        route=summary["routes"][model]=dict(results=[])
        synthetic,call=writer.call(model,"synthetic",SYNTHETIC)
        route["synthetic_words"]=len(words(synthetic))
        require(50<=route["synthetic_words"]<=350,"synthetic response out of scope")
        for i,(scene,info) in enumerate(zip(scenes,infos,strict=True)):
            text,history=generate(writer,model,i,scene,info)
            row=dict(slot=i+1,requested=scene["requested"],target=scene["counts"][1],
                     attempts=len(history),seconds=round(sum(h["seconds"] for h in history),2),
                     words=history[-1]["words"],overlap=history[-1]["eight_gram_overlap"],
                     ratio=history[-1]["ratio"],passed=False,observed=None)
            assessment=None
            if text is not None:
                label=fingerprint(canonical([model,scene["work"],text]))
                assessment=assess(ledger,info,text,label)
                beats=assessment["beat_scores"]
                row.update(passed=passes(assessment),observed=assessment["tier"],
                    coverage=sum(beats)/len(beats),omissions=len(assessment["omissions"]),
                    critical=len(assessment["critical_errors"]),duplication=assessment["duplication"])
            write_json(WORK/f"result-{MODELS.index(model)}-{i}.json",
                       dict(text=text,history=history,assessment=assessment,metrics=row))
            route["results"].append(row)
            route["numerical_gate"]=pilot_gate(route["results"])
            summary.update(writer_requests=len(writer.calls),codex=ledger.counts(),
                responses_with_explicit_zero=sum(bool(c.get("cost_fields")) for c in writer.calls.values()))
            print(model,row,flush=True)
            write_json(DEST/"progress.json",summary)
    write_json(WORK/"completed.json",summary)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["inventory","outlines","pilot"])
    parser.add_argument("--execute",action="store_true")
    parser.add_argument("--reviewed")
    args=parser.parse_args()
    if args.action=="inventory":
        print(select()[1])
        return
    require(args.execute,"explicit execution required")
    os.umask(0o077)
    with private_store(ROOT):
        WORK.mkdir(exist_ok=True)
        scenes=freeze()
        if args.action=="pilot":
            require(args.reviewed and all((WORK/f"outline-{i}.json").exists() for i in range(5)),
                    "run and review outlines first")
        infos=outlines(scenes)
        print("Review fingerprint",review_key(scenes,infos),flush=True)
        if args.action=="pilot":
            pilot(scenes,infos,args.reviewed)


if __name__=="__main__":
    main()
