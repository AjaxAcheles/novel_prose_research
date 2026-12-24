"""Offline reconciliation of the bounded pilot, including synthetic transport failures."""
from collections import Counter
from contextlib import closing
import sqlite3

from scripts.build_benchmark import compare_draft
from scripts.datasets.build_calibration.bias_report import Offline
from scripts.datasets.isolation import fingerprint
from scripts.datasets.registry import canonical, require
from scripts.prose_common import RUNS, read_json, write_json, words
from . import WORK, select
from .drafting import pilot_gate
from .review import outline, assess, passes, MODEL, review_key
from .writers import MODELS, SYNTHETIC, ENDPOINT, generate, api


class Saved:
    models=MODELS
    allow_probe_errors=False
    def __init__(self,work=WORK):
        self.work=work
        self.calls=read_json(work/"dispatch.json")
        self.visited=set()

    def call(self,model,slot,prompt):
        name=f"{self.models.index(model)}-{slot}"
        require(name not in self.visited,"duplicate dispatch")
        self.visited.add(name)
        rec=self.calls[name]
        require(rec["request"]==fingerprint(canonical([model,prompt,.9,900])) and rec["model"]==model,
                "writer request mismatch")
        folder=self.work/"drafts"
        proof=read_json(folder/(name+"-proof.json"))[model]
        audit=read_json(folder/(name+"-audit.json"))
        require(proof["approved_payloads"]==[api.fingerprint(["",prompt])] and
                proof["purposes"]==["benchmark-draft"] and proof["zero_cost"] is True and
                proof["endpoint"]==ENDPOINT+"chat/completions" and proof["pricing_page_sha256"] and
                proof["model_id"]==audit["model"]==model.split("/",1)[1] and
                audit["temperature"]==.9 and audit["purpose"]=="benchmark-draft","route mismatch")
        if rec["status"] in ("halt","unavailable"):
            require(slot=="synthetic" and (audit["http_status"]==404 or (self.allow_probe_errors and rec["status"]=="unavailable" and audit.get("http_status")==rec["http_status"])),"unresolved halt")
            return None,rec
        answer=read_json(folder/(name+".json"))["text"]
        require(rec["status"]=="complete" and fingerprint(answer)==rec["digest"] and
                audit["matched_model"] and audit["finish_reason"]=="stop" and audit["max_tokens"]==6548,
                "completion drift")
        return answer,rec


def report(db):
    scenes,stats=select()
    require(canonical(scenes)==canonical(read_json(WORK/"reservation.json")["scenes"]),"sample changed")
    reader=Offline(db)
    infos=[outline(reader,s) for s in scenes]
    require(review_key(scenes,infos)=="0112c74c1e8931bcc92c29e5f5a297cf4662f9dcf62b16bc21af5880333f8eb0",
            "manual review mismatch")
    writer=Saved()
    totals=dict(Counter(x[0] for x in db.execute("select state from attempts")))
    out=dict(model=MODEL,split="train",workers=1,temperature=.9,token_cap=6548,inventory=stats,
             codex=totals,writer_requests=len(writer.calls),routes={},expanded=False,
             manual_review="See REPORT.md",pilot_exit_gate_passed=False)
    for m,model in enumerate(MODELS):
        test,rec=writer.call(model,"synthetic",SYNTHETIC)
        calls=[r for r in writer.calls.values() if r["model"]==model]
        route=out["routes"][model]=dict(requests=len(calls),seconds=round(sum(r["seconds"] for r in calls),2),
              responses_with_explicit_zero=sum(bool(r.get("cost_fields")) for r in calls),results=[])
        if test is None:
            route.update(status="synthetic HTTP 404",numerical_gate=None)
            break
        route.update(status="completed",synthetic_words=len(words(test)))
        for i,(scene,info) in enumerate(zip(scenes,infos,strict=True)):
            text,history=generate(writer,model,i,scene,info)
            saved=read_json(WORK/f"result-{m}-{i}.json")
            require(history==saved["history"] and text==saved["text"],"replay mismatch")
            metrics=saved["metrics"]
            if text is None:
                require(not metrics["passed"] and saved["assessment"] is None,"invalid score")
            else:
                v=assess(reader,info,text,fingerprint(canonical([model,scene["work"],text])))
                require(v==saved["assessment"] and metrics["passed"]==passes(v) and
                        metrics["observed"]==v["tier"],"changed assessment")
            diagnostics=[]
            for j,h in enumerate(history):
                raw=read_json(WORK/f"drafts/{m}-{i}-{j}.json")["text"]
                overlap={k:compare_draft(raw,x)["eight_gram_overlap"] for k,x in
                         dict(before=scene["before"],after=scene["after"] or "",outline=" ".join(info["outline"])).items()}
                diagnostics.append(dict(words=h["words"],seconds=h["seconds"],gold=h["eight_gram_overlap"],**overlap))
            route["results"].append(dict(metrics,diagnostics=diagnostics))
        route["numerical_gate"]=pilot_gate(route["results"])
        out["pilot_exit_gate_passed"] |= route["numerical_gate"]
    require(writer.visited==writer.calls.keys() and len(writer.calls)<=32 and sum(totals.values())<=24 and
            set(totals)=={"valid","invalid"} and totals["valid"]==5+sum(
                r["observed"] is not None for a in out["routes"].values() for r in a["results"]),"unreconciled calls")
    return out


if __name__=="__main__":
    with closing(sqlite3.connect(f"file:{WORK}/codex.sqlite?mode=ro",uri=True)) as db:
        result=report(db)
    write_json(RUNS/"tmas-pilot/REPORT.json",result)
    print(result["pilot_exit_gate_passed"],result["codex"],result["writer_requests"])
