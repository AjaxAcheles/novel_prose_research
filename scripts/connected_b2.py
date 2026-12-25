"""Bounded B2 diagnostic. No writer, policy changes, gold comparison or promotion."""
import argparse
import fcntl
import json
import os
from pathlib import Path

from scripts import connected_passage_trial as b1, connected_validator_replay as prev
from scripts import evaluate_prose as ev, candidate_isolation as iso, prose_reward, prose_common
from scripts.prose_common import RUNS, read_json, write_json
from scripts.connected_passage_trial import digest, require

B15 = RUNS / "validator-replays/b1-5-673253f9aa73"
CHECKSUM = "88d6b0f8954b1b6c473faf16a511cf5ccbced3d5ada3527e33a1efb501e8b9f9"
ROOT = RUNS / "validator-replays/b2-88d6b0f8954b"
MODEL = "codex_cli/gpt-6.2-sol"
CASES = ("W2-syntax","W3-syntax","W4-viewpoint")
LIMIT = 15


def inputs():
    require(prev.checksum(B15/"diagnostics.json") == CHECKSUM and
            prev.checksum(b1.ROOT/"diagnostics.json") == prev.FROZEN, "B1 diagnostics changed")
    data = read_json(B15/"diagnostics.json")
    for name,sha in data["scripts"].items():
        path = Path(__file__).resolve().parents[1]/("sandbox" if name=="edit_policy.py" else "scripts")/name
        require(prev.checksum(path) == sha, "B1 code drift")
    rows = {r["id"]+"-"+r["arm"]:r for r in data["rows"] if r["raw"]["scene_delta"]>0}
    require(len(data["rows"]) == 10 and tuple(rows) == CASES, "Panel changed")
    adapter = b1.NovelProseAdapter(benchmark_version="challenge-v2")
    tasks,_ = b1.panel(adapter)
    spans,bindings = b1.manifest(adapter,tasks)
    folder = b1.ROOT/"round-000001"
    require(spans == read_json(folder/"spans.json") and
            sorted(bindings) == read_json(folder/"snapshot.json")["approved"], "Binding drift")
    result = {}
    for key,(task,arm,_,_,(l,h)) in bindings.items():
        name = "W"+str(tasks.index(task)+1)
        slot = name+"-"+arm
        if slot not in rows:
            continue
        row = rows[slot]
        scene = adapter.scene(task)
        require(task.startswith("dev/") and scene["quality_tier"] in ("poor","mediocre")
                and not scene.get("human_control") and scene["outline"], "Ineligible input")
        scene = {k:scene[k] for k in ("ai_draft","outline","context_before","context_after") if k in scene}
        response = read_json(b1.ROOT/"responses"/(key+".json"))
        audit = read_json(b1.ROOT/"writer-audit"/(key+".json"))
        reply = response["response"]
        require(digest(reply)==row["reply_sha256"]==response["digest"] and
                response["route"]["approved_payloads"]==[key] and audit["matched_model"] and
                audit["temperature"]==.9 and audit["characters"]==len(reply), "Reply mismatch")
        body = prev.recover(reply,audit["finish_reason"])
        original = read_json(b1.ROOT/"diagnostics.json")["rows"][arm][name]["raw"]
        require(body and digest(body)==original["sha256"], "Passage mismatch")
        draft = scene["ai_draft"]
        text = draft[:l]+body+draft[h:]
        saved = read_json(folder/arm/"rollouts"/task/"result.json")
        require(not ev.constraints(scene, saved | {"rewritten_text":text})
                and b1.evolution._edit_ratio(draft,text)==row["raw"]["scene_edit"]>=.03,
                "Scene constraints or edit drift")
        result[slot] = (scene,text,row)
    require(tuple(result)==CASES, "Missing case")
    return result


class Bounded(iso.CodexJudge):
    """Reserve every CLI attempt, including schema repairs, before execution."""
    def call(self,prompt,context,label):
        require(context is None and self.model == MODEL, "Unexpected judge")
        key = digest(json.dumps([self.model,label,prompt]))
        path = self.audit/(key+".json")
        if path.is_file():
            record = read_json(path)
            if record.get("returncode")==0 and record.get("answer"):
                require(record["model"]==MODEL.split("/")[1] and record["channel"]=="codex_cli",
                        "Wrong audit model")
                return super().call(prompt,None,label)
        path = ROOT/"ledger.json"
        ledger = read_json(path) if path.exists() else []
        require(len(ledger)<LIMIT, "B2 call limit")
        kind = "literary" if label.startswith("independent-") else "fidelity"
        ledger.append(dict(case=self.slot, stage=kind, key=key, attempt=label.split("-json-")[-1]))
        write_json(path,ledger)
        print(len(ledger),self.slot,kind,flush=True)
        return super().call(prompt,None,label)


def run(cases):
    os.environ["PROSE_BOUNDED_GATE"]="1"
    iso.probe_isolation()
    prefs = ev.preferences()
    stamp = dict(model=MODEL,rubric=ev.RUBRIC_VERSION,limit=LIMIT,b15=CHECKSUM,
                 code={Path(p.__file__).name:prev.checksum(Path(p.__file__))
                       for p in (ev,iso,prose_reward,prose_common)},
                 preferences=digest(prefs),
                 cases={k:digest(json.dumps([s,t],sort_keys=True)) for k,(s,t,_) in cases.items()})
    b1.freeze(ROOT/"snapshot.json",stamp)
    identity = "b2-"+digest(json.dumps(stamp,sort_keys=True))
    judge = ev.bind_ratings(Bounded(MODEL,audit=ROOT/"judge_audit"),ROOT/"ratings",identity)
    rows = {}
    for slot,(scene,text,r) in cases.items():
        judge.slot = slot
        fidelity,issues,baseline,inherited = ev._check_fidelity(scene,text,judge,identity+"-fidelity")
        gate = ("passed" if not issues else "fidelity_uncertain" if
                all(x.startswith("Uncertain:") for x in issues) else "fidelity")
        out = dict(gate=gate, baseline=baseline, fidelity=fidelity, beats=len(scene["outline"]),
                   issues=issues, inherited_count=len(inherited), edit=r["raw"]["scene_edit"],
                   wqrm=r["raw"]["scene_delta"], validators=r["decisions"])
        b1.freeze(ROOT/(slot+"-fidelity.json"),out)
        rows[slot] = out
        print(slot,gate,baseline,fidelity,len(issues),flush=True)
    for slot,(scene,text,_) in cases.items():
        if rows[slot]["gate"] != "passed":
            continue
        judge.slot = slot
        result = ev.independent(scene,text,scene["ai_draft"],judge,slot,calibration=prefs)
        require(len(result["votes"])==2 and result["rubric"]==ev.RUBRIC_VERSION,"Incomplete ratings")
        b1.freeze(ROOT/(slot+"-literary.json"),result)
        rows[slot]["literary"] = {k:v for k,v in result.items() if k!="votes"}
        print(slot,result["decision"],result["delta"],result["material_win"],flush=True)
    ledger = read_json(ROOT/"ledger.json")
    b1.freeze(ROOT/"summary.json",dict(diagnostic_only=True,model=MODEL,identity=identity,
              writer_calls=0,attempts=len(ledger),rows=rows))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live",action="store_true")
    args=parser.parse_args()
    cases=inputs()
    print("Verified",list(cases),flush=True)
    if args.live:
        ROOT.mkdir(exist_ok=True)
        with (ROOT/"run.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
            run(cases)
