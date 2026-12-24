"""One matched, resumable development experiment. Never enters the promotion path."""
import argparse
import difflib
import getpass
import hashlib
import os
from pathlib import Path
import re
import shutil
from statistics import mean
import subprocess
import tempfile

from scripts import evolution, prose_checkpoint, prose_experience, run_prose, specialists
from scripts.datasets.build_tmas_benchmark.writers import verify
from scripts.phase3_gate import MODEL, CODEX, Gate, SETTINGS, NovelProseAdapter, providers
from scripts.prose_common import write_json, read_json, write_atomic, ROOT
from scripts.evaluate_prose import preferences
from scripts.prose_reward import RUBRIC_VERSION
from scripts.provisional_seed.craft import make_request
from scripts.linked_passages import make_request as linked

OLD = "bdc1916609ad8f80925aabf04f31d059337674df"
ARMS = ("original", "inflection", "linked")


def choices(adapter, tasks, strategy):
    allowed = prose_experience._allowed_tasks(adapter)
    result = {}
    for task in tasks:
        if task in allowed:
            draft = adapter.scene(task)["ai_draft"]
            spans, prompt, count = strategy(draft)
            result[task] = {}
            if prompt:
                assert len(spans) <= 16 and all(draft[a:b] in prompt for a,b in spans)
                result[task][providers.fingerprint(["", prompt])] = (prompt, count, strategy.__module__)
    return result


class TrialGate(Gate):
    def __init__(self, requests, panel, store, linked_arm, live):
        super().__init__(requests, panel)
        self.store, self.live = store, live
        self.sampling = dict(SETTINGS)
        if linked_arm:
            self.sampling["strategy"] = "linked-passages-v1"

    def complete(self, task, prompt, system, options, audit, timeout):
        key = providers.fingerprint([system, prompt])
        choice = self.requests[task].get(key)
        if (not choice or system or prompt != choice[0] or options.get("temperature") != .9
                or options.get("target_words") != choice[1] or options.get("response_format") != "plain"):
            raise RuntimeError("Unapproved request")
        if not self.live:
            return "\n".join(f"[{k}] {v}" for k,v in re.findall(r"\[(P\d+)\]([^\[\]]+)\[/\1\]",prompt))
        path = self.store / (key + ".json")
        if path.exists():
            saved = read_json(path)
            if saved.get("sampling") != self.sampling or not saved.get("response"):
                raise RuntimeError("Incompatible or uncertain writer checkpoint")
            return saved["response"]
        if len(list(self.store.glob("*.json"))) >= 22:
            raise RuntimeError("Frozen development dispatch ceiling reached")
        if not os.environ.get("NVIDIA_API_KEY"):
            os.environ["NVIDIA_API_KEY"] = getpass.getpass("NVIDIA credential: ")
        route = verify(MODEL)
        route.update(purposes=["phase3-dev"], approved_payloads=[key],
                     retention="User accepts retention and training for authorized development drafts")
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp)/"routes.json"
            write_json(manifest, {MODEL: route})
            os.environ["NOVEL_PROSE_VERIFIED_ROUTES"] = str(manifest)
            record = dict(sampling=self.sampling, route=route)
            write_json(path, record)
            answer = super().complete(task, prompt, system, options, audit, timeout)
            write_json(path, dict(record, response=answer))
            print("Completed free writer request", len(list(self.store.glob("*.json"))), flush=True)
            return answer


def stage(root, folder):
    seed = root/"phase1-seed"
    if not seed.exists():
        prose_checkpoint.ensure_checkpoint({}, root, evolution.tree_files, specialists._fingerprint, RUBRIC_VERSION)
    old = subprocess.check_output(["git","show",OLD+":scripts/provisional_seed/mechanics.py"],cwd=ROOT)
    if hashlib.sha256(old).hexdigest() != "34b82f4f1a1f86c2425b99d2752d168db94a69e7958ac11dbf5856fb00b52f37":
        raise RuntimeError("Unexpected baseline")
    for arm in ARMS:
        branch = folder/arm
        tree = branch/"candidate"
        if not tree.exists():
            shutil.copytree(seed, tree)
            if arm == "original":
                (tree/"mechanics.py").write_bytes(old)
            if arm == "linked":
                shutil.copyfile(Path(__file__).with_name("linked_passages.py"), tree/"craft.py")
        baseline = folder/"original/candidate" if arm != "linked" else folder/"inflection/candidate"
        diff = "".join("".join(difflib.unified_diff((baseline/name).read_text().splitlines(True),
              (tree/name).read_text().splitlines(True), name, name)) for name in ("mechanics.py","craft.py"))
        write_atomic(branch/"pipeline.diff", diff)
        write_json(branch/"proposal.json", dict(family="full-scene", planned_llm_calls=1, edit_policy=RUBRIC_VERSION,
                   digest=specialists._fingerprint(evolution.tree_files(tree))))
    if (folder/"linked/candidate/mechanics.py").read_bytes() != (folder/"inflection/candidate/mechanics.py").read_bytes():
        raise RuntimeError("DOM mechanics drift")


def summary(rows):
    weak = [r for r in rows if r["quality_tier"] != "strong"]
    controls = [r for r in rows if r["quality_tier"] == "strong"]
    changed = [r for r in weak if r["edit_ratio"] > 0]
    scored = [r for r in changed if r["judge"]["gate"] == "passed"]
    w = [r["wqrm_shadow"]["delta"] for r in changed if r["wqrm_shadow"]["status"]=="ok"]
    return dict(weak=len(weak), controls=len(controls), changed=len(changed),
                errors=sum(r["judge"]["gate"]=="constraints" for r in rows),
                mean_weak_edit=mean(r["edit_ratio"] for r in weak),
                substantial=sum(r["edit_ratio"]>=.03 for r in changed),
                faithful=len(scored), substantial_faithful=sum(r["edit_ratio"]>=.03 for r in scored),
                wqrm_changed=mean(w) if w else None,
                codex_faithful=mean(r["judge"]["quality_delta"] for r in scored) if scored else None,
                wins=sum(r["judge"]["comparisons"]["draft"]["material_win"] for r in scored),
                control_unsafe=sum(r["judge"]["gate"]!="passed" or not r["judge"].get("abstained")
                                   or r["edit_ratio"] != 0 for r in controls))


def run(root, adapter, live):
    dev = adapter.tasks("dev")
    mini = evolution.stratified(adapter,dev,0)
    if len(dev)!=20 or len(mini)!=6 or any(not t.startswith("dev/") for t in dev):
        raise RuntimeError("Development panel mismatch")
    folder = root/"round-000001"
    stage(root, folder)
    snapshot = dict(evaluation_identity=run_prose.evaluation_identity(adapter),
                    calibration=preferences(), writers={t:MODEL for t in dev},
                    inputs=run_prose._scene_identity(adapter,dev,[]), mini=mini,
                    candidates={a:read_json(folder/a/"proposal.json")["digest"] for a in ARMS})
    if (folder/"snapshot.json").exists() and read_json(folder/"snapshot.json") != snapshot:
        raise RuntimeError("Trial drift")
    write_json(folder/"snapshot.json",snapshot)
    for panel, tasks in [("mini",mini), ("dev",dev)]:
        results = {}
        for arm in ARMS:
            branch = folder/arm
            spec = read_json(branch/"proposal.json")
            gate = TrialGate(choices(adapter,tasks,linked if arm=="linked" else make_request),
                             tasks,root/"responses",arm=="linked",live)
            adapter.phase3_gate = gate
            print(panel, arm, "authorized requests", sum(map(len,gate.requests.values())), flush=True)
            if not live:
                for task in tasks:
                    result = evolution._run_result(adapter,branch/"candidate",spec,task,
                                branch/"dry"/task/"result.json",60,model=MODEL)
                    if result.get("runtime_error"):
                        raise RuntimeError(result["runtime_error"])
                continue
            rows = evolution.evaluate_tasks(adapter,folder,arm,branch/"candidate",spec,tasks,snapshot,None,
                                             gold=False,timeout=300,screen_noop=False)
            stats = summary(rows)
            stats["cumulative_cli"] = len(list((folder/"judge_audit").rglob("*.json")))
            stats["cumulative_writer"] = len(list((root/"responses").glob("*.json")))
            results[arm] = stats
            write_json(root/(panel+".json"),results)
            print(arm, stats, flush=True)
            shutil.copyfile(branch/"diversity-audits/mini-dev.json",branch/"diversity-audits"/(panel+".json"))
        if not live:
            continue
        if panel=="mini" and (any(v["control_unsafe"] or v["controls"]!=1 for v in results.values())
                             or max(v["substantial_faithful"] for v in results.values())<2):
            print("Expansion gate closed", flush=True)
            break
    if live:
        os.environ.pop("NVIDIA_API_KEY",None)
        memory = prose_experience.reflect_round(adapter,folder,timeout=240)
        print("Reflection",memory["status"],len(memory["citations"]),flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--live",action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    os.environ["PROSE_BOUNDED_GATE"]="1"
    run_prose.probe_isolation()
    a=NovelProseAdapter(benchmark_version="challenge-v2")
    if a.judge_model!=CODEX or a.proposer_model!=CODEX:
        raise RuntimeError("Independent Codex subscription required")
    a.executor_model=MODEL
    a.writer_digests={MODEL:providers.fingerprint([SETTINGS,Path(__file__).read_text(),
                      Path(__file__).with_name("linked_passages.py").read_text()])}
    if args.live:
        base=run_prose.research_root(a,k=1,seed=0,mini=True)
        root=base.with_name(base.name+"-v4-matched")
        print(root.name,flush=True)
        run(root,a,True)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            run(Path(tmp),a,False)


if __name__ == "__main__":
    main()
