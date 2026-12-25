"""Single-use, two-screen NVIDIA writing experiment. No regular executor activation."""
import argparse
from datetime import datetime, timedelta, timezone
from functools import partial
import getpass
import os
from pathlib import Path
import secrets
import tempfile
from types import SimpleNamespace

from harness2.benchmarks.novel_prose import NovelProseAdapter
from scripts import evolution, prose_experience, run_prose, writer_providers as providers
from scripts.prose_common import read_json, write_json
from scripts.provisional_seed.craft import make_request

MODEL = providers.LIGHTNING
CODEX = "codex_cli/gpt-6.2-sol"
SETTINGS = {"model": MODEL, "temperature": .9, "strategy": "few-shot-recast-v1"}
SELECTIONS = ("baseline", "broad", "long")


def approved_requests(adapter, tasks, *, revision=False):
    allowed = prose_experience._allowed_tasks(adapter)
    requests = {}
    for task in tasks:
        if task not in allowed:
            continue
        if revision:
            from scripts.provisional_seed import revision as template
            from scripts.revision_runner import inputs_for
            inputs = inputs_for(adapter, task)
        else:
            draft = adapter.scene(task)["ai_draft"]
        choices = {}
        for selection in (template.SELECTIONS if revision else SELECTIONS):
            if revision:
                _, prompt, count = template.request(**inputs, selection=selection)
            else:
                _, prompt, count = make_request(draft, selection)
            if prompt:
                choices.setdefault(providers.fingerprint(["", prompt]), (prompt, count, selection))
        requests[task] = choices
    return requests


def verify_parity(requests, panel, manifest):
    approved = read_json(manifest)[MODEL]["approved_payloads"]
    hashes = [key for task in panel for key, (_, _, selection) in requests.get(task, {}).items()
              if selection == "baseline"]
    if len(set(hashes)) != 2 or not all(h in approved for h in hashes):
        raise ValueError("Phase 1 prompt parity failed")
    return hashes


class Gate:
    def __init__(self, requests, panel, *, revision=False, allowance=None):
        self.requests = requests
        self.panel = frozenset(panel)
        self.revision = revision
        self.remaining = (0 if allowance is None else allowance) if revision else 100
        if type(self.remaining) is not int or self.remaining < 0:
            raise ValueError("Invalid writer allowance")

    def complete(self, task, prompt, system, options, audit, timeout):
        key = providers.fingerprint([system, prompt])
        choice = self.requests.get(task, {}).get(key)
        if (task not in self.panel or not task.startswith("dev/") or not choice or system or options.get("temperature") != .9
                or options.get("target_words") != choice[1] or options.get("response_format") != "plain"):
            raise ValueError("Unsupported bounded recast request")
        if self.revision:
            from scripts.provisional_seed.revision import VERSION
            if not prompt.startswith(VERSION+"\n") or prompt != choice[0]:
                raise ValueError("Invalid revision template")
        if self.remaining <= 0:
            raise RuntimeError("Bounded writer limit exhausted")
        self.remaining -= 1
        try:
            return providers.external_complete(MODEL, choice[0], purpose="rewrite-dev" if self.revision else "phase3-dev", target_words=choice[1],
                                               temperature=.9, timeout=min(timeout, 180), audit=audit)
        except providers.RouteBlocked as exc:
            raise RuntimeError("Bounded writer stopped: " + str(exc)) from exc


def run(adapter, dev, root, requests, proof):
    now = datetime.now(timezone.utc)
    route = dict(endpoint="https://integrate.api.nvidia.com/v1/chat/completions", key_env="NVIDIA_API_KEY",
                 model_id=MODEL.split("/", 1)[1], upstream="nvidia", revision=MODEL, zero_cost=True,
                 training_retention_accepted=True, terms=providers.FREE_PAGE, retention="accepted",
                 verified_at=now.isoformat(), expires_at=(now+timedelta(hours=6)).isoformat(),
                 purposes=["phase3-dev"], pricing_page_sha256=proof,
                 approved_payloads=sorted({key for choices in requests.values() for key in choices}))
    args = SimpleNamespace(k=1, workers=1, seed=0, mini_dev_only=True, proposer_timeout=900)
    state = {"round":0, "evaluation_identity":run_prose.evaluation_identity(adapter)}
    log = partial(run_prose._log_rows, destination=root/"EXPERIMENTS.tsv")
    report = dict(run=root.name, **SETTINGS, workers=1, judge=CODEX, held_out="unavailable",
                  live_exit_gate_passed=False, completed=0, pricing_page_sha256=proof)
    with tempfile.TemporaryDirectory() as tmp:
        manifest = Path(tmp)/"routes.json"
        write_json(manifest, {MODEL:route})
        os.environ.update(NOVEL_PROSE_VERIFIED_ROUTES=str(manifest), PROSE_BOUNDED_GATE="1")
        for index, mode in enumerate(("parallel", "sequential"), 1):
            folder = root/f"round-{index:06d}"
            report["status"] = mode
            write_json(root/"PHASE3_ACCEPTANCE.json", report)
            print(root.name, mode, SETTINGS, flush=True)
            state = evolution.run_round(adapter,args,dev,[],folder,state,mode,log_rows=log,queue_review=lambda *a,**k:None)
            snap = read_json(folder/"snapshot.json")
            if index == 2 and (snap["provisional_seed"] != predecessor or not snap["experience"]):
                raise RuntimeError("Missing checkpoint inheritance or cited memory")
            if state.get("parent") or state.get("champion") or state["research_schedule"]["history"]:
                raise RuntimeError("Unexpected research authority")
            predecessor = state["provisional_checkpoint"]
            state["round"] = index
            write_json(root/"state.json",state)
            reflection = prose_experience.reflect_round(adapter,folder,timeout=300)
            if reflection["status"] != "complete":
                raise RuntimeError("Reflection unavailable")
            state["last_reflection"] = {"id":reflection["id"],"status":"complete"}
            write_json(root/"state.json",state)
            report.update(completed=index, checkpoint=predecessor["digest"])
            write_json(root/"PHASE3_ACCEPTANCE.json",report)
        report.update(status="complete",live_exit_gate_passed=True)
        write_json(root/"PHASE3_ACCEPTANCE.json",report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase1-manifest",type=Path,required=True)
    parser.add_argument("--workers",type=int,choices=[1],default=1)
    parser.add_argument("--launch",action="store_true")
    args = parser.parse_args()
    adapter = NovelProseAdapter(benchmark_version="challenge-v2")
    if adapter.judge_model != CODEX or adapter.proposer_model != CODEX:
        raise ValueError("Independent configured Codex subscription required")
    dev = adapter.tasks("dev")
    panels = [evolution.stratified(adapter, dev, i) for i in range(2)]
    requests = approved_requests(adapter,set(sum(panels, [])))
    print("Phase 1 approved hashes",verify_parity(requests,panels[0],args.phase1_manifest),flush=True)
    if not args.launch:
        return
    run_prose.probe_isolation()
    proof = providers.verify_lightning()
    if not os.environ.get("NVIDIA_API_KEY"):
        os.environ["NVIDIA_API_KEY"] = getpass.getpass("NVIDIA credential: ")
    adapter.executor_model = MODEL
    adapter.writer_digests = {MODEL:providers.fingerprint([SETTINGS,Path(__file__).read_text()])}
    adapter.phase3_gate = Gate(requests, sum(panels, []))
    base = run_prose.research_root(adapter,k=1,seed=0,mini=True)
    root = base.with_name(base.name+"-phase3-"+secrets.token_hex(4))
    root.mkdir()
    try:
        run(adapter,dev,root,requests,proof)
    except Exception as exc:
        path = root/"PHASE3_ACCEPTANCE.json"
        report = read_json(path) if path.exists() else {}
        report.update(status="blocked",live_exit_gate_passed=False,error=type(exc).__name__)
        write_json(path,report)
        raise


if __name__ == "__main__":
    from scripts.phase3_gate import main as launch
    launch()
