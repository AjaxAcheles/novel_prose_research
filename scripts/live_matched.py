"""One frozen development comparison. No scheduler, promotion or held-out dispatch."""

import fcntl
import getpass
import hashlib
import json
import os
import shutil
import tempfile
from collections import Counter
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts import (
    candidate_isolation,
    evolution,
    prose_checkpoint,
    prose_experience,
    research_decision,
    research_policy,
    revision_runner,
)
from scripts import matched_rehearsal as paired
from scripts import story_contract as story
from scripts import writer_providers as providers
from scripts.datasets.build_tmas_benchmark.writers import verify
from scripts.phase3_gate import MODEL, Gate
from scripts.prose_common import read_json, write_json
from scripts.provisional_seed import revision
from scripts.research_cases import (
    digest,
    inventory,
    local,
    prior_exposure,
    reserve_panels,
)
from scripts.research_ledger import Ledger

NAME = "phase4-live-recast-01"
FOLLOWUP = "phase4-live-intent-01"
PRESERVE = (
    "Change syntax rather than substituting near-synonyms for motives or beliefs. "
    "Silently check who wants what, why they act, and what each person owes whom. "
    "Keep the same cause, consequence and sequence. Keep uncertainty on the same claim, "
    "with the same strength and viewpoint. Reuse precise words for these facts where needed. "
    "Return only the requested lines."
)
PIN = "87bcf3e0dbc1feabd911f561f1571ceabf570963347bc74f94aad40bfc720a8e"
TOTAL = {"writer": 10, "judge": 40, "repair": 4, "research": 0}
PER_ARM = {"writer": 5, "judge": 25, "repair": 2, "research": 0}
SETTINGS = {
    "writer": MODEL,
    "temperature": 0.9,
    "judge": story.JUDGE,
    "template": revision.VERSION,
    "workers": 1,
    "rating_cache": "shared",
    "seed": 0,
}
SPEC = {"family": "full-scene", "planned_llm_calls": 1}
ARMS = paired.ARMS


def manifest(name=NAME):
    return dict(
        campaign_id=name, **SETTINGS, limits=TOTAL, per_arm=PER_ARM, lock=PIN, rounds=1, split="dev"
    )


def require(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def panel(adapter):
    # Use eligibility and tier only. Never inspect outcomes for selection.
    scenes = adapter._scenes
    eligible = sorted(
        t for t in adapter.exploration if revision.request(**revision_runner.inputs_for(adapter, t))[0]
    )
    controls = sorted(t for t, v in scenes.items() if v["control"])
    for weak in combinations(eligible, 5):
        if Counter(scenes[t]["tier"] for t in weak) != {"poor": 3, "mediocre": 2}:
            continue
        for control in controls:
            if sorted(Counter(scenes[t]["book"] for t in (*weak, control)).values()) == [2, 2, 2]:
                return list(weak), control, len(eligible)
    raise RuntimeError("No balanced targetable panel")


def payload(arm, original, name=NAME):
    require(arm in ARMS, "Unknown comparison arm")
    prefix, body = original.split("\n\n", 1)
    require(prefix == revision.VERSION + "\n" + revision.RULES, "Unapproved request version")
    require(
        set(json.loads(body)) == {"ai_draft", "context_before", "outline", "targets"}
        and json.loads(body)["outline"] is None,
        "Unsupported scene projection",
    )
    # The seed serializes keys lexically, while revision.parse requires P1..P16.
    data = json.loads(body)
    targets = data["targets"]
    keys = [f"P{i + 1}" for i in range(len(targets))]
    require(0 < len(keys) <= 16 and set(keys) == set(targets), "Unexpected target identifiers")
    data["targets"] = {key: targets[key] for key in keys}
    body = json.dumps(data, ensure_ascii=False)
    require(name in (NAME, FOLLOWUP), "Unknown comparison")
    if name == FOLLOWUP or arm == "challenger":
        prefix += " " + research_decision.INSTRUCTIONS["recast"]
    if name == FOLLOWUP and arm == "challenger":
        prefix += " " + PRESERVE
    return prefix + "\n\n" + body


def plan_requests(adapter, weak, name=NAME):
    requests = {}
    hashes = {arm: {} for arm in ARMS}
    for task in weak:
        require(
            task in adapter.exploration and not adapter._scenes[task]["control"], "Protected writer input"
        )
        data = revision_runner.inputs_for(adapter, task)
        require(set(data) <= {"ai_draft", "context_before"}, "Forbidden input")
        spans, prompt, count = revision.request(**data)
        require(0 < len(spans) <= 16 and count > 0, "Missing baseline target")
        requests[task] = {providers.fingerprint(["", prompt]): (prompt, count, "baseline")}
        for arm in ARMS:
            hashes[arm][task] = providers.fingerprint(["", payload(arm, prompt, name)])
    require(len({v for arm in hashes.values() for v in arm.values()}) == 10, "Duplicate writer payload")
    return requests, hashes


class ScreenGate(Gate):
    def __init__(self, requests, panel, arm, hashes, ledger, credential=None, name=NAME):
        super().__init__(requests, panel, revision=True, allowance=5)
        self.arm, self.hashes, self.ledger, self.credential = arm, hashes, ledger, credential
        self.name = name
        self.seen = set()

    def complete(self, task, prompt, system, options, audit, timeout):
        choice = self.requests.get(task, {}).get(providers.fingerprint([system, prompt]))
        require(
            choice
            and task in self.panel
            and task not in self.seen
            and self.remaining
            and not system
            and prompt == choice[0]
            and options["target_words"] == choice[1]
            and options["temperature"] == 0.9
            and options["response_format"] == "plain",
            "Unauthorized or duplicate dispatch",
        )
        final = payload(self.arm, prompt, self.name)
        key = providers.fingerprint(["", final])
        require(key == self.hashes[task], "Unregistered payload")
        self.seen.add(task)
        self.remaining -= 1
        if self.ledger is None:
            targets = json.loads(final.split("\n\n", 1)[1])["targets"]
            return "\n".join(f"[{k}] {v}" for k, v in targets.items())

        def send(dispatch):
            route = verify(MODEL, disclosure=True)
            require(route.get('offer_digest'), 'Missing prototype proof')
            require(
                route["zero_cost"] is True and route["model_id"] == MODEL.split("/", 1)[1], "Writer drift"
            )
            route.update(
                purposes=["rewrite-dev"],
                approved_payloads=[key],
                retention="User authorized retention and training for development prose rewriting",
            )
            write_json(audit.with_name("authorization.json"), route)
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "approved.json"
                write_json(path, {MODEL: route})
                with patch.dict(
                    os.environ, NVIDIA_API_KEY=self.credential, NOVEL_PROSE_VERIFIED_ROUTES=str(path)
                ):
                    return providers.external_complete(
                        MODEL,
                        final,
                        purpose="rewrite-dev",
                        before_send=dispatch,
                        target_words=choice[1],
                        temperature=0.9,
                        timeout=min(timeout, 180),
                        audit=audit,
                    )

        def valid(answer):
            proof = read_json(audit)
            return (
                isinstance(answer, str)
                and bool(answer.strip())
                and proof["finish_reason"] == "stop"
                and proof["model"] == MODEL.split("/", 1)[1]
                and proof["temperature"] == 0.9
                and proof["purpose"] == "rewrite-dev"
                and proof["cost_status"] in ("reported_zero", "unknown")
            )

        try:
            return self.ledger.call(
                self.arm, task, "rewrite", MODEL, SETTINGS, final, 0, "writer", send, valid, preflight=True
            )
        except (OSError, ValueError, KeyError) as exc:
            # The candidate bridge normally turns ValueError into a candidate loss.
            reason = str(exc) if isinstance(exc, providers.RouteBlocked) else type(exc).__name__
            raise RuntimeError("Writer stopped: " + reason) from None


class ScreenJudge:
    model = story.JUDGE

    def __init__(self, arm, ledger, root):
        self.arm, self.ledger, self.root = arm, ledger, root

    def call(self, prompt, context, label):
        require(
            context is None and label.endswith(("-json-1", "-json-2", "-json-3")), "Invalid judge call"
        )
        attempt = int(label[-1])
        key = digest([self.model, label, prompt])
        stage = "rating" if label.startswith("independent-") else "fidelity"
        audit = self.root / "judge_audit" / (key + ".json")

        def send():
            print(self.arm, stage, "attempt", attempt, key[:10], flush=True)
            with tempfile.TemporaryDirectory() as tmp:
                return candidate_isolation.codex_isolated(
                    self.model,
                    prompt,
                    candidate=Path(tmp),
                    sources={},
                    audit=audit,
                    edit=False,
                    timeout=300,
                    retry_quota=False,
                )

        def valid(text):
            r = read_json(audit)
            return (
                r["returncode"] == 0
                and r["answer"] == text
                and bool(text)
                and r["channel"] + "/" + r["model"] == self.model
            )

        result = self.ledger.call(
            self.arm,
            digest(label),
            stage,
            self.model,
            SETTINGS,
            prompt,
            attempt,
            "judge" if attempt == 1 else "repair",
            send,
            valid,
        )
        return SimpleNamespace(text=result)


def followup_decision(root, hashes, panel_digest):
    # Only aggregate blocked checks inform the next test. Never pass judge text.
    previous = local(root, "runs/novel_prose/rewrite-research/" + NAME)
    state = local(previous, "state.json")
    require(hashlib.sha256(state.read_bytes()).hexdigest() ==
            "6f2dcedee3146b76bfee8bd72cb1bb9b9306014e12d30730c1d3032daffedd96",
            "Previous campaign changed")
    saved = read_json(state)
    require(saved["panel"] == panel_digest and saved["payloads"]["challenger"] == hashes["base"],
            "Unmatched recast comparator")
    verdicts = []
    for task in hashes["base"]:
        row = read_json(local(previous, "round-000001/challenger/evaluations/" + task + ".json"))
        require(row["task"] == task and row["quality_tier"] != "strong", "Unexpected evidence")
        verdicts.append(row["judge"]["gate"])
    require(Counter(verdicts) == {"fidelity": 1, "fidelity_uncertain": 1, "skipped": 3},
            "Previous gate counts changed")
    evidence = [{"origin": digest([NAME, verdicts]), "reason": "fidelity", "unit": "case",
                 "count": 2, "total": len(verdicts)}]
    active = paired.ACTIVE | {"selection": "recast"}
    decision = research_decision.decide(active, evidence, PER_ARM)
    require(decision["selection"] == "fact-check", "Unmatched follow-up decision")
    return dict(active=active, decision=decision, previous_gates=dict(Counter(verdicts)),
                instruction=PRESERVE)


def freeze(root, adapter, dev, name=NAME):
    rows = inventory(adapter._scenes, prior_exposure(adapter.root, adapter._scenes))
    panels = reserve_panels(rows)
    adapter.exploration = frozenset(panels["exploration"])
    adapter.input_options = {}
    adapter.judge_model = story.JUDGE
    lock = local(adapter.root, "runs/novel_prose/rewrite-research/phase41-matched/round-000001/lock.json")
    require(hashlib.sha256(lock.read_bytes()).hexdigest() == PIN, "Prior method lock changed")
    prior = read_json(lock)["finalists"]
    with tempfile.TemporaryDirectory() as tmp:
        evidence = paired.observations(
            prose_experience.import_diagnostics(adapter, Path(tmp) / "history")
        )
    for arm, history in zip(ARMS, ([], evidence), strict=True):
        require(prior[arm]["decision"] == paired.choose(history), "Prior decision drift")
    require(
        [prior[a]["decision"]["selection"] for a in ARMS] == ["baseline", "recast"],
        "Unexpected intervention",
    )
    seed = Path(
        prose_checkpoint.ensure_checkpoint(
            {}, root, evolution.tree_files, evolution.specialists._fingerprint, story.STORY_RUBRIC
        )["candidate"]
    )
    for arm, directive in zip(ARMS, ("", research_decision.INSTRUCTIONS["recast"]), strict=True):
        require(
            paired.tree(seed) == prior[arm]["editor"]
            and digest([paired.tree(seed), directive]) == prior[arm]["method"],
            "Changed editor or instruction",
        )
    weak, control, eligible = panel(adapter)
    requests, hashes = plan_requests(adapter, weak, name)
    contract = {
        "manifest": manifest(name),
        "settings": SETTINGS,
        "identity": story.evaluation_id(dev),
        "code": digest(
            [
                (Path(__file__).parent / (x + ".py")).read_text()
                for x in (
                    "live_matched",
                    "matched_rehearsal",
                    "research_decision",
                    "research_policy",
                    "revision_runner",
                    "evolution",
                    "research_ledger",
                    "candidate_worker",
                    "writer_providers",
                    "datasets/build_tmas_benchmark/writers",
                    "phase3_gate",
                )
            ]
        ),
        "panel": digest([weak, control]),
        "eligible": eligible,
        "exposed": len(adapter.exploration),
        "payloads": hashes,
        "confirmation": len(panels["confirmation"]),
        "heldout": "unavailable",
        "adoption_allowed": False,
    }
    if name == FOLLOWUP:
        contract["followup"] = followup_decision(adapter.root, hashes, contract["panel"])
    return prior, seed, weak, control, requests, contract


def prepare(
    adapter, folder, prior, seed, weak, control, requests, contract, ledger=None, credential=None
):
    # Exercise controls locally first. Interleave the leading arm by scene.
    for index, task in enumerate([control, *weak]):
        for arm in ARMS[:: (-1 if index % 2 else 1)]:
            adapter.memory_digest = digest(prior[arm]["observations"])
            adapter.phase3_gate = ScreenGate(
                requests, [*weak, control], arm, contract["payloads"][arm], ledger, credential,
                contract["manifest"]["campaign_id"],
            )
            path = folder / arm / "rollouts" / task / "result.json"
            result = evolution._run_result(adapter, seed, SPEC, task, path, 180)
            require(result["candidate_digest"] == prior[arm]["editor"], "Editor drift")
            if task != control:
                if ledger is None:
                    require(result["outcome"] == "exact_echo", "Dry-run reply failed source binding")
                require(
                    not result.get("runtime_error")
                    and result["llm_calls"] == 1
                    and result.get("request_key"),
                    "Missing or failed candidate request",
                )
                print(
                    "live" if ledger else "offline",
                    index,
                    arm,
                    result["outcome"],
                    round(result["retained_edit"], 4),
                    flush=True,
                )
            else:
                require(
                    result["outcome"] in ("local_abstention", "control_unavailable", "local_regression"),
                    "Control check failed",
                )


def evaluate(adapter, folder, prior, seed, weak, control, requests, contract, ledger):
    trial = contract.get("followup", {})
    snapshot = {
        "evaluation_identity": contract["identity"],
        "settings": SETTINGS,
        "calibration": "",
        "caps": PER_ARM if trial else paired.CAP,
        "panel": weak,
        "reserve": [],
    }
    proposal = trial.get("decision", prior["challenger"]["decision"])["proposal"]
    branches = research_policy.fork_trial(trial.get("active", paired.ACTIVE), proposal, snapshot)
    metrics = {}
    for arm in ARMS:
        adapter.memory_digest = digest(prior[arm]["observations"])
        # Evaluate only cached rollouts. Never re-open writer access here.
        adapter.phase3_gate = Gate({}, [*weak, control], revision=True, allowance=0)
        adapter.story_judge = ScreenJudge(arm, ledger, folder / arm)
        results = evolution.evaluate_tasks(
            adapter, folder, arm, seed, SPEC, [*weak, control], snapshot, None, gold=False, timeout=180
        )
        require([r["task"] for r in results] == [*weak, control], "Incomplete panel")
        scored = paired.score_rows(results)
        branches[arm].update(scored)
        metrics[arm] = scored["metrics"]
    comparison = research_policy.compare(branches, weak, proposal)
    mechanism = paired.contrast(branches, proposal)
    attempts = read_json(ledger.root / "reservations.json")["attempts"]
    require(all(a["status"] == "verified" for a in attempts.values()), "Pending calls")
    return {
        "metrics": metrics,
        "control": {a: branches[a]["control"] for a in ARMS},
        "costs": dict(Counter(x["resource"] for x in attempts.values())),
        "copy_before": sum(r["copy_observed"] for r in branches["base"]["rows"].values()),
        "copy_after": sum(r["copy_observed"] for r in branches["challenger"]["rows"].values()),
        "mechanism": {k: v for k, v in mechanism.items() if k != "writer_effect"},
        "passed": bool(comparison["passed"] and mechanism["observed_reduction"]),
        "reason": comparison["reason"],
        "paired_delta": comparison["delta"],
        "common": comparison["common"],
        "action": "unconfirmed",
        "adoption_allowed": False,
        "heldout": "unavailable",
    }


def campaign(adapter, args, dev):
    require(
        adapter.rewrite_research
        and args.split == "dev"
        and args.workers == args.rounds == 1
        and not args.continuous
        and args.campaign_id in (NAME, FOLLOWUP)
        and dev == adapter.catalog(),
        "Invalid live settings",
    )
    require(args.cost_manifest is not None, "Explicit live cost manifest required")
    path = args.cost_manifest.absolute()
    require(
        "test" not in path.parts
        and digest(read_json(local(Path(path.anchor), path.relative_to(path.anchor))))
        == digest(manifest(args.campaign_id)),
        "Wrong live manifest",
    )
    candidate_isolation.probe_isolation()
    root = local(adapter.root, "runs/novel_prose/rewrite-research/" + args.campaign_id)
    with tempfile.TemporaryDirectory() as tmp:
        staging = Path(tmp)
        plan = freeze(staging, adapter, dev, args.campaign_id)
        contract = plan[-1]
        print("Plan", digest(contract)[:16], "eligible", contract["eligible"], flush=True)
        if args.dry_run:
            prepare(adapter, staging / "dry", *plan)
            return 0
        require(
            root.exists() == args.resume, "Use a fresh screen or explicitly resume the previous screen"
        )
        if not args.resume:
            root.mkdir(mode=0o700, parents=True, exist_ok=False)
        with local(root, "screen.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            state = local(root, "state.json")
            if args.resume:
                require(read_json(state) == contract, "Changed live campaign")
            else:
                write_json(state, contract)
            report = local(root, "screen.json")
            if not report.exists():
                os.environ["PROSE_BOUNDED_GATE"] = "1"
                require(
                    shutil.which("codex") and (Path.home() / ".codex/auth.json").is_file(),
                    "Codex CLI unavailable",
                )
                ledger = Ledger(root / "attempts", args.campaign_id, TOTAL, PER_ARM)
                folder = root / "round-000001"
                missing = any(
                    not (folder / a / "rollouts" / t / "result.json").is_file()
                    for a in ARMS
                    for t in plan[2]
                )
                credential = None
                if missing:
                    credential = os.environ.pop("NVIDIA_API_KEY", None) or getpass.getpass(
                        "NVIDIA credential: "
                    )
                    require(credential.startswith("nvapi-"), "NVIDIA credential unavailable")
                prepare(adapter, folder, *plan, ledger, credential)
                del credential
                write_json(report, evaluate(adapter, folder, *plan, ledger))
            print(json.dumps(read_json(report), sort_keys=True))
    return 0
