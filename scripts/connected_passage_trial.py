"""Matched Phase B1 screen. No judge, promotion, reflection or test dispatch."""
import argparse
from collections import Counter
import fcntl
import getpass
from functools import lru_cache
import hashlib
import importlib.util
import os
from pathlib import Path
import statistics
import sys
import tempfile
from unittest.mock import patch

from scripts import connected_passage as craft, evolution, prose_experience, specialists
from scripts.candidate_isolation import execute_candidate, probe_isolation
from scripts.datasets.build_tmas_benchmark.writers import verify
from scripts.phase3_gate import Gate, MODEL, NovelProseAdapter, providers
from scripts.prose_common import RUNS, SANDBOX, read_json, write_atomic, write_json
from scripts.prose_checkpoint import SEED
from scripts.wqrm_shadow import SHADOW

PRIOR = "cx-32911b80c1d0-mini-v4-matched"
CAP = 10
ARMS = ("syntax", "viewpoint")
MECHANICS = "d9cf18ff08dc9cf30d6a7bf62a39a66f238bae5f4163c722b71cdaf2d58dc906"
# Bind a single budget ledger to the experiment, even if implementation files change.
ROOT = RUNS / "novel_prose" / "cx-32911b80c1d0-b1-connected-passage"


def require(value, reason):
    if not value:
        raise RuntimeError(reason)


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def freeze(path, data):
    if path.exists():
        require(read_json(path) == data, "Frozen screen inputs have changed")
    else:
        write_json(path, data)


def stage(folder, arm):
    """Only the approved strategy constant differs between the candidate trees."""
    tree = folder / arm / "candidate"
    files = {"__init__.py": "", "mechanics.py": (SEED / "mechanics.py").read_text(),
             "edit_policy.py": (SANDBOX / "edit_policy.py").read_text(),
             "pipeline.py": Path(craft.__file__).read_text().replace("ARM = None", f"ARM = {arm!r}", 1)}
    require(digest(files["mechanics.py"]) == MECHANICS, "Frozen validator changed")
    for name, text in files.items():
        if not (tree/name).exists():
            write_atomic(tree/name, text)
        require((tree/name).read_text() == text, "Staged code drift")
    actual = evolution.tree_files(tree)
    require(set(actual) == set(files), "Unexpected candidate files")
    return tree, specialists._fingerprint(actual)


def panel(adapter):
    previous = read_json(ROOT.parent / PRIOR / "round-000001/snapshot.json")["mini"]
    tasks = evolution.stratified(adapter, adapter.tasks("dev"), 0)
    require(tasks == previous and len(set(tasks)) == 6 and all(t.startswith("dev/") for t in tasks),
            "Development panel drift")
    allowed = prose_experience._allowed_tasks(adapter)
    weak = [t for t in tasks if t in allowed]
    controls = [t for t in tasks if t not in allowed]
    require(len(weak) == 5 and len(controls) == 1 and adapter.scene(controls[0])["quality_tier"] == "strong",
            "Control partition changed")
    return weak, controls[0]


@lru_cache(maxsize=1)
def validator():
    path = SEED/"mechanics.py"
    require(digest(path.read_text()) == MECHANICS, "Validator trace needs review")
    spec = importlib.util.spec_from_file_location("sandbox.b1_mechanics", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def request(draft, arm):
    return craft.request(draft, arm, validator().protected_sentence_anchors)


def manifest(adapter, tasks):
    spans, approved = {}, {}
    for i, task in enumerate(tasks, 1):
        draft = adapter.scene(task)["ai_draft"]
        for arm in ARMS:
            (a,b), prompt, n = request(draft, arm)
            key = providers.fingerprint(["", prompt])
            entry = dict(start=a, end=b, words=n, passage_sha256=digest(draft[a:b]),
                         draft_sha256=digest(draft), paragraphs=1+draft[a:b].count("\n\n"))
            require(spans.setdefault(f"W{i}", entry) == entry and key not in approved, "Unmatched prompts")
            approved[key] = (task, arm, prompt, n, (a,b))
    require(len(approved) == CAP, "Expected ten distinct authorized requests")
    return spans, approved


def reserve(path, key, signature):
    """Called under the trial lock. A missing response never authorizes a second dispatch."""
    record = path / (key+".json")
    if record.exists():
        saved = read_json(record)
        require(saved.get("signature") == signature and saved.get("response")
                and saved.get("digest") == digest(saved["response"]), "Pending or incompatible dispatch")
        return saved["response"]
    require(len(list(path.glob("*.json"))) < CAP, "Writer limit reached")
    return None


class Writer:
    def __init__(self, root, approved, live):
        self.root, self.approved, self.live = root, approved, live
        self.used = set()

    def complete(self, task, arm, prompt, system, index, **opts):
        key = providers.fingerprint([system, prompt])
        expected = self.approved.get(key)
        require(expected and expected[:3] == (task,arm,prompt) and not system and index == 1
                and opts == dict(temperature=.9, target_words=expected[3],
                                 source_span=list(expected[4]), response_format="plain")
                and key not in self.used, "Unapproved request")
        self.used.add(key)
        if not self.live:
            return prompt[prompt.index("[P1]"):]
        path = self.root / "responses"
        signature = dict(model=MODEL, temperature=.9, arm=arm, payload_sha256=key)
        saved = reserve(path, key, signature)
        if saved is not None:
            return saved
        route = verify(MODEL)
        require(route["zero_cost"] is True and route["model_id"] == MODEL.split("/",1)[1],
                "No approved free Lightning route")
        route.update(purposes=["phase3-dev"], approved_payloads=[key],
                     retention="User accepts retention and training for authorized development drafting")
        gate = Gate({task: {key: (prompt, expected[3], arm)}}, [task])
        if not os.environ.get("NVIDIA_API_KEY"):
            os.environ["NVIDIA_API_KEY"] = getpass.getpass("NVIDIA credential: ")
        with tempfile.TemporaryDirectory() as tmp:
            routes = Path(tmp)/"routes.json"
            write_json(routes, {MODEL: route})
            with patch.dict(os.environ, NOVEL_PROSE_VERIFIED_ROUTES=str(routes)):
                providers.route_for(MODEL, "phase3-dev", key)
                record = path / (key+".json")
                state = dict(signature=signature, route=route)
                write_json(record, state)
                answer = gate.complete(task, prompt, system, opts, self.root/"writer-audit"/(key+".json"), 180)
                write_json(record, dict(state, response=answer, digest=digest(answer)))
                return answer


def execute(tree, draft, writer, task, arm, control=False):
    replies = []
    def complete(*args, **kwargs):
        require(not control, "Control dispatch prohibited")
        reply = writer.complete(task, arm, *args, **kwargs)
        replies.append(reply)
        return reply
    result = execute_candidate(tree, {"ai_draft":draft}, budget=0 if control else 1, complete=complete,
                               require_edits=True, verify_splices=True, edit_policy="semantic")
    require(not result["runtime_error"] and not result["budget_exceeded"]
            and result["llm_calls"] == len(replies) == int(not control),
            "Isolated pipeline failed: " + result["runtime_error"])
    if control:
        require(result["rewritten_text"] == draft, "Control regression")
    return result, replies[0] if replies else None


def veto(before, after):
    """Trace the exact pinned guard, without changing how it decides or duplicating its rules."""
    module = validator()
    reasons = {37:"added_capitalized_token", 40:"lost_capitalized_token", 49:"past_suspicion",
               51:"lost_qualifier", 58:"capitalized_order", 65:"roles", 67:"qualifier_order",
               70:"quantities", 90:"length", 92:"digits"}
    hit = []
    def trace(frame, event, arg):
        if frame.f_code in (module.valid_replacements.__code__, module.protected_sentence_anchors.__code__):
            if event == "line" and frame.f_lineno in reasons:
                hit.append(reasons[frame.f_lineno])
            return trace
    previous = sys.gettrace()
    try:
        sys.settrace(trace)
        accepted = module.valid_replacements(before, "[P1]"+after+"[/P1]", [(0,len(before))])
    finally:
        sys.settrace(previous)
    if accepted:
        return None
    require(hit, "Unclassified rejection")
    return hit[-1]


def measure(draft, arm, result, answer, score):
    (a,b), _, _ = request(draft, arm)
    before = draft[a:b]
    raw = craft.unpack(answer)
    retained = result["rewritten_text"]
    reason = "protocol" if raw is None else "exact_echo" if raw == before else veto(before, raw)
    if not reason:
        rejected = result["edit_stats"]["rejected"]
        reason = next(iter(rejected), "accepted")
    kept = raw if reason == "accepted" else before
    require(retained == draft[:a]+kept+draft[b:], "Host and sandbox retention disagree")

    def metrics(text):
        if text is None:
            return None
        scene = draft[:a]+text+draft[b:]
        return dict(scene_edit=evolution._edit_ratio(draft, scene), passage_edit=evolution._edit_ratio(before, text),
                    scene_shadow=score(draft,scene), passage_shadow=score(before,text),
                    words=len(craft.WORD.findall(text)), paragraphs=text.count("\n\n")+1,
                    paragraph_count_preserved=text.count("\n\n")==before.count("\n\n"),
                    sha256=digest(text))
    return dict(reason=reason, raw=metrics(raw), retained=metrics(kept))


def aggregate(rows):
    data = {"outcomes":dict(Counter(row["reason"] for row in rows))}
    for stage in ("raw","retained"):
        sample = [row[stage] for row in rows if row[stage] is not None]
        out = dict(n=len(sample), substantial=sum(x["scene_edit"] >= .03 for x in sample),
                   paragraphs_preserved=sum(x["paragraph_count_preserved"] for x in sample))
        for level in ("scene","passage"):
            values = [x[level+"_edit"] for x in sample]
            scores = [x[level+"_shadow"]["delta"] for x in sample if x[level+"_shadow"]["status"]=="ok"]
            out[level+"_edit"] = statistics.mean(values) if values else None
            out[level+"_delta"] = statistics.mean(scores) if scores else None
            out[level+"_scored"] = len(scores)
        data[stage] = out
    return data


def run(root, live):
    adapter = NovelProseAdapter(benchmark_version="challenge-v2")
    tasks, control = panel(adapter)
    folder = root/"round-000001"
    spans, approved = manifest(adapter, tasks)
    frozen = {arm:stage(folder,arm) for arm in ARMS}
    freeze(folder/"spans.json",spans)
    freeze(folder/"snapshot.json",dict(mode="pre-judge",writer=MODEL,temperature=.9,workers=1,
        arms={k:v[1] for k,v in frozen.items()}, approved=sorted(approved), cap=CAP,
        validator=MECHANICS, runner=digest(Path(__file__).read_text())))
    # Rehearse all ten exact requests plus both zero-budget control executions.
    dry = Writer(root, approved, False)
    for arm,(tree,_) in frozen.items():
        for task in tasks:
            draft = adapter.scene(task)["ai_draft"]
            result, reply = execute(tree,draft,dry,task,arm)
            (a,b), _, _ = request(draft,arm)
            require(craft.unpack(reply) == draft[a:b] and result["rewritten_text"] == draft
                    and result["edit_stats"]["rejected"] == {"cosmetic":1}, "Echo mismatch")
        execute(tree,adapter.scene(control)["ai_draft"],dry,control,arm,True)
    require(dry.used == set(approved), "Rehearsal incomplete")
    print("Isolation and multiline echoes passed", [p["words"] for p in spans.values()], flush=True)
    if not live:
        return
    writer = Writer(root, approved, True)
    rows = {arm:{} for arm in ARMS}
    for i, task in enumerate(tasks,1):
        draft = adapter.scene(task)["ai_draft"]
        for arm in (ARMS if i%2 else ARMS[::-1]):
            tree, fingerprint = frozen[arm]
            require(fingerprint == specialists._fingerprint(evolution.tree_files(tree)), "Candidate drift")
            result, reply = execute(tree,draft,writer,task,arm)
            name = f"W{i}"
            write_json(folder/arm/"rollouts"/task/"result.json",result)
            row = measure(draft, arm, result, reply, SHADOW.score)
            write_json(folder/arm/"measurements"/(name+".json"),row)
            rows[arm][name] = row
            print(f"{len(writer.used)}/{CAP}",name,arm,row["reason"],
                  *(round(row[k]["scene_edit"],4) if row[k] else None for k in ("raw","retained")),flush=True)
    require(len(writer.used) == CAP, "Incomplete panel")
    totals = {arm:aggregate(list(group.values())) for arm,group in rows.items()}
    report = dict(mode="pre-judge", rubric="b1-prejudge", writer=MODEL, temperature=.9, workers=1,
                  writer_requests=CAP, judge_calls=0, controls_checked=2, control_regressions=0,
                  promotion_allowed=False, promoted=False, held_out={"status":"unavailable"},
                  b2_eligible=any(t["retained"]["substantial"]>=2 for t in totals.values()), arms=totals)
    write_json(root/"measurements.json",rows)
    write_json(folder/"summary.json",report)
    print(report,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live",action="store_true")
    parser.add_argument("--pre-judge-only",action="store_true")
    args = parser.parse_args()
    if args.live != args.pre_judge_only:
        parser.error("Use --live --pre-judge-only together or neither for rehearsal")
    os.umask(0o077)
    probe_isolation()
    if not args.live:
        with tempfile.TemporaryDirectory() as tmp:
            run(Path(tmp),False)
        return
    ROOT.mkdir(parents=True,exist_ok=True)
    with (ROOT/"trial.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(ROOT,True)


if __name__ == "__main__":
    main()
