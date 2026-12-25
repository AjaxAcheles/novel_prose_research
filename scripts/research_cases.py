"""Trusted, offline development research. Only the projected sample view can reach a proposal."""
import fcntl
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from scripts.prose_common import read_json, write_atomic, write_json
from scripts.prose_reward import RUBRIC_VERSION

ZERO = {"writer": 0, "judge": 0, "research": 0}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def local(root, name):
    path = root
    for part in Path(name).parts:
        if part == ".." or Path(part).is_absolute():
            raise ValueError("Invalid local path")
        path = path / part
        if path.is_symlink():
            raise ValueError("Linked research paths are forbidden")
    return path


def pin_dev(root):
    """One-time trusted snapshot. Never refresh a campaign's allowlist implicitly."""
    folder = local(root, "runs/benchmarks/challenge-v2/drafts/dev")
    pins = {p.stem: hashlib.sha256(local(folder, p.name).read_bytes()).hexdigest()
            for p in sorted(folder.glob("*.json"))}
    if not pins:
        raise ValueError("Missing development drafts")
    target = local(root, "runs/rewrite-research/_history/dev-pin.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x") as handle:
        json.dump(pins, handle, indent=2)


def load_dev(root):
    pins = read_json(local(root, "runs/rewrite-research/_history/dev-pin.json"))
    if not isinstance(pins, dict) or not pins:
        raise ValueError("Missing approved development rows")
    scenes = {}
    for name, pin in sorted(pins.items()):
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", name):
            raise ValueError("Invalid development ID")
        task = "dev/" + name
        raw = local(root, "benchmark_data/" + task + ".json").read_bytes()
        derived = local(root, "runs/benchmarks/challenge-v2/drafts/" + task + ".json").read_bytes()
        d, src = json.loads(derived), json.loads(raw)
        if (hashlib.sha256(derived).hexdigest() != pin or d["task"] != task
                or d["source_sha256"] != hashlib.sha256(raw).hexdigest()
                or src["schema_version"] != 1 or src["split"] != "dev" or src["scene_id"] != name):
            raise ValueError("Development source or draft binding failed")
        control = d.get("human_control", False)
        if (type(control) is not bool or control != (d["quality_tier"] == "strong")
                or control != (d["ai_draft"] == src["human_gold"])):
            raise ValueError("Inconsistent protected draft")
        scenes[task] = dict(control=control, tier=d["quality_tier"], revision=pin, book=src["metadata"]["book_id"],
                            start=src["source"]["char_start"], end=src["source"]["char_end"],
                            context_before=src["context_before"], ai_draft=d["ai_draft"],
                            unavailable=control or d["quality_tier"] not in ("poor", "mediocre")
                            or d["anti_memorization"]["flagged"] is not False,
                            body=src["human_gold"])
    return scenes


def project_inputs(scene, *, context=True, supplied_outline=None):
    draft = scene["ai_draft"]
    if scene["unavailable"] or not isinstance(draft, str) or not draft.strip():
        raise ValueError("Unavailable revision input")
    result = {"ai_draft": draft}
    if context and scene.get("context_before"):
        if not isinstance(scene["context_before"], str):
            raise ValueError("Invalid committed context")
        if scene["context_before"].strip():
            result["context_before"] = scene["context_before"]
    if supplied_outline is not None:
        if isinstance(supplied_outline, str) and supplied_outline.strip():
            result["outline"] = supplied_outline
        elif (isinstance(supplied_outline, list) and supplied_outline
              and all(isinstance(x, str) and x.strip() for x in supplied_outline)):
            result["outline"] = supplied_outline.copy()
        else:
            raise ValueError("Supply outline text or an ordered list of story facts")
    return result


def prior_exposure(root, scenes):
    # Index only positive evidence. Opaque cache keys or absent legacy logs
    # cannot establish non-exposure. Never open historical mixed snapshots.
    base = local(root, "runs/novel_prose")
    hits = defaultdict(Counter)

    def index(directory, kind):
        if not directory.is_dir():
            return
        suffix = ".json" if kind == "probe" else "/result.json"
        for task in scenes:
            if local(directory, task.split("/")[1] + suffix).is_file():
                hits[task][kind] += 1

    def arms(folder):
        if folder.is_dir():
            for arm in folder.iterdir():
                if arm.name != "test" and not arm.is_symlink() and arm.is_dir():
                    yield arm

    for run in base.glob("cx-*"):
        if run.is_symlink():
            continue
        for folder in run.glob("round-*"):
            if folder.is_symlink() or not folder.is_dir():
                continue
            for arm in arms(folder):
                if arm.name != "evaluations":
                    index(local(arm, "evaluations/dev"), "probe")
                    index(local(arm, "rollouts/dev"), "rollout_cache")
            # Earliest rounds placed the arm below evaluations and cached
            # rollouts outside the campaign tree.
            for arm in arms(local(folder, "evaluations")):
                index(local(arm, "dev"), "probe")
            for arm in arms(local(base, f"rollouts/{run.name}/{folder.name}")):
                index(local(arm, "dev"), "rollout_cache")
    memory = local(base, "experience.jsonl")
    if memory.exists():
        with memory.open() as f:
            for line in f:
                for ref in json.loads(line)["citations"]:
                    path = Path(ref.get("pointer", {}).get("path", ""))
                    task = "dev/" + path.stem
                    if path.parent.name == "dev" and task in scenes:
                        hits[task]["feedback"] += 1
    snapshot = local(root, "runs/validator-replays/b3-connected-dev/snapshot.json")
    if snapshot.exists():
        drafts = Counter(c["draft"] for c in read_json(snapshot)["cells"].values())
        for task, scene in scenes.items():
            n = drafts[hashlib.sha256(scene["ai_draft"].encode()).hexdigest()]
            if n:
                hits[task]["b3_request"] = n
    return hits


def inventory(scenes, hits, *, verified_unused=()):
    """Only positive non-exposure evidence may establish freshness."""
    rows, fingerprints = {}, {}
    for task, s in scenes.items():
        if not task.startswith("dev/") or not 0 <= s["start"] < s["end"]:
            raise ValueError("Invalid development interval")
        evidence = dict(hits.get(task, {}))
        status = ("unavailable" if s["unavailable"] else "used" if evidence else
                  "fresh" if task in verified_unused else "unknown")
        rows[task] = dict(book=s["book"], start=s["start"], end=s["end"],
                          revision=s["revision"], status=status, evidence=evidence,
                          examples="unknown", opaque_ratings="unknown", overlaps=[])
        # Context is paragraph-normalized, so subtraction of its length is approximate.
        tokens = re.findall(r"\w+", (s["context_before"] + " " + s["body"]).casefold())
        fingerprints[task] = {tuple(tokens[i:i+8]) for i in range(len(tokens)-7)}
    for task, row in rows.items():
        for other, r in rows.items():
            if task == other:
                continue
            interval = (row["book"] == r["book"]
                        and row["start"] - len(scenes[task]["context_before"]) < r["end"]
                        and r["start"] - len(scenes[other]["context_before"]) < row["end"])
            if interval or not fingerprints[task].isdisjoint(fingerprints[other]):
                row["overlaps"].append(other)
    return rows


def reserve_panels(rows):
    reserved, books = [], set()
    for task, row in sorted(rows.items()):
        if row["status"] != "fresh" or row["book"] in books:
            continue
        if any(rows[t]["status"] != "fresh" for t in row["overlaps"]):
            continue
        row["status"] = "reserved"
        reserved.append(task)
        books.add(row["book"])
    screen = [t for t, r in sorted(rows.items()) if r["status"] == "used"
              and not any(rows[u]["status"] in ("reserved", "unavailable") for u in r["overlaps"])]
    return {"confirmation": reserved, "exploration": screen}


class SampleView:
    """No reference to the adapter, real IDs, control labels or private metadata."""
    def __init__(self, adapter, tasks):
        self.samples = {f"sample-{i}": adapter.revision_inputs(t)["ai_draft"]
                        for i, t in enumerate(tasks)}

    def scene(self, alias):
        return {"ai_draft": self.samples[alias], "metadata": {"genre": None, "era": None}}


def composition_status(adapter):
    from scripts.sealed_exclusion import INDEX, Exclusion
    if not local(adapter.root, INDEX).is_file():
        return "disabled_missing_sealed_exclusion_index"
    Exclusion(adapter.root)
    return "sealed_available_in_loop"


def rehearsal_round(adapter, panels):
    from scripts.evolution import _samples
    view = SampleView(adapter, panels["exploration"])
    proposal = _samples(view, sorted(view.samples))
    # One-shot previews never compose. The continuous driver verifies the pinned index.
    return dict(proposal_samples=len(proposal), retrieval=[], references=[],
                composition=composition_status(adapter),
                reflection={"status": "offline_no_observations", "lessons": []})


def feedback_round(adapter, folder, panels, index, report, *, reflector=None):
    """Freeze the same evidence block used by propose(). Do not invoke a proposer."""
    from scripts import evolution, prose_experience as memory
    store = local(folder, "memory")
    round_root = local(folder, f"round-{index:06d}")
    path = local(round_root, "snapshot.json")
    if path.exists():
        frozen = read_json(path)
    else:
        frozen = {}
        memory.freeze_experience(frozen, store, ["hybrid"])
        write_json(path, frozen)
    history = evolution.proposal_history(frozen, "hybrid")
    if report.get("version") == "offline-story-v1":
        from scripts import story_replay, revision_runner
        report["story"] = story_replay.replay(adapter, digest(frozen))
        prompt = revision_runner.proposal(adapter, panels["exploration"], history)
        payload = json.loads(prompt.split("\n\n")[-1])
        sample = payload["dev_examples"]
    else:
        view = SampleView(adapter, panels["exploration"])
        sample = evolution._samples(view, sorted(view.samples))
        payload = evolution.proposal_evidence(sample, history)
    feedback = payload["recent_and_top_results"]
    # Persist only the public feedback and a digest of the private prompt inputs.
    result = {**report, "proposal_samples": len(sample), "proposal_digest": digest(payload),
              "feedback": feedback, "references": [], "composition": composition_status(adapter)}
    if local(round_root, "summary.json").exists():
        memory.prepare_reflection(adapter, round_root, store)
    memory.pending_reflections(adapter, store, reflector=reflector)
    result["reflection"] = {"queue": "campaign memory", "dispatch": "disabled"}
    return result


def rehearse(adapter, args, dev):
    campaign = args.campaign_id or ""
    if (not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", campaign)
            or not adapter.rewrite_research or not dev or dev != adapter.catalog()
            or args.split != "dev" or args.continuous or args.workers != 1 or args.rounds < 1):
        raise ValueError("Invalid bounded development campaign")
    costs = {"campaign_id": campaign, **ZERO}
    if args.cost_manifest:
        if "test" in args.cost_manifest.parts or ".." in args.cost_manifest.parts:
            raise ValueError("Invalid cost manifest path")
        path = args.cost_manifest.absolute()
        if digest(read_json(local(Path(path.anchor), path.relative_to(path.anchor)))) != digest(costs):
            raise ValueError("Offline campaigns require matching campaign ID and zero integer ceilings")
    elif not args.dry_run:
        raise ValueError("Offline execution requires --cost-manifest")
    scenes = adapter._scenes
    rows = inventory(scenes, prior_exposure(adapter.root, scenes))
    panels = reserve_panels(rows)
    manifest = dict(campaign=campaign, version="offline-v1", rubric=RUBRIC_VERSION,
                    scene_identity=digest(dev), rounds=args.rounds, costs=costs,
                    inventory=rows, panels=panels, heldout=[], heldout_status="unavailable",
                    adoption_allowed=False)
    diagnostics = getattr(args, "import_diagnostics", False)
    if diagnostics:
        adapter.exploration = frozenset(panels["exploration"])
        manifest["version"] = "offline-feedback-v1"
    if getattr(args, "verify_rewriting", False):
        from scripts import story_contract as story
        manifest.update(version="offline-story-v1", rubric=story.STORY_RUBRIC,
                        evaluation_identity=story.evaluation_id(dev))
    report = {k: v for k, v in manifest.items() if k not in ("inventory", "panels")}
    report.update(exposure=dict(Counter(r["status"] for r in rows.values())),
                  books=len({r["book"] for r in rows.values()}),
                  confirmation_books=len(panels["confirmation"]), logical=ZERO, physical=ZERO)
    folder = local(adapter.root, "runs/novel_prose/rewrite-research/" + campaign)
    state = local(folder, "state.json")
    if folder.exists() != args.resume:
        raise ValueError("Use --resume only for an existing rehearsal")
    if args.resume and (not state.is_file() or digest(read_json(state)) != digest(manifest)):
        raise ValueError("Incompatible campaign state or exposure history")
    if args.dry_run:
        if diagnostics:
            import tempfile
            from scripts import prose_experience
            with tempfile.TemporaryDirectory() as tmp:
                record = prose_experience.backfill(adapter, Path(tmp) / "memory")
                report["counts"] = record["diagnostic"]["counts"]
                result = feedback_round(adapter, Path(tmp), panels, 1, report)
        else:
            result = {**report, **rehearsal_round(adapter, panels)}
        print(json.dumps(result, sort_keys=True))
        return 0
    folder.mkdir(mode=0o700, parents=True, exist_ok=args.resume)
    with local(folder, "campaign.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not args.resume:
            write_json(state, manifest)
        elif digest(read_json(state)) != digest(manifest):
            raise ValueError("Campaign state changed")
        event = json.dumps({"event": "offline_panels_frozen", "manifest": digest(manifest)}) + "\n"
        for name, content in (("events.jsonl", event), ("calls.jsonl", "")):
            log = local(folder, name)
            if not log.exists():
                write_atomic(log, content)
            if log.read_text() != content:
                raise ValueError("Unexpected events or calls in offline rehearsal")
        if diagnostics:
            from scripts import prose_experience
            record = prose_experience.backfill(adapter, local(folder, "memory"))
            report["counts"] = record["diagnostic"]["counts"]
        else:
            expected = {**report, **rehearsal_round(adapter, panels)}
        for index in range(1, args.rounds + 1):
            path = local(folder, f"round-{index:06d}/report.json")
            if diagnostics:
                expected = feedback_round(adapter, folder, panels, index, report)
            if path.exists():
                prior = read_json(path)
                # Availability in old one-shot reports describes the original machine.
                if prior.get("composition") == "disabled_missing_sealed_exclusion_index":
                    expected = dict(expected, composition=prior["composition"])
                if digest(prior) != digest(expected):
                    raise ValueError("Changed rehearsal report")
            else:
                write_json(path, expected)
        print(json.dumps(read_json(path), sort_keys=True))
    return 0
