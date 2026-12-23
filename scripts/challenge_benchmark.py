"""Generate, review and freeze a separate weak-draft benchmark; originals remain read-only."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from scripts.build_benchmark import compare_draft
from scripts.local_rewriter import DEFAULT_MODEL, check_model, complete as local_complete, model_names
from scripts import writer_providers
from scripts.prose_common import DATA, ROOT, RUNS, read_json, words, write_json, ask_json

VERSION = "challenge-v1"
DIRECTORY = RUNS / "benchmarks" / VERSION
HUMAN_CONTROL_VERSION = "challenge-v2"
HUMAN_CONTROL_DIRECTORY = RUNS / "benchmarks" / HUMAN_CONTROL_VERSION
TIERS = {"dev": (10, 6, 4), "test": (4, 2, 2)}
TIERS_ORDER = ("poor", "mediocre", "strong")
HELDOUT_MODEL = "ollama/gemma4:26b-a4b-it-qat"
GENERATOR_POOL = ",".join("ollama/" + name for name in model_names(DEFAULT_MODEL)[1:] + model_names(DEFAULT_MODEL)[:1])


def complete(model, prompt, **options):
    """Benchmark draft generation may use explicitly permitted free writer routes."""
    if model.startswith("ollama/"):
        return local_complete(model, prompt, **options)
    target_words = max(20, min(2500, int(options.get("num_predict", 2400) / 2)))
    answer = writer_providers.complete(model, prompt, purpose="benchmark-draft",
                                       target_words=target_words, **options)
    for marker in options.get("stop", ()):
        if answer.rstrip().endswith(marker):
            answer = answer.rstrip()[:-len(marker)].rstrip()
    return answer


def _require_provisional(destination):
    manifest = destination / "manifest.json"
    if manifest.exists() and read_json(manifest).get("status") == "frozen":
        raise ValueError("The challenge benchmark is frozen; create a new version for changes")


def source_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def schedule(adapter, split):
    groups = defaultdict(list)
    for task in sorted(adapter.tasks(split)):
        groups[adapter.scene(task)["metadata"]["book_id"]].append(task)
    ordered = [group[i] for i in range(max(map(len, groups.values())))
               for group in groups.values() if i < len(group)]
    tiers = [tier for tier, count in zip(TIERS_ORDER, TIERS[split]) for _ in range(count)]
    if len(ordered) != len(tiers):
        raise ValueError(f"Unexpected {split} source count: {len(ordered)}")
    return list(zip(ordered, tiers))


def _segmented_draft(model, scene, target, seed, destination, task, revision, attempt):
    """Generate consecutive outline segments with bounded lengths; retain the held-out generator."""
    outline = scene["outline"]
    sections = min(len(outline), 3 if target > 1000 else 2)
    if sections < 2:
        raise ValueError("Outline too short for segmented generation")
    paragraphs, prompts, seeds = [], [], []
    for index in range(sections):
        start, end = index * len(outline) // sections, (index + 1) * len(outline) // sections
        beats = outline[start:end]
        target_words = round(target / sections)
        prior = " ".join((paragraphs[-1] if paragraphs else scene["context_before"]).split()[-160:])
        upcoming = outline[end:end + 1] if end < len(outline) else [" ".join(scene["context_after"].split()[:100])]
        request = (f"Write part {index + 1} of {sections} of one fiction scene, about {target_words} words. "
                   "Dramatize only the assigned beats, in order, preserving names, viewpoint, tense and dialogue intent. "
                   "Continue from the previous prose without repeating it. Stop after the last assigned beat and write END_SEGMENT. "
                   "Return only this part of the prose. The upcoming beat is context only, not part of this section.\n\n"
                   + json.dumps({"metadata": {k: scene["metadata"].get(k) for k in
                                              ("genre", "era", "pov", "tense", "tone", "character_notes")},
                                 "previous": prior, "assigned_beats": beats, "upcoming": upcoming}, ensure_ascii=False))
        part_seed = seed + index
        print(f"{task}: {model} segment {index + 1}/{sections}", flush=True)
        text = complete(model, request, system="Write fiction faithfully from the supplied outline.",
                        audit=destination / "generation-audit" / task / f"r{revision}-{attempt}-part-{index + 1}.json",
                        timeout=900, seed=part_seed, num_predict=1600, stop=("END_SEGMENT",))
        if not 100 <= len(words(text)) <= 800:
            raise ValueError(f"Segment {index + 1} returned an unsuitable length")
        paragraphs.append(text.strip())
        prompts.append(request)
        seeds.append(part_seed)
    return "\n\n".join(paragraphs), prompts, seeds


def _scaffold_draft(model, scene, seed, destination, task, revision, attempt, tier="poor"):
    """Recover extremely dense outlines via the original AI draft, never the human gold."""
    import re
    source = scene["ai_draft"]
    sentences = re.split(r"(?<=[.!?])\s+|\n\n+", source)
    chunks, pending = [], []
    for sentence in sentences:
        if pending and len(words(" ".join(pending + [sentence]))) > 210:
            chunks.append(" ".join(pending))
            pending = []
        pending.append(sentence)
    if pending:
        chunks.append(" ".join(pending))
    outputs, prompts, seeds = [], [], []
    for index, chunk in enumerate(chunks):
        size = len(words(chunk))
        part_seed = seed + index
        register = ("Write a readable, natural but unpolished fiction draft. " if tier == "mediocre" else "Produce an independent rough fiction draft. ")
        request = (register + "Retell every concrete event in the passage below in order, "
                   "keep the same character names, viewpoint, tense, dialogue meaning and setting. Do not add details or exposition. "
                   f"Use about {max(20, round(size * .85))} words, no more than {max(30, round(size * 1.08))} words. "
                   "Write prose only, then END_SEGMENT. Do not summarize, continue beyond this passage, repeat it, or explain.\n\n"
                   + json.dumps({"passage": chunk, "preceding_context": " ".join(outputs[-1].split()[-50:]) if outputs else "",
                                 "metadata": {k: scene["metadata"].get(k) for k in ("pov", "tense")}}, ensure_ascii=False))
        cache = destination / "generation-parts" / task / f"r{revision}-{attempt}-{index + 1}.json"
        ident = hashlib.sha256((model + str(part_seed) + request).encode()).hexdigest()
        saved = read_json(cache) if cache.is_file() else {}
        if saved.get("identity") == ident:
            text = saved["text"]
        else:
            print(f"{task}: {model} scaffold segment {index + 1}/{len(chunks)}", flush=True)
            text = complete(model, request, system="Preserve the story while writing a first draft.",
                            audit=destination / "generation-audit" / task / f"r{revision}-{attempt}-scaffold-{index + 1}.json",
                            seed=part_seed, timeout=900, num_predict=max(160, min(600, size * 3)), stop=("END_SEGMENT",))
            if not max(5, size * .5) <= len(words(text)) <= max(35, size * 1.22):
                raise ValueError(f"Scaffold segment {index + 1} returned an unsuitable length ({len(words(text))} vs {size})")
            write_json(cache, {"identity": ident, "text": text})
        outputs.append(text.strip())
        prompts.append(request)
        seeds.append(part_seed)
    return "\n\n".join(outputs), prompts, seeds


def generate(adapter, destination, *, pool=GENERATOR_POOL, heldout_model=HELDOUT_MODEL, split="dev", limit=None, retry_mismatched=False, only=None, targets=None):
    """Save provisional records individually, allowing interruption and restart."""
    _require_provisional(destination)
    if pool.startswith(("nvidia/", "cline/")) and "," not in pool:
        models = [pool]
    else:
        models = ["ollama/" + name for name in model_names(pool)]
    selected_pool = pool if split == "dev" else heldout_model
    if selected_pool.startswith("ollama/"):
        check_model(selected_pool)
    count = 0
    for i, (task, requested) in enumerate(schedule(adapter, split)):
        if only is not None and task not in only:
            continue
        if targets is not None:
            requested = targets[task]
        path = destination / "drafts" / (task + ".json")
        original = DATA / (task + ".json")
        revision = 0
        if path.exists():
            prior = read_json(path)
            if prior["source_sha256"] != source_hash(original):
                raise ValueError(f"Source changed for {task}")
            if (not retry_mismatched or (requested == "strong" and targets is None) or not prior.get("assessment")
                    or (prior["quality_tier"] == requested and prior["baseline_coverage"] >= .85)):
                continue
            revision = prior.get("revision", 0) + 1
            write_json(destination / "draft-history" / task / f'{revision - 1}.json', prior)
        scene = adapter.scene(task)
        protocol = "single"
        if requested == "strong" and targets is None:
            protocol = "original"
            text, model, request = scene["ai_draft"], "original-frozen", ""
            generation_seed = None
            audit = scene["anti_memorization"]["final"]
        else:
            model = models[(i + revision) % len(models)] if split == "dev" else heldout_model
            target = min(1250, max(650, len(words(scene["ai_draft"]))))
            request = ("Write the missing fiction scene using the ordered beats. Keep all events and dialogue intent. "
                       "Copy names, locations, relationships, and facts exactly. Never introduce a new setting or event. "
                       "Use original words and connect to the given context. Return the scene only, no explanation. "
                       f"Aim for about {target} words. Stop immediately after the last beat and write END_SCENE. "
                       "Do not repeat, continue or add an afterword.\n\n"
                       + json.dumps({"metadata": {k: scene["metadata"].get(k) for k in
                                                  ("genre", "era", "pov", "tense", "tone", "character_notes")},
                                     "before": " ".join(scene["context_before"].split()[-250:]), "outline": scene["outline"],
                                     "after": " ".join(scene["context_after"].split()[:250])}, ensure_ascii=False))
            if requested == "mediocre":
                request += "\nKeep the narrative voice and sentence rhythm natural; avoid needless repetition."
            failure_path = destination / "generation-failures" / (task + ".json")
            history = read_json(failure_path) if failure_path.exists() else []
            prior_failures = len(history)
            for attempt in range(1, 4):
                try:
                    if targets is not None and requested in ("mediocre", "strong"):
                        model = heldout_model
                    elif split == "dev":
                        model = models[(i + revision + attempt - 1 + prior_failures) % len(models)]
                    generation_seed = 1000 + i * 10 + attempt + revision * 10000 + prior_failures * 100
                    print(f"{task}: generating {model}, attempt {attempt}", flush=True)
                    if targets is not None and requested in ("mediocre", "strong"):
                        protocol = "editorial-repair"
                        register = ("Produce compelling, publication-quality fiction with a distinctive voice, purposeful rhythm, precise concrete imagery, and natural dialogue. Remove stock phrasing, overexplaining and generic AI diction." if requested == "strong" else "Produce clear, natural, readable fiction with consistent viewpoint and dialogue. Use restrained language and avoid stock phrasing.")
                        actual_request = (register + " Edit the supplied AI draft substantially but preserve every event, name, causal relation, dialogue intent, viewpoint and tense. No new plot details. Return only the complete rewritten scene, ending with END_SCENE.\n\n" + json.dumps({"draft": scene["ai_draft"], "metadata": scene["metadata"]}, ensure_ascii=False))
                        actual_seed = generation_seed
                        text = complete(model, actual_request, system="You are a skilled fiction editor preserving story fidelity.", audit=destination / "generation-audit" / task / f"r{revision}-{attempt}.json", timeout=900, seed=generation_seed, num_predict=3200, stop=("END_SCENE",))
                    elif (split == "test" and prior_failures + attempt > 6) or (revision > 0 and requested == "mediocre") or (revision > 0 and prior.get("baseline_coverage", 1) < .85):
                        protocol = "scaffold"
                        text, actual_request, actual_seed = _scaffold_draft(model, scene, generation_seed, destination, task, revision, attempt, requested)
                    elif split == "test" and prior_failures + attempt > 1:
                        protocol = "segmented"
                        text, actual_request, actual_seed = _segmented_draft(model, scene, target, generation_seed,
                                                                             destination, task, revision, attempt)
                    else:
                        protocol = "single"
                        text = complete(model, request, system="Write fiction faithfully from the supplied outline.",
                                        audit=destination / "generation-audit" / task / f"r{revision}-{attempt}.json", timeout=900,
                                        seed=generation_seed, num_predict=2400, stop=("END_SCENE",))
                        actual_request, actual_seed = request, generation_seed
                    audit = compare_draft(text, scene["human_gold"])
                    n = len(words(text))
                    if 500 <= n <= 1500 and not audit["flagged"]:
                        break
                    reason = f"length={n}, overlap_flag={audit['flagged']}"
                    print(f"{task}: rejected provisional output {reason}", flush=True)
                except ValueError as exc:
                    reason = str(exc)
                    print(f"{task}: {reason}", flush=True)
                history.append({"model": model, "seed": generation_seed, "reason": reason})
                write_json(failure_path, history)
                request += f"\nKeep the scene to about {target} words and return only the scene, ending with END_SCENE."
            else:
                print(f"{task}: generation failed length or overlap validation; retry later", flush=True)
                continue
        if protocol != "original":
            request, generation_seed = actual_request, actual_seed
        record = {"task": task, "revision": revision, "generation_protocol": protocol, "requested_tier": requested, "quality_tier": None, "generator": model,
                  "generation_prompt": request, "generation_seed": generation_seed, "source_sha256": source_hash(original),
                  "ai_draft": text, "anti_memorization": audit}
        write_json(path, record)
        count += 1
        print(f"{task}: saved provisional {requested} draft ({len(words(text))} words; {model})", flush=True)
        if limit is not None and count >= limit:
            break
    return count


def review(adapter, destination, judge, *, limit=None, only=None):
    """Serialize independent judge work while local draft generation continues."""
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / "assessment.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _review(adapter, destination, judge, limit=limit, only=only)


def _review(adapter, destination, judge, *, limit=None, only=None):
    """Independently label draft quality and baseline coverage before freezing."""
    _require_provisional(destination)
    count = 0
    for split in ("dev", "test"):
        for task, _ in schedule(adapter, split):
            if only is not None and task not in only:
                continue
            path = destination / "drafts" / (task + ".json")
            if not path.exists():
                continue
            record = read_json(path)
            if record.get("assessment"):
                continue
            scene = adapter.scene(task)
            def validate(reply):
                tier = reply["tier"]
                beats = reply["beat_scores"]
                if tier not in TIERS_ORDER or len(beats) != len(scene["outline"]) or any(type(x) is not int or x not in (0, 1) for x in beats):
                    raise ValueError("Invalid draft assessment")
                if not isinstance(reply.get("defects"), list) or any(not isinstance(x, str) for x in reply["defects"]):
                    raise ValueError("Invalid defect list")
                return reply
            from scripts.evaluate_prose import preferences
            assessment = ask_json(judge, "Independently classify the prose quality of this draft: poor (pervasive generic AI phrasing, "
                                  "clumsiness, repetition, flat voice), mediocre (readable but clear improvements possible), or strong "
                                  "(convincing fiction with little headroom). Check each outline beat for coverage. "
                                  "Return JSON with tier, beat_scores (0 or 1 per outline beat), and defects (concise list). "
                                  "Evaluate the draft as written; do not infer quality from model identity.\n\n" + json.dumps({
                                      "draft": record["ai_draft"], "outline": scene["outline"], "metadata": scene["metadata"],
                                      "editorial_calibration": preferences()}, ensure_ascii=False),
                                  task + "-draft-quality", validate)
            record["assessment"] = assessment
            record["quality_tier"] = assessment["tier"]
            record["baseline_coverage"] = sum(assessment["beat_scores"]) / len(assessment["beat_scores"])
            write_json(path, record)
            print(f"{task}: {record['quality_tier']}, baseline coverage {record['baseline_coverage']:.1%}", flush=True)
            count += 1
            if limit is not None and count >= limit:
                return count
    return count


def freeze(adapter, destination, *, waive_quality_mix=False):
    """Publish only a complete, independently assessed, balanced immutable corpus."""
    from collections import Counter
    _require_provisional(destination)
    records = {}
    actual_mix = {}
    for split, desired in TIERS.items():
        tiers = Counter()
        for task, _ in schedule(adapter, split):
            path = destination / "drafts" / (task + ".json")
            if not path.is_file():
                raise ValueError(f"Missing generated draft: {task}")
            record = read_json(path)
            if (record.get("quality_tier") not in TIERS_ORDER or record.get("baseline_coverage", 0) < .85
                    or record["anti_memorization"].get("flagged")):
                raise ValueError(f"Draft {task} lacks an acceptable independent assessment")
            if record["source_sha256"] != source_hash(DATA / (task + ".json")):
                raise ValueError(f"Source changed for {task}")
            tiers[record["quality_tier"]] += 1
            records[task] = source_hash(path)
        actual_mix[split] = dict(tiers)
        if not waive_quality_mix and tuple(tiers[t] for t in TIERS_ORDER) != desired:
            raise ValueError(f"{split} assessed quality mix {dict(tiers)} differs from required {desired}; regenerate/review selected drafts")
    manifest = {"version": VERSION, "status": "frozen", "records": records, "quality_mix": actual_mix}
    if waive_quality_mix:
        manifest["user_accepted_without_verification"] = True
    write_json(destination / "manifest.json", manifest)


def publish_human_controls(adapter, source=DIRECTORY, destination=HUMAN_CONTROL_DIRECTORY):
    """Derive a separate balanced corpus from assessed drafts and exact published controls."""
    from collections import Counter
    from itertools import combinations

    _require_provisional(destination)
    prior = read_json(source / "manifest.json")
    if prior.get("status") != "frozen" or prior.get("version") != VERSION:
        raise ValueError("Expected a frozen challenge-v1 source")
    records, actual_mix = {}, {}
    controls = []
    for split, desired in TIERS.items():
        rows = {}
        for task, _ in schedule(adapter, split):
            path = source / "drafts" / (task + ".json")
            if prior["records"].get(task) != source_hash(path):
                raise ValueError(f"Source draft changed: {task}")
            record = read_json(path)
            if (record["source_sha256"] != source_hash(DATA / (task + ".json"))
                    or not record.get("assessment") or record.get("baseline_coverage", 0) < .85
                    or record["anti_memorization"].get("flagged")):
                raise ValueError(f"Invalid source draft: {task}")
            rows[task] = record
        books = {task: adapter.scene(task)["metadata"]["book_id"] for task in rows}
        counts = Counter(row["quality_tier"] for row in rows.values())
        needed = Counter({tier: counts[tier] - desired[i] for i, tier in enumerate(TIERS_ORDER[:2])})
        eligible = [choice for choice in combinations(sorted(rows), desired[2])
                    if Counter(rows[task]["quality_tier"] for task in choice) == needed
                    and len({books[task] for task in choice}) == len(set(books.values()))]
        if not eligible:
            raise ValueError(f"Cannot construct balanced human controls across books for {split}")
        picked = min(eligible, key=lambda choice: (max(Counter(books[t] for t in choice).values()), choice))
        for task, record in rows.items():
            if task in picked:
                text = adapter.scene(task)["human_gold"]
                if not text.strip() or len(words(text)) > 2500:
                    raise ValueError(f"Unsuitable published control: {task}")
                record = {"task": task, "source_sha256": record["source_sha256"], "quality_tier": "strong",
                          "requested_tier": "strong", "generator": "published-human-original",
                          "generation_protocol": "human-control", "human_control": True,
                          "ai_draft": text, "assessment": {"tier": "strong", "basis": "published original control"},
                          "anti_memorization": {"flagged": False, "intentional_human_control": True}}
                controls.append(task)
            path = destination / "drafts" / (task + ".json")
            write_json(path, record)
            records[task] = source_hash(path)
            rows[task] = record
        actual_mix[split] = dict(Counter(row["quality_tier"] for row in rows.values()))
        if tuple(actual_mix[split].get(tier, 0) for tier in TIERS_ORDER) != desired:
            raise ValueError(f"Unexpected tier mix for {split}")
    manifest = {"version": HUMAN_CONTROL_VERSION, "status": "frozen", "records": records,
                "quality_mix": actual_mix, "human_controls": controls, "derived_from": source_hash(source / "manifest.json"),
                "user_accepted_without_verification": prior.get("user_accepted_without_verification", False)}
    write_json(destination / "manifest.json", manifest)
    return manifest


def build(adapter, destination, judge):
    """Complete the pilot before spending time on the remaining source scenes."""
    pilot = [task for task, _ in schedule(adapter, "dev")[:3]]
    if not all((destination / "drafts" / (task + ".json")).exists() for task in pilot):
        generate(adapter, destination, split="dev", only=pilot)
    if not all((destination / "drafts" / (task + ".json")).exists() for task in pilot):
        raise ValueError("The three-scene generation pilot is incomplete")
    for attempt in range(3):
        if not all(read_json(destination / "drafts" / (task + ".json")).get("assessment") for task in pilot):
            review(adapter, destination, judge, only=pilot)
        records = [read_json(destination / "drafts" / (task + ".json")) for task in pilot]
        if (all(r.get("baseline_coverage", 0) >= .85 for r in records)
                and any(r.get("quality_tier") == "poor" for r in records)
                and sum(r.get("quality_tier") != "strong" for r in records) >= 2):
            break
        if attempt == 2:
            raise ValueError("Pilot quality separation or baseline coverage was insufficient after retries")
        print("Pilot needs better beat coverage or more quality headroom; regenerating affected drafts", flush=True)
        generate(adapter, destination, split="dev", only=pilot, retry_mismatched=True)
    print("Three-scene pilot shows adequate headroom and coverage; expanding benchmark", flush=True)
    from scripts.prose_calibration import prepare
    prepare()
    for split in ("dev", "test"):
        for attempt in range(3):
            missing = [task for task, _ in schedule(adapter, split)
                       if not (destination / "drafts" / (task + ".json")).is_file()]
            if not missing:
                break
            generate(adapter, destination, split=split, only=missing)
        missing = [task for task, _ in schedule(adapter, split)
                   if not (destination / "drafts" / (task + ".json")).is_file()]
        if missing:
            raise ValueError(f"Incomplete {split} generation after bounded retries: {', '.join(missing)}")
    review(adapter, destination, judge)
    for _ in range(5):
        try:
            freeze(adapter, destination)
            return
        except ValueError as exc:
            print(f"Independent quality/coverage check: {exc}", flush=True)
        for split in ("dev", "test"):
            targets = repair_targets(adapter, destination, split)
            if targets:
                print(f"{split}: independent quality repair targets {targets}", flush=True)
                generate(adapter, destination, split=split, retry_mismatched=True, only=targets, targets=targets)
                review(adapter, destination, judge, only=targets)
    freeze(adapter, destination)


def repair_targets(adapter, destination, split):
    """Choose new generation targets from excess tiers and unusable drafts, without changing assessments."""
    from collections import Counter
    rows = [(task, read_json(destination / "drafts" / (task + ".json"))) for task, _ in schedule(adapter, split)]
    valid = [(task, row) for task, row in rows if row.get("quality_tier") in TIERS_ORDER
             and row.get("baseline_coverage", 0) >= .85 and not row["anti_memorization"].get("flagged")]
    counts = Counter(row["quality_tier"] for _, row in valid)
    desired = dict(zip(TIERS_ORDER, TIERS[split]))
    available = [(task, row) for task, row in rows if (task, row) not in valid]
    for tier in TIERS_ORDER:
        excess = max(0, counts[tier] - desired[tier])
        options = sorted(((task, row) for task, row in valid if row["quality_tier"] == tier),
                         key=lambda pair: (pair[1]["requested_tier"] == tier, pair[1].get("revision", 0), pair[0]))
        available.extend(options[:excess])
    targets = {}
    for tier in reversed(TIERS_ORDER):
        for _ in range(max(0, desired[tier] - counts[tier])):
            task, _ = min(available, key=lambda pair: (pair[1]["requested_tier"] != tier, pair[1].get("revision", 0), pair[0]))
            available = [pair for pair in available if pair[0] != task]
            targets[task] = tier
    return targets


def smoke_heldout(destination):
    check_model(HELDOUT_MODEL)
    text = complete(HELDOUT_MODEL, 'Retell this in 25–45 words. Preserve the name Mara, the ferry and the exact speech: "I will wait." '
                    'Mara hurried to the ferry dock. The ferry had not arrived. "I will wait," she said to the clerk. '
                    'Return only the short prose.', system="You are writing a short scene.",
                    audit=destination / "generation-audit" / "moe-smoke.json", timeout=300, seed=42, num_predict=180)
    if not 10 <= len(words(text)) <= 100 or "Mara" not in text or "ferry" not in text.casefold():
        raise ValueError("Replacement held-out model failed the short drafting smoke test")
    print(f"Replacement held-out model smoke passed: {HELDOUT_MODEL}, {len(words(text))} words", flush=True)


def main():
    from harness2.benchmarks.novel_prose import NovelProseAdapter
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("generate", "review", "freeze", "build", "smoke-heldout", "human-controls"))
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--retry-mismatched", action="store_true", help="Regenerate assessed weak drafts that did not meet their quality or coverage target")
    args = parser.parse_args()
    adapter = NovelProseAdapter(benchmark_version="original")
    if args.action == "human-controls":
        manifest = publish_human_controls(adapter)
        print(f"Frozen {manifest['version']}: {manifest['quality_mix']}")
    elif args.action == "smoke-heldout":
        smoke_heldout(DIRECTORY)
    elif args.action == "generate":
        generate(adapter, DIRECTORY, split=args.split, limit=args.limit, retry_mismatched=args.retry_mismatched)
    elif args.action in ("review", "build"):
        from scripts.candidate_isolation import CodexJudge
        judge = CodexJudge(adapter.judge_model, audit=DIRECTORY / "assessment-audit")
        if args.action == "build":
            build(adapter, DIRECTORY, judge)
        else:
            review(adapter, DIRECTORY, judge, limit=args.limit)
    else:
        freeze(adapter, DIRECTORY)


if __name__ == "__main__":
    main()
