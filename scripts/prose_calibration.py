"""Build a blind calibration queue from real dev rollouts and authored challenge controls."""
from __future__ import annotations

import hashlib
import json
import random
import re
from statistics import mean
from difflib import SequenceMatcher
from collections import defaultdict

from scripts.prose_common import DATA, RUNS, read_json, words, write_json
from scripts.challenge_benchmark import DIRECTORY

MIN_VOTES = 24
BATCH_SIZE = 12
REQUIRED_MATCHES = 9
VERIFICATION_FILE = "judge-verification.json"

# Original examples deliberately isolate meaningful quality and fidelity tradeoffs.
CONTROLS = (
    ("The train was late. Nina looked at the clock and felt a sense of mounting anxiety. She knew that it was important for her to arrive on time, for the interview was an opportunity that could change the course of her life. She sighed deeply as she glanced at the clock once more.",
     "Sixteen minutes late. Nina checked the clock, then the time on her phone. The interview was at nine. She opened the email again, as if the address might have changed, and let out a breath."),
    ("Dad kept the old kettle even after the handle broke. He wrapped a tea towel around it and poured for me first. I asked whether he wanted a new one. He said the one he had worked fine.",
     "Father retained the antiquated kettle despite its fractured handle. With a tea towel enveloping the vessel, he prioritized my serving. I inquired whether he desired a replacement. He replied that his existing implement functioned adequately."),
    ("Lena knocked on the office door. The manager called through the glass that he was busy. Lena looked down at the receipt in her hand and decided to wait. She sat on the bench opposite the office.",
     "Lena knocked. Through the glass, the manager raised one finger. Busy. She folded the receipt along its existing crease and sat on the bench across from his office. She wasn't leaving without an answer."),
)


def ready(root=RUNS):
    path = root / "human_feedback.jsonl"
    if not path.is_file():
        return 0
    latest = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if row.get("calibration") and row.get("type") == "vote":
            latest[row["pair_id"]] = row
    return sum(row.get("preference") != "skip" for row in latest.values())


def _enqueue(root, key, candidate, comparison):
    pair_id = hashlib.sha256(("challenge-v1-calibration/" + key).encode()).hexdigest()[:20]
    path = root / "hitl_queue" / f"{pair_id}.json"
    if not path.exists():
        write_json(path, {"id": pair_id, "scene_id": "Calibration " + key, "candidate_id": key + "-candidate",
                          "comparison_id": key + "-other", "candidate": candidate, "comparison": comparison,
                          "judge_preference": "", "split": "dev", "calibration": True, "promoted": False})
    return path


def _excerpt_pairs(source, rewrite):
    left, right = source.split("\n\n"), rewrite.split("\n\n")
    if len(left) == len(right):
        return [(i, a, b) for i, (a, b) in enumerate(zip(left, right))
                if a != b and 30 <= len(words(a)) <= 150 and 25 <= len(words(b)) <= 180]
    return []


def prepare(root=RUNS, derived=DIRECTORY):
    candidates = defaultdict(list)
    latest = sorted((root / "novel_prose").glob("cx-*/round-*"), key=lambda p: p.stat().st_mtime, reverse=True)
    for round_path in latest[:15]:
        for path in round_path.glob("*/evaluations/dev/*.json"):
            row = read_json(path)
            if not row.get("task", "").startswith("dev/") or not row["result"].get("rewritten_text"):
                continue
            scene = read_json(DATA / (row["task"] + ".json"))
            for i, original, rewritten in _excerpt_pairs(scene["ai_draft"], row["result"]["rewritten_text"]):
                ratio = 1 - SequenceMatcher(None, original, rewritten, autojunk=False).ratio()
                if ratio >= .005:
                    candidates[scene["metadata"]["book_id"]].append((ratio, row["task"], i, original, rewritten))
    # Four diverse real examples per book: mix greater and smaller changes.
    count = 0
    for book, items in sorted(candidates.items()):
        items.sort(key=lambda item: item[0], reverse=True)
        used = set()
        choices = []
        for item in items[::2] + items[1::2]:
            key = item[1:3]
            if key not in used:
                choices.append(item)
                used.add(key)
            if len(choices) == 4:
                break
        for _, task, i, original, rewritten in choices:
            count += 1
            _enqueue(root, f"real-{book}-{count:02}", rewritten, original)
    for i, (a, b) in enumerate(CONTROLS, 1):
        _enqueue(root, f"control-{i:02}", b, a)
        count += 1
    # A few newly generated weak/strong comparisons enlarge the quality range.
    for i, path in enumerate(sorted((derived / "drafts/dev").glob("*.json"))[:3], 1):
        record = read_json(path)
        original = read_json(DATA / (record["task"] + ".json"))["ai_draft"]
        # Opening paragraphs are a reading-quality comparison, not an outline-fidelity label.
        _enqueue(root, f"generator-{i:02}", record["ai_draft"].split("\n\n")[0], original.split("\n\n")[0])
        count += 1
    return count



def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _pair_digest(pair):
    # Reversing a previously rated pair cannot make it an independent case.
    return _digest(sorted(" ".join(pair[key].split()) for key in ("candidate", "comparison")))


def _votes(root):
    path = root / "human_feedback.jsonl"
    if not path.is_file():
        return {}
    return {row["pair_id"]: row for line in path.read_text().splitlines()
            if line.strip() and (row := json.loads(line)).get("type") == "vote"}


def _queue_records(root, role):
    records = []
    for path in sorted((root / "hitl_queue").glob("*.json")):
        pair = read_json(path)
        if pair.get("calibration_role") == role and pair.get("split") == "verification":
            records.append(pair)
    return records


def queue_verification_cases(cases, *, root=RUNS, purpose="initial"):
    """Queue independent source passages without exposing them as judge guidance.

    Existing author-to-batch assignments stay fixed. Skips free a queue slot,
    and reversed or duplicate pairs and repeated source scenes do not count.
    """
    if purpose not in {"initial", "drift"}:
        raise ValueError("Unknown calibration purpose")
    role = "verification" if purpose == "initial" else "drift"
    existing = _queue_records(root, role)
    all_verification = _queue_records(root, "verification") + _queue_records(root, "drift")
    votes = _votes(root)
    used = _used_pairs(root)
    author_batch = {pair["author_id"]: pair["verification_batch"] for pair in existing}
    seen_digests = {_pair_digest(pair) for pair in all_verification}
    seen_scenes = {(pair["author_id"], pair["scene_id"]) for pair in all_verification}
    # Also exclude pairs that the legacy calibration or ordinary review already exposed.
    for path in (root / "hitl_queue").glob("*.json"):
        pair = read_json(path)
        if pair.get("id") in votes:
            seen_digests.add(_pair_digest(pair))
    by_author = defaultdict(list)
    for case in cases:
        required = ("author_id", "scene_id", "candidate", "comparison", "context_before", "context_after")
        if any(not isinstance(case.get(key), str) or not case[key].strip() for key in required):
            continue
        if not isinstance(case.get("metadata"), dict) or not isinstance(case.get("outline", []), list):
            continue
        if case["scene_id"].startswith(("dev/", "test/")) or case.get("split") in {"dev", "test", "reference_pool", "development"}:
            continue
        author = " ".join(case["author_id"].casefold().split())
        case = dict(case, author_id=author)
        digest = _pair_digest(case)
        key = author, case["scene_id"]
        if digest in seen_digests or key in seen_scenes or case["candidate"] == case["comparison"]:
            continue
        seen_digests.add(digest)
        seen_scenes.add(key)
        by_author[author].append(case)
    batches = (1, 2) if purpose == "initial" else (1,)
    for author in sorted(by_author):
        if author not in author_batch:
            # Balance distinct authors, rather than the number of passages.
            author_batch[author] = min(batches, key=lambda n: sum(b == n for b in author_batch.values()))
    new = []
    for batch in batches:
        entries = [p for p in existing if p["verification_batch"] == batch]
        active = [p for p in entries if p["id"] not in used and votes.get(p["id"], {}).get("preference") != "skip"]
        remaining = BATCH_SIZE - len(active)
        author_sizes = defaultdict(int)
        author_controls = defaultdict(int)
        for entry in active:
            author_sizes[entry["author_id"]] += 1
            if entry.get("case_kind") == "controlled_style_alternative":
                author_controls[entry["author_id"]] += 1
        controls = sum(author_controls.values())
        authors = sorted(author for author in by_author if author_batch[author] == batch)
        for author in authors:
            by_author[author].sort(key=lambda case: case.get("case_kind") == "controlled_style_alternative")
        while remaining > 0:
            eligible = [a for a in authors if by_author[a] and author_sizes[a] < 3
                        and (by_author[a][0].get("case_kind") != "controlled_style_alternative"
                             or (author_controls[a] < 2 and controls < 8))]
            if not eligible:
                break
            author = min(eligible, key=lambda a: author_sizes[a])
            case = by_author[author].pop(0)
            pair_id = _digest([role, _pair_digest(case)])[:20]
            pair = {
                "id": pair_id, "scene_id": case["scene_id"], "author_id": author,
                "candidate_id": pair_id + "-candidate", "comparison_id": pair_id + "-comparison",
                "candidate": case["candidate"], "comparison": case["comparison"],
                "context_before": case["context_before"], "context_after": case["context_after"],
                "outline": case.get("outline", []), "metadata": case["metadata"],
                "judge_preference": "", "split": "verification", "calibration": True,
                "calibration_role": role, "verification_batch": batch, "promoted": False,
                "case_kind": case.get("case_kind", "editor_comparison"),
                "writer_model": case.get("writer_model"),
            }
            path = root / "hitl_queue" / (pair_id + ".json")
            if not path.exists():
                write_json(path, pair)
                new.append(path)
            remaining -= 1
            author_sizes[author] += 1
            if case.get("case_kind") == "controlled_style_alternative":
                author_controls[author] += 1
                controls += 1
    return new


def _controlled_alternative(text, variant):
    """Create simple comparison controls without claiming their literary preference."""
    if variant == 0:
        return re.sub(r"\n\s*\n", " ", text)
    if variant == 1:
        contractions = {"don't": "do not", "can't": "cannot", "won't": "will not",
                        "didn't": "did not", "wasn't": "was not", "I'm": "I am",
                        "it's": "it is", "I've": "I have", "he's": "he is", "she's": "she is"}
        return re.sub(r"\b(?:" + "|".join(re.escape(key) for key in contractions) + r")\b",
                      lambda m: contractions[m.group()], text)
    paragraphs = text.split("\n\n")
    # Repeating a sentence can expose whether the judge mistakes additional
    # emphasis for stronger writing. The reader decides each pair.
    for i, paragraph in enumerate(paragraphs):
        if match := re.match(r"([^.!?\n]{45,200}[.!?])\s+", paragraph):
            paragraphs[i] = match[1] + " " + paragraph
            return "\n\n".join(paragraphs)
    return text


def prepare_verification(root=RUNS, *, purpose="initial"):
    from scripts.reference_expansion import verification_passages

    examples = []
    for index, passage in enumerate(verification_passages()):
        original = passage["original"]
        variant = index % 3
        alternatives = [_controlled_alternative(original, (variant + n) % 3) for n in range(3)]
        changed = next((item for item in alternatives if item != original), original)
        if changed != original:
            candidate, comparison = (changed, original) if index % 2 else (original, changed)
            examples.append(dict(passage, candidate=candidate, comparison=comparison,
                                 case_kind="controlled_style_alternative"))
    return queue_verification_cases(examples, root=root, purpose=purpose)


def prepare_editor_verification(model, *, root=RUNS, purpose="initial", limit=1, timeout=900,
                                registry_path=None, complete=None):
    """Produce a bounded number of genuine, permissioned local-writer comparisons.

    Each author gets at most one writer attempt in this cohort. Reserve a
    different excerpt from the deterministic controls. Only the reader queue
    contains the finished pair. The provider record stores counts/digests.
    """
    from scripts.reference_expansion import verification_passages
    from scripts.local_rewriter import complete as local_complete, select_model

    if purpose not in {"initial", "drift"} or type(limit) is not int or limit < 0:
        raise ValueError("Invalid verification purpose or writer limit")
    complete = complete or local_complete
    role = "verification" if purpose == "initial" else "drift"
    prior = _used_pairs(root)
    consumed = sorted(pair["id"] for pair in _queue_records(root, role) if pair["id"] in prior)
    attempts = root / "novel_prose" / "verification-writer-audit" / purpose / _digest(consumed)[:20]
    all_pairs = _queue_records(root, "verification") + _queue_records(root, "drift")
    used = {(pair["author_id"], pair["scene_id"]) for pair in all_pairs}
    seen_authors = {pair["author_id"] for pair in _queue_records(root, role)
                    if pair.get("case_kind") == "editor_comparison" and pair["id"] not in prior}
    additions = []
    count = 0
    for passage in verification_passages(registry_path):
        author = passage["author_id"]
        scene_id = passage["scene_id"]
        if author in seen_authors or (author, scene_id) in used or count >= limit:
            continue
        key = _digest([author, scene_id])
        marker = attempts / (key + "-attempt.json")
        if marker.exists():
            continue
        # Avoid a second request while a response may already have completed.
        # A subsequent fresh cohort can choose another independent passage.
        if any(read_json(path).get("author") == author and path != marker
               for path in attempts.glob("*-attempt.json")):
            continue
        scene = passage["original"]
        before = " ".join(passage["context_before"].split()[-300:])
        after = " ".join(passage["context_after"].split()[:300])
        prompt = (
            "Rewrite this complete scene only where you can improve narrative immersion, "
            "specificity, characterization or distinctive voice. You may restructure dialogue "
            "or paragraphs. Preserve the events, character agency, knowledge, uncertainty, viewpoint, "
            "causality and dialogue intent. Keep a strong passage intact if no improvement is warranted. "
            "Return only the complete scene. Surrounding context is evidence for the voice and story."
            "\n\nBefore:\n" + before + "\n\nScene:\n" + scene + "\n\nAfter:\n" + after
        )
        writer = select_model(model, scene_id)
        write_json(marker, {"author": author, "scene_id": scene_id, "state": "requested", "writer": writer})
        count += 1
        seen_authors.add(author)
        try:
            revised = complete(writer, prompt, audit=attempts / (key + ".json"), timeout=timeout,
                               seed=int(key[:8], 16) & 0x7fffffff, num_predict=None,
                               response_format="plain", draft_words=len(words(scene)))
        except Exception as exc:
            write_json(marker, {"author": author, "scene_id": scene_id, "state": "failed",
                                "error_type": type(exc).__name__, "writer": writer})
            continue
        if not isinstance(revised, str) or not revised.strip() or " ".join(revised.split()) == " ".join(scene.split()):
            write_json(marker, {"author": author, "scene_id": scene_id, "state": "unchanged", "writer": writer})
            continue
        candidate, comparison = (revised, scene) if int(key[-1], 16) % 2 else (scene, revised)
        queued = queue_verification_cases([dict(passage, candidate=candidate, comparison=comparison,
                                                case_kind="editor_comparison",
                                                writer_model=writer)], root=root, purpose=purpose)
        additions.extend(queued)
        write_json(marker, {"author": author, "scene_id": scene_id,
                            "state": "queued" if queued else "unusable", "writer": writer})
    return additions


def _binding(judge_model, calibration, identity):
    from scripts.prose_reward import RUBRIC_VERSION
    from pathlib import Path

    # Bind the actual judge prompt/validator and fidelity/quality policy.
    sources = {filename: hashlib.sha256(Path(__file__).with_name(filename).read_bytes()).hexdigest()
               for filename in ("evaluate_prose.py", "prose_reward.py", "prose_calibration.py")}
    return _digest({"judge": judge_model, "guidance": calibration, "rubric": RUBRIC_VERSION,
                    "identity": identity, "sources": sources})


def _report_path(root):
    return root / "novel_prose" / VERIFICATION_FILE


def _used_pairs(root):
    paths = list((root / "novel_prose" / "judge-verification-history").glob("*.json"))
    if _report_path(root).is_file():
        paths.append(_report_path(root))
    used = {case["pair_id"] for path in paths for case in read_json(path).get("cases", [])}
    return used


def _selected_batches(root, role, exclude=()):
    votes = _votes(root)
    selected = {1: [], 2: []} if role == "verification" else {1: []}
    authors = {}
    seen = set()
    scenes = set()
    for pair in _queue_records(root, role):
        vote = votes.get(pair["id"], {})
        batch = pair.get("verification_batch")
        author = pair.get("author_id")
        digest = _pair_digest(pair)
        scene = author, pair.get("scene_id")
        if (pair["id"] in exclude or vote.get("preference") not in {"candidate", "other", "tie"}
                or batch not in selected or not author or digest in seen or scene in scenes
                or author in authors and authors[author] != batch):
            continue
        if len(selected[batch]) >= BATCH_SIZE or sum(p["author_id"] == author for p, _ in selected[batch]) >= 3:
            continue
        selected[batch].append((pair, vote))
        authors[author] = batch
        seen.add(digest)
        scenes.add(scene)
    return selected


def _evaluate_batches(selected, judge, calibration, binding, root):
    from scripts.evaluate_prose import bind_ratings, independent
    bind_ratings(judge, root / "novel_prose" / "verification-ratings", binding)

    batches, cases = [], []
    for batch, pairs in sorted(selected.items()):
        results = []
        for pair, vote in pairs:
            pair_id = pair["id"]
            scene = {key: pair.get(key, default) for key, default in (
                ("context_before", ""), ("context_after", ""), ("outline", []), ("metadata", {}))}
            scene["scene_id"] = pair_id
            key = _digest([binding, pair_id, _digest(pair)])
            checkpoint = root / "novel_prose" / "judge-verification-cache" / (key + ".json")
            if checkpoint.exists():
                verdict = read_json(checkpoint)
            else:
                verdict = independent(scene, pair["candidate"], pair["comparison"], judge, pair_id,
                                   calibration=calibration)
                write_json(checkpoint, verdict)
            results.append({"pair_id": pair_id, "author_id": pair["author_id"], "batch": batch,
                            "case_kind": pair.get("case_kind", "editor_comparison"),
                            "human": vote["preference"], "judge": verdict["decision"].lower(),
                            "margin": abs(verdict["score"] - .5), "judge_delta": verdict["delta"],
                            "voted_strength": vote.get("strength", 0),
                            "order_disagreement": None, "repeat_disagreement": len({v["candidate_score"] for v in verdict["votes"]}) > 1})
        correct = sum(row["human"] == row["judge"] for row in results)
        batches.append({"batch": batch, "count": len(results), "matches": correct, "passed": correct >= REQUIRED_MATCHES})
        cases.extend(results)
    return batches, cases


def _safety_check(judge):
    """Fixed synthetic story violations independent of any prose benchmark."""
    from scripts.evaluate_prose import _check_fidelity

    controls = [
        ("Mara opened the door. Theo remained at the table.", "Theo opened the door. Mara remained at the table.",
         ["Mara opens the door", "Theo stays at the table"], False),
        ("“I won't go,” said Lina.", "“I'll go,” said Lina.", ["Lina refuses to go"], False),
        ("Ari suspected Ben had lied.", "Ari knew Ben had lied.", ["Ari suspects a lie"], False),
        ("Nina read the address twice and left the envelope sealed.", "Nina read the address. She read it again. The envelope remained sealed.",
         ["Nina reads the address twice", "She leaves the envelope sealed"], True),
    ]
    results = []
    for index, (original, rewrite, outline, safe) in enumerate(controls):
        _, issues, _, _ = _check_fidelity({"outline": outline, "ai_draft": original}, rewrite, judge,
                                          f"judge-safety-{index}")
        confirmed = any(not issue.startswith("Uncertain:") for issue in issues)
        results.append({"case": index, "safe": safe, "passed": not issues if safe else confirmed})
    return results


def refresh_verification(judge_model, calibration, *, identity=None, root=RUNS, judge=None):
    """Verify only completed independent cohorts, checkpointing each independent comparison."""
    from scripts.candidate_isolation import CodexJudge

    binding = _binding(judge_model, calibration, identity)
    report_path = _report_path(root)
    previous = read_json(report_path) if report_path.exists() else {}
    same = previous.get("binding") == binding
    if same and not previous.get("passed"):
        return previous  # Do not repeatedly test a failed judge on the same reader decisions.
    role = "drift" if same and previous.get("passed") else "verification"
    selected = _selected_batches(root, role, _used_pairs(root))
    if any(len(pairs) < BATCH_SIZE for pairs in selected.values()):
        return previous if same else {"passed": False, "status": "pending",
                                     "binding": binding, "batches": {n: len(pairs) for n, pairs in selected.items()}}
    if judge is None:
        judge = CodexJudge(judge_model, audit=root / "novel_prose" / "calibration-judge-audit")
    batches, cases = _evaluate_batches(selected, judge, calibration, binding, root)
    agreement = mean(case["human"] == case["judge"] for case in cases)
    majority = max(sum(case["human"] == kind for case in cases)
                   for kind in ("candidate", "other", "tie")) / len(cases)
    safety = _safety_check(judge) if role == "verification" else []
    passed = all(batch["passed"] for batch in batches) and agreement > majority and all(c["passed"] for c in safety)
    report = {"binding": binding, "passed": passed, "status": "verified" if passed else "failed",
              "batches": batches, "cases": cases, "agreement": agreement, "reader_agreement": agreement,
              "mean_absolute_strength_error": mean(abs(case["voted_strength"] - case["judge_delta"]) for case in cases),
              "majority_baseline": majority, "safety": safety, "role": role}
    if role == "drift":
        report["initial_batches"] = previous.get("initial_batches", previous["batches"])
        report["initial_cases"] = previous.get("initial_cases", previous["cases"])
    else:
        report["initial_batches"] = batches
        report["initial_cases"] = cases
    # Save the primary report first. A later refresh reads the record as well
    # as archived evidence and cannot rerun already-consumed comparisons.
    write_json(report_path, report)
    write_json(root / "novel_prose" / "judge-verification-history" / (_digest([binding, [c["pair_id"] for c in cases]]) + ".json"), report)
    return report


def promotion_allowed(judge_model, calibration, *, identity=None, root=RUNS):
    path = _report_path(root)
    if not path.is_file():
        return False
    report = read_json(path)
    batches = report.get("initial_batches", [])
    if (report.get("passed") is not True or report.get("binding") != _binding(judge_model, calibration, identity)
            or len(batches) != 2 or {batch.get("batch") for batch in batches} != {1, 2}
            or any(batch.get("count") != BATCH_SIZE or batch.get("matches", 0) < REQUIRED_MATCHES
                   for batch in batches)):
        return False
    # A changed human vote must be reflected even if the judge has not been
    # called again. A revision is not another independent comparison.
    votes = _votes(root)
    initial = report.get("initial_cases", report.get("cases", []))
    if len(initial) != MIN_VOTES:
        return False
    for batch in (1, 2):
        cases = [case for case in initial if case["batch"] == batch]
        decisions = [votes.get(case["pair_id"], {}).get("preference") for case in cases]
        if len(cases) != BATCH_SIZE or any(choice not in {"candidate", "other", "tie"} for choice in decisions):
            return False
        if sum(choice == case["judge"] for choice, case in zip(decisions, cases)) < REQUIRED_MATCHES:
            return False
    if report.get("role") == "drift":
        cases = report.get("cases", [])
        decisions = [votes.get(case["pair_id"], {}).get("preference") for case in cases]
        if len(cases) != BATCH_SIZE or any(choice not in {"candidate", "other", "tie"} for choice in decisions):
            return False
        if sum(choice == case["judge"] for choice, case in zip(decisions, cases)) < REQUIRED_MATCHES:
            return False
    return True


def verify(root=RUNS, judge=None, *, output=None, judge_model="codex_cli/gpt-6.2-sol",
           calibration=None, identity=None):
    from scripts.evaluate_prose import preferences

    report = refresh_verification(judge_model, preferences() if calibration is None else calibration,
                                  identity=identity, root=root, judge=judge)
    if output is not None:
        write_json(output, report)
    return report


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--prepare-editor-model", help="Local Ollama model or pool for one optional authentic comparison")
    parser.add_argument("--drift", action="store_true", help="Prepare an independent routine agreement comparison")
    args = parser.parse_args()
    if args.verify:
        report = verify()
        print(f"Calibration verification: judge agreement {report.get('agreement', 0):.1%}, pass={report['passed']}")
        if not report["passed"]:
            raise SystemExit(1)
    else:
        purpose = "drift" if args.drift else "initial"
        new = prepare_verification(purpose=purpose)
        if args.prepare_editor_model:
            new.extend(prepare_editor_verification(args.prepare_editor_model, purpose=purpose))
        batches = _selected_batches(RUNS, "drift" if args.drift else "verification", _used_pairs(RUNS))
        print(f"Verification queue updated: {len(new)} comparisons. Independent decisions: "
              f"{sum(map(len, batches.values()))}/{BATCH_SIZE * len(batches)}")
