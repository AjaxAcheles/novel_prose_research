"""Read the frozen B-series only. No model loading, regular adapters or prompt exports."""
import hashlib
import json
from pathlib import Path

from scripts.research_cases import local

# This binds the specific Phase 0 inventory. A replacement archive requires review.
INDEX = "2fea67062026a8d184ce4b17183d126e824308903c243f4c7384c202e6fcb412"
CODES = set(("complete missing_close accepted protocol lost_capitalized_token added_capitalized_token "
             "lost_qualifier fact_negation quantities cosmetic length roles modality dialogue story "
             "negation uncertainty quantity logic tense polarity exact_echo copied_context").split())


def check(ok):
    if not ok:
        raise ValueError("Unverified diagnostic linkage or schema")


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def flags(row):
    fields = ("legacy", "normalized", "selector", "protocol", "reason", "strict")
    reasons = {row[k] for k in fields if row.get(k)}
    reasons.update(row["factual_flags"], row["lexical_flags"])
    check(reasons <= CODES and type(row["names_changed"]) is bool)
    if row["names_changed"]:
        reasons.add("names_changed")
    return sorted(reasons)


def read_history(adapter, allowed, *, span_check=None, archived_error=None):
    from scripts import connected_passage_trial as b1, connected_validator_replay as replay
    from scripts import connected_b2 as b2, connected_b3 as b3, connected_b3_report as report
    root = adapter.root
    index = local(root, "runs/rewrite-research/_history/history.sha256").read_bytes()
    check(sha(index) == INDEX)
    pins = {name: h for h, name in (line.split("  ", 1) for line in index.decode().splitlines())}

    def read(folder, name):
        path = (folder / name).relative_to(root)
        check(str(path) in pins)
        data = local(root, path).read_bytes()
        check(sha(data) == pins[str(path)])
        return json.loads(data)

    def response(folder, key, arm):
        saved = read(folder, f"responses/{key}.json")
        audit = read(folder, f"writer-audit/{key}.json")
        route, text = saved["route"], saved["response"]
        check(saved["signature"] == dict(model=b1.MODEL, temperature=.9, arm=arm, payload_sha256=key)
              and saved["digest"] == b1.digest(text) and route["zero_cost"] is True
              and route["model_id"] == audit["model"] == b1.MODEL.split("/", 1)[1]
              and route["purposes"] == ["phase3-dev"] and route["approved_payloads"] == [key]
              and route["terms"] == b1.providers.FREE_PAGE and route["pricing_page_sha256"]
              and audit["matched_model"] is True and audit["temperature"] == .9
              and audit["purpose"] == "phase3-dev" and audit["finish_reason"] == "stop"
              and audit["characters"] == len(text))
        return text

    def verify_files(folder, keys):
        directory = local(root, folder.relative_to(root))
        check({p.stem for p in directory.glob("*.json")} == set(keys))

    spans = read(b1.ROOT, "round-000001/spans.json")
    snap = read(b1.ROOT, "round-000001/snapshot.json")
    first = read(b1.ROOT, "round-000001/summary.json")
    check(first["writer_requests"] == 10 and first["judge_calls"] == 0
          and not first["promotion_allowed"] and not first["control_regressions"]
          and snap["runner"] == b1.digest(Path(b1.__file__).read_text())
          and snap["validator"] == b1.MECHANICS)
    measurements = read(b1.ROOT, "measurements.json")
    original = read(b1.ROOT, "diagnostics.json")["rows"]
    variants = read(b2.B15, "diagnostics.json")
    check(variants["diagnostics_sha256"] == replay.FROZEN and variants["source"] == b1.ROOT.name
          and variants["writer_calls"] == variants["judge_calls"] == 0
          and snap["writer"] == b1.MODEL and snap["temperature"] == .9)
    by_hash = {b1.digest(adapter._scenes[t]["ai_draft"]): t for t in allowed}
    check(len(by_hash) == len(allowed))
    trials = {(r["id"], r["arm"]): r for r in variants["rows"]}
    check(len(trials) == len(variants["rows"]) == 10)
    bindings, selected, cases, requests, links = {}, {}, {}, {}, []
    for name, span in spans.items():
        check(span["draft_sha256"] in by_hash)
        task = by_hash[span["draft_sha256"]]
        scene = adapter._scenes[task]
        draft, before = scene["ai_draft"], scene["context_before"]
        window = span["start"], span["end"]
        check(span["passage_sha256"] == b1.digest(draft[slice(*window)]))
        for arm in b1.ARMS:
            bounds, prompt, words = b1.request(draft, arm)
            key = b1.providers.fingerprint(["", prompt])
            check(tuple(bounds) == window and span["words"] == words and key not in bindings)
            reply = response(b1.ROOT, key, arm)
            result = read(b1.ROOT, f"round-000001/{arm}/rollouts/{task}/result.json")
            trace, = result["attribution"]["calls"]
            check(trace["response_sha256"] == b1.digest(reply) and trace["source_span"] == list(window)
                  and trace["prompt_sha256"] == b1.digest("\0" + prompt))
            r, m = trials[name, arm], measurements[arm][name]
            protocol, body = replay.archive.diagnostic_text(reply)
            check(r["reply_sha256"] == b1.digest(reply) and r["checks"]["protocol"] == protocol
                  and body and b1.digest(body) == original[arm][name]["raw"]["sha256"]
                  and m == read(b1.ROOT, f"round-000001/{arm}/measurements/{name}.json")
                  and m["reason"] == r["decisions"]["strict"] == original[arm][name]["reason"]
                  and m["retained"]["scene_edit"] == 0
                  and set(r["decisions"]) == set(replay.VARIANTS)
                  and set(r["decisions"].values()) <= CODES)
            bindings[key] = dict(id=key[:20], arm=arm, reason=m["reason"], decisions=r["decisions"],
                                 flags=flags(r["checks"]))
            if r["raw"]["scene_delta"] > 0:
                # Recompute the private B2 input digest on the host, never export the input.
                source = local(root, "benchmark_data/" + task + ".json")
                raw = source.read_bytes()
                derived = local(root, "runs/benchmarks/challenge-v2/drafts/" + task + ".json").read_bytes()
                check(sha(derived) == scene["revision"] and sha(raw) == json.loads(derived)["source_sha256"])
                src = json.loads(raw)
                material = {k: src[k] for k in ("outline", "context_before", "context_after")}
                material["ai_draft"] = draft
                text = draft[:window[0]] + body + draft[window[1]:]
                selected[name+"-"+arm] = (key, b1.digest(json.dumps([material, text], sort_keys=True)), r)
        for arm in (b3.ARMS if int(name[1:]) % 2 else b3.ARMS[::-1]):
            targets = b3.plan(draft, window, arm)
            prompt = b3.make_prompt(before, draft, window, targets, arm)
            key = b1.providers.fingerprint(["", prompt])
            words = sum(len(b3.WORD.findall(draft[a:b])) for a, b in targets)
            cases[key] = (name, arm, draft, window, targets, before)
            requests[key] = (task, arm, prompt, words, window)
    check(sorted(bindings) == snap["approved"] and len(bindings) == len(cases) == 10)
    for directory, keys in ((b1.ROOT, bindings), (b3.ROOT, cases)):
        for subdir in ("responses", "writer-audit"):
            verify_files(directory / subdir, keys)
    stamp = read(b2.ROOT, "snapshot.json")
    summary = read(b2.ROOT, "summary.json")
    ledger = read(b2.ROOT, "ledger.json")
    check(stamp["cases"] == {k: v[1] for k, v in selected.items()}
          and stamp["b15"] == b2.CHECKSUM and stamp["model"] == summary["model"] == b2.MODEL
          and summary["identity"] == "b2-"+b1.digest(json.dumps(stamp, sort_keys=True))
          and len(ledger) == len(selected) == 3 and set(selected) == {r["case"] for r in ledger}
          and summary["writer_calls"] == 0 and summary["diagnostic_only"] is True)
    verify_files(b2.ROOT / "judge_audit", [entry["key"] for entry in ledger])
    for entry in ledger:
        slot = entry["case"]
        audit = read(b2.ROOT, "judge_audit/" + entry["key"] + ".json")
        row = read(b2.ROOT, slot+"-fidelity.json")
        key, _, replayed = selected[slot]
        check(entry["stage"] == "fidelity" and audit["returncode"] == 0
              and audit["channel"]+"/"+audit["model"] == b2.MODEL
              and row == summary["rows"][slot] and row["validators"] == replayed["decisions"]
              and row["gate"] in ("fidelity", "fidelity_uncertain", "passed"))
        if archived_error:
            check(stamp["rubric"] == "independent-x2-v4" and row["gate"] == "fidelity")
            archived_error(row)
        links.append(dict(parent=key[:20], gate=row["gate"], id=entry["key"][:20]))

    screen = read(b3.ROOT, "summary.json")
    check(screen["judge_calls"] == 0 and screen["writer_requests"] == len(cases)
          and screen["writer"] == b1.MODEL and screen["temperature"] == .9
          and not screen["held_out"] and not screen["promotion_allowed"])
    archived = read(b3.ROOT, "snapshot.json")
    rebuilt = b3.snapshot(requests, cases)
    # Compare the pinned historical transport and policy, not their live successors.
    # All B3 input-producing modules, reconstructed prompts and offsets must still match.
    for module, original in {
        "writer_providers.py": "896c4ed061b50c813d86be0610ad9c3fad049225e740e3eaf0ec13d7ef4b1ae5",
        "edit_policy.py": "2eaeac36902a11110a400e2f15639cbc2791bb84015c86340955fb5199e255fc",
    }.items():
        check(archived["code"].pop(module) == original)
        rebuilt["code"].pop(module)
    check(archived == rebuilt)
    replies = {k: b3.unpack(response(b3.ROOT, k, c[1]), len(c[4])) for k, c in cases.items()}
    copies = read(b3.ROOT, "copy-audit.json")
    check(copies == report.copy_audit(cases, replies) and len(copies) == 18)
    measures = read(b3.ROOT, "measurements.json")
    outcomes = []
    for key, (name, arm, _, _, targets, _) in cases.items():
        row = read(b3.ROOT, f"measurements/{name}-{arm}.json")
        check(row == measures[arm][name] and row["key"] == key)
        matches = [c for c in copies if (c["scene"], c["arm"]) == (name, arm)]
        for target, result, copy, part in zip(targets, row["checks"], matches, replies[key], strict=True):
            if span_check:
                span_check(cases[key][2], target, part)
            check([result["start"], result["end"]] == list(target) == copy["original"])
            outcomes.append(dict(parent=key[:20], arm=arm, index=copy["index"], flags=flags(result),
                                 exact=copy["exact"], extra_words=copy["extra_words"]))
    counts = dict(writer_responses=len(bindings)+len(cases), replays=len(trials), judgments=len(links),
                  fidelity_rejected=sum(x["gate"] == "fidelity" for x in links),
                  spans=len(outcomes), exact=sum(c["exact"] for c in outcomes),
                  copied_neighbors=sum(not c["exact"] for c in outcomes),
                  missing_close=sum("missing_close" in x["flags"] for x in bindings.values()))
    return dict(counts=counts, responses=list(bindings.values()), judgments=links, spans=outcomes,
                archive=INDEX, source_ids={k[:20]: k for k in (*bindings, *cases)})
