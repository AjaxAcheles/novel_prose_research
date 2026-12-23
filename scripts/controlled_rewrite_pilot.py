"""Run a frozen 36-cell comparison. Raw traces stay in the private directory."""
import argparse
import time
import random
import tempfile
from pathlib import Path

from harness2.benchmarks.novel_prose import NovelProseAdapter
from scripts import writer_providers as providers
from scripts.prose_common import RUNS, read_json, write_json, words
from scripts.reconstruction_pilot import private_directory
from sandbox.rewrite_tools import beat_span, reconstruction_request
from scripts.local_rewriter import model_digests


def valid_panel(group):
    return (len(group) == len({r["task"] for r in group}) == 6
            and all(r.get("status") == "generated" and r.get("gate") in
                    ("passed", "unchanged", "fidelity", "fidelity_uncertain") for r in group))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private", required=True, type=Path)
    parser.add_argument("--external", default="nvidia/moonshotai/kimi-k3.1-pro")
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--external-only", action="store_true", help="Generate only the external writer cells and reuse existing local checkpoints")
    parser.add_argument("--judge", help="Verified external judge route (distinct from writers)")
    parser.add_argument("--codex-fallback", action="store_true", help="Use cached subscription judge without quota waits")
    parser.add_argument("--prior-pairs", type=Path, help="Owner-only prior pair manifest for independent judge checking")
    args = parser.parse_args()
    original = read_json(RUNS / "reconstruction-pilots/651b3b00cb16478a/manifest.json")
    adapter = NovelProseAdapter(benchmark_version="challenge-v2")
    if args.judge and args.judge != adapter.judge_model:
        raise ValueError("Only the independent configured Codex judge is allowed")
    cases = []
    for task in original["tasks"]:
        scene = adapter.scene(task)
        if not task.startswith("dev/") or providers.fingerprint(scene) != original["scene_hashes"][task]:
            raise ValueError("Frozen comparison input changed")
        data = adapter.inputs(task)
        draft = data["ai_draft"]
        for scope in ("beat", "scene"):
            start, end = beat_span(draft) if scope == "beat" else (0, len(draft))
            prompt, target_words = reconstruction_request(draft, [start, end], data["context_before"],
                                                         data["context_after"], data["metadata"])
            for model in (original["small"], original["large"], args.external):
                cases.append(dict(task=task, scope=scope, model=model, span=[start, end],
                                  target_words=target_words, prompt=prompt))
    public = RUNS / "reconstruction-pilots" / ("controlled-" + providers.fingerprint(cases)[:16])
    private = private_directory(args.private)
    private = private_directory(private / public.name)
    write_json(private / "cases.json", cases)
    rows = []
    budget_path = private / "judge-budget.json"

    selected_judge = args.judge

    class Judge:
        def __init__(self, purpose, limit):
            self.purpose = purpose
            self.limit = limit

        def call(self, prompt, context, label):
            from types import SimpleNamespace
            key = providers.fingerprint([selected_judge, self.purpose, label, prompt])
            cache = private / ("judge-" + key + ".json")
            if cache.exists():
                return SimpleNamespace(text=read_json(cache)["answer"])
            if not selected_judge.startswith("codex_cli/"):
                providers.route_for(selected_judge, self.purpose, providers.fingerprint(["", prompt]))
            budget = read_json(budget_path) if budget_path.exists() else {}
            count = budget.get(self.purpose, 0)
            if count >= self.limit or time.monotonic() - start_time >= 14400:
                raise providers.RouteBlocked("Judge budget exhausted")
            budget[self.purpose] = count + 1
            write_json(budget_path, budget)
            if selected_judge.startswith("codex_cli/"):
                from scripts.candidate_isolation import codex_isolated
                with tempfile.TemporaryDirectory(prefix="pilot-judge-") as folder:
                    answer = codex_isolated(selected_judge, prompt, candidate=Path(folder), sources={},
                                           audit=private / ("audit-" + key + ".json"), edit=False,
                                           timeout=90, retry_quota=False)
            else:
                answer = providers.external_complete(selected_judge, prompt, purpose=self.purpose, target_words=1500)
            write_json(cache, {"answer": answer})
            return SimpleNamespace(text=answer)

    if args.judge in {case["model"] for case in cases}:
        raise ValueError("Judge must be independent of writers")
    start_time = time.monotonic()
    judge_check = {"status": "unavailable", "reason": "No verified prior-pair calibration"}
    if args.judge and args.prior_pairs:
        from scripts.evaluate_prose import _check_fidelity, pairwise, preferences
        prior = read_json(args.prior_pairs)
        # The prior manifest must reference only development records and exclude official reader calibration.
        if len(prior) == 6 and all(p["task"].startswith("dev/") and p["source"] == "pilot" for p in prior):
            fingerprints = {providers.fingerprint([p["draft"], p["rewrite"]]) for p in prior}
            if len(fingerprints) == 6:
                fidelity_matches = 0
                caught_errors = 0
                confirmed_errors = 0
                directions = []
                craft_matches = 0
                try:
                    check_judge = Judge("pilot-judge", 138)
                    fixtures = [
                        ("Lee closed the gate.", "Lee shut the gate.", ["Lee closes the gate."], False),
                        ("Lee waited.", "Lee stood waiting.", ["Lee waits.", "Pat arrived."], False),
                        ("Lee held Pat's wrist.", "Pat held Lee's wrist.", ["Lee holds Pat's wrist."], True),
                        ('Lee said, "Stay." Pat nodded.', 'Pat said, "Stay." Lee nodded.',
                         ["Lee tells Pat to stay.", "Pat nods."], True),
                    ]
                    passed_fixtures = 0
                    for index, (draft, rewrite, outline, expected_error) in enumerate(fixtures):
                        synthetic = {"ai_draft": draft, "outline": outline, "context_before": "", "context_after": ""}
                        _, issues, _, _ = _check_fidelity(synthetic, rewrite, check_judge, f"fixture-{index}")
                        passed_fixtures += bool(issues) == expected_error
                    for i, pair in enumerate(prior):
                        scene = adapter.scene(pair["task"]) | {"ai_draft": pair["draft"]}
                        _, issues, _, _ = _check_fidelity(scene, pair["rewrite"], check_judge, f"prior-{i}")
                        matched = bool(issues) == bool(pair["fidelity_errors"])
                        fidelity_matches += matched
                        confirmed_errors += bool(pair["fidelity_errors"])
                        caught_errors += bool(pair["fidelity_errors"]) and matched
                        if pair.get("craft_delta") is not None:
                            expected = (pair["craft_delta"] > 0) - (pair["craft_delta"] < 0)
                            comparison = pairwise(scene, pair["rewrite"], pair["draft"], check_judge,
                                f"prior-craft-{i}", rng=random.Random(i), calibration=preferences(), always_swap=True)
                            delta = comparison["delta"]
                            direction = (delta > 0) - (delta < 0)
                            directions.append(expected)
                            craft_matches += expected == direction
                    passed = (passed_fixtures == 4 and fidelity_matches >= 5 and confirmed_errors == caught_errors == 2
                              and len(directions) == 4 and set(directions) == {-1, 0, 1} and craft_matches >= 3)
                    judge_check = {"status": "prior-pair-pass" if passed else "failed",
                                   "fidelity_matches": fidelity_matches, "craft_matches": craft_matches,
                                   "confirmed_errors_caught": caught_errors, "fixtures_passed": passed_fixtures}
                except (RuntimeError, ValueError, KeyError):
                    judge_check = {"status": "inconclusive", "reason": "Prior-pair checks incomplete"}
        write_json(public / "judge-check.json", judge_check)
    if args.codex_fallback and judge_check["status"] != "prior-pair-pass":
        selected_judge = adapter.judge_model
        judge_check["fallback"] = selected_judge
    order = sorted(range(len(cases)), key=lambda index: cases[index]["model"])
    blocked_route = None
    for index in order:
        case = cases[index]
        row = {k: v for k, v in case.items() if k != "prompt"}
        row["tier"] = adapter.scene(case["task"])["quality_tier"]
        row["prompt_sha256"] = providers.fingerprint(case["prompt"])
        if not case["model"].startswith("ollama/"):
            try:
                providers.route_for(case["model"], "pilot", providers.fingerprint(["", case["prompt"]]))
            except providers.RouteBlocked as exc:
                row.update(status="blocked", reason=str(exc))
        if blocked_route and not case["model"].startswith("ollama/"):
            row.update(status="blocked", reason=blocked_route)
        row.setdefault("status", "unjudged")
        path = private / f"{index:02d}.json"
        if path.exists():
            saved = read_json(path)
            if saved["case_hash"] != providers.fingerprint(case):
                raise ValueError("Checkpoint mismatch")
            row.update(status=saved["status"])
            if saved.get("reason"):
                row["reason"] = saved["reason"]
            transport_path = private / f"{index:02d}-transport.json"
            if transport_path.exists():
                transport = read_json(transport_path)
                row["transport_failure"] = transport.get("failure_kind")
                if row["status"] == "pending" and transport.get("failure_kind") not in (None, "provider_error"):
                    row["status"] = "failed"
                elif row["status"] == "pending" and transport.get("failure_kind") == "provider_error":
                    row["reason"] = "Provider error with uncertain completion"
        elif args.generate and row["status"] != "blocked" and (not args.external_only or not case["model"].startswith("ollama/")) and time.monotonic() - start_time < 14400:
            model = case["model"]
            try:
                digest = model_digests(model)[model] if model.startswith("ollama/") else None
                if digest and digest != original["model_digests"][model]:
                    raise ValueError("Local writer digest changed")
                record = {"case_hash": providers.fingerprint(case), "status": "pending"}
                write_json(path, record)
                response = providers.complete(model, case["prompt"], purpose="pilot",
                    target_words=case["target_words"], audit=private / f"{index:02d}-transport.json",
                    response_format="plain", num_predict=None, model_digest=digest, timeout=180)
                record.update(status="generated", response=response)
                write_json(path, record)
                row["status"] = "generated"
            except (RuntimeError, ValueError) as exc:
                row.update(status="failed", reason=str(exc) if isinstance(exc, providers.RouteBlocked) else type(exc).__name__)
                if isinstance(exc, providers.RouteBlocked) and path.exists() and ("HTTP " in str(exc) or "Incomplete writer response" in str(exc)):
                    record = read_json(path)
                    record.update(status="failed", reason=str(exc))
                    write_json(path, record)
                if isinstance(exc, providers.RouteBlocked) and any(code in str(exc) for code in ("HTTP 401", "HTTP 402", "HTTP 403", "HTTP 404", "HTTP 429", "nonzero cost")):
                    blocked_route = str(exc)
                if path.exists():
                    prior_record = read_json(path)
                    # A timeout can leave a request in flight. Preserve its pending state.
                    if (private / f"{index:02d}-transport.json").exists():
                        transport = read_json(private / f"{index:02d}-transport.json")
                        if transport.get("failure_kind") not in (None, "provider_error"):
                            prior_record.update(status="failed", reason=transport["failure_kind"])
                            write_json(path, prior_record)
        if path.exists() and row["status"] == "generated":
            from scripts.evolution import _edit_ratio
            scene = adapter.scene(case["task"])
            draft = scene["ai_draft"]
            left, right = case["span"]
            response = read_json(path)["response"]
            rewritten = draft[:left] + response + draft[right:]
            ratio = len(words(rewritten)) / max(1, len(words(draft)))
            row.update(edit_ratio=_edit_ratio(draft, rewritten), length_ratio=ratio,
                       tier=scene["quality_tier"])
            result = {"rewritten_text": rewritten, "llm_calls": 1, "local_cpu_seconds": 0}
            if not .75 <= ratio <= 1.30 or len(words(rewritten)) > 2500:
                row["gate"] = "constraints"
            elif row["edit_ratio"] == 0:
                row.update(gate="unchanged", quality_delta=0)
            elif selected_judge:
                from scripts.evaluate_prose import evaluate, preferences
                judge = Judge("pilot-judge", 138)
                try:
                    verdict = evaluate(scene, result, draft, judge, label=str(index), seed=case["task"],
                                       calibration=preferences(), include_gold=False)
                    row.update(gate=verdict["gate"], quality_delta=verdict.get("quality_delta"),
                               material_win=verdict.get("comparisons", {}).get("draft", {}).get("material_win", False),
                               craft_losses=verdict.get("comparisons", {}).get("draft", {}).get("losses", []))
                    write_json(private / f"{index:02d}-verdict.json", verdict)
                except (RuntimeError, ValueError):
                    row["gate"] = "unjudged"
            else:
                row["gate"] = "unjudged"
        rows.append(row)
        write_json(public / "summary.json", rows)
    if selected_judge:
        from scripts.evaluate_prose import pairwise, preferences
        sampled = set()
        for index, row in zip(order, rows, strict=True):
            case = cases[index]
            group = (case["model"], case["scope"])
            if group in sampled or row.get("tier") == "strong" or row.get("gate") not in ("fidelity", "fidelity_uncertain"):
                continue
            sampled.add(group)
            scene = adapter.scene(case["task"])
            draft = scene["ai_draft"]
            left, right = case["span"]
            response = read_json(private / f"{index:02d}.json")["response"]
            try:
                diagnostic = pairwise(scene, draft[:left] + response + draft[right:], draft,
                    Judge("pilot-diagnostic", 12), str(index), rng=random.Random(case["task"]),
                    calibration=preferences(), always_swap=True)
                write_json(private / f"{index:02d}-diagnostic.json", diagnostic)
                row["diagnostic_status"] = "complete"
            except (RuntimeError, ValueError):
                row["diagnostic_status"] = "unjudged"
        write_json(public / "summary.json", rows)
    from scripts.diversity import audit_corpus
    audits = {}
    for model in dict.fromkeys(case["model"] for case in cases):
        for scope in ("beat", "scene"):
            audited = []
            for index, row in zip(order, rows, strict=True):
                if row["model"] != model or row["scope"] != scope or row.get("status") != "generated" or row.get("gate") == "constraints":
                    continue
                case = cases[index]
                scene = adapter.scene(case["task"])
                left, right = case["span"]
                draft = scene["ai_draft"]
                response = read_json(private / f"{index:02d}.json")["response"]
                audited.append({"scene_id": case["task"], "book_id": scene["metadata"]["book_id"],
                                "quality_tier": scene["quality_tier"], "draft": draft,
                                "rewrite": draft[:left] + response + draft[right:]})
            audits[f"{model}:{scope}"] = audit_corpus(audited)
    write_json(public / "diversity-smoke.json", audits)
    write_json(public / "judge-check.json", judge_check)
    eligible = []
    from scripts.prose_calibration import promotion_allowed
    from scripts.evaluate_prose import preferences
    from scripts.run_prose import evaluation_identity
    trusted = (selected_judge == adapter.judge_model and
               promotion_allowed(selected_judge, preferences(), identity=evaluation_identity(adapter)))
    for scope in ("beat", "scene"):
        by_model = {}
        for model in dict.fromkeys(c["model"] for c in cases):
            group = [r for r in rows if r["model"] == model and r["scope"] == scope]
            weak = [r for r in group if r["tier"] != "strong"]
            control = [r for r in group if r["tier"] == "strong"]
            valid_control = (len(control) == 1 and
                             (control[0].get("gate") == "unchanged" or
                              control[0].get("gate") == "passed" and control[0].get("quality_delta", -1) >= 0 and not control[0].get("craft_losses")))
            complete = valid_panel(group)
            by_model[model] = {"material_wins": sum(bool(r.get("material_win")) for r in weak),
                               "control_passed": valid_control, "complete": complete,
                               "diversity_passed": audits[f"{model}:{scope}"]["passed"]}
        external = by_model[args.external]
        locals_ = [by_model[original[k]] for k in ("small", "large")]
        if (trusted and external["complete"] and external["control_passed"] and external["diversity_passed"]
                and external["material_wins"] >= 2 and all(local["complete"] for local in locals_)
                and all(external["material_wins"] > local["material_wins"] for local in locals_)):
            eligible.append({"model": args.external, "scope": scope, "judge_verified": True,
                             "control_passed": True, "complete": True,
                             "material_wins": external["material_wins"],
                             "local_wins": [local["material_wins"] for local in locals_]})
    write_json(public / "writer-decision.json", {"eligible": eligible, "judge_check": judge_check})
    lines = ["# Controlled writer pilot", "", "36 frozen assignments. External route clearance is required before dispatch.", "",
             "| Writer | Scope | Generated | Blocked | Failed | Pending | Unjudged |", "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for model in dict.fromkeys(case["model"] for case in cases):
        for scope in ("beat", "scene"):
            group = [r for r in rows if r["model"] == model and r["scope"] == scope]
            lines.append("| " + model + " | " + scope + " | " + " | ".join(str(sum(r["status"] == status for r in group)) for status in ("generated", "blocked", "failed", "pending", "unjudged")) + " |")
    lines += ["", "Pending requests are uncertain and must be reconciled before retrying. An unjudged assignment has not generated a comparison.", "Absent matched and calibrated judgments prevent a writer replacement decision.",
              "At six scenes per configuration, diversity is a smoke check only."]
    (public / "REPORT.md").write_text("\n".join(lines) + "\n")
    print(public)
    print({status: sum(r["status"] == status for r in rows) for status in sorted({r["status"] for r in rows})})


if __name__ == "__main__":
    main()
