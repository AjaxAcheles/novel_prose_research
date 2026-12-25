"""Reconcile B1 checkpoints offline. Never change the protocol or the retained text."""
from collections import Counter
import math
import re
from scripts import connected_passage_trial as b1
from scripts.connected_passage_trial import ROOT, ARMS, CAP, MODEL, craft, read_json, require, write_json, write_atomic


def diagnostic_text(answer):
    """A sole unclosed opener can identify the returned body for diagnostics only."""
    valid = craft.unpack(answer)
    if valid is not None:
        return "complete", valid
    m = re.fullmatch(r"\s*\[P1\]([^\[\]]+)", answer)
    if m and m[1].strip():
        return "missing_close", m[1].strip().replace("\r\n", "\n")
    return "unparsed", None


def capital_mismatch(source, output):
    """Count mismatches at sentence openings without exporting any words."""
    existing = set(re.findall(r"\b[\w’'-]+\b", source.casefold()))
    missing = [m for m in re.finditer(r"\b[A-Z][a-z]+(?:['’]s)?\b", output)
               if m.start() > 0 and m[0].casefold() not in existing]
    starts = [m for m in missing if output[:m.start()].rstrip().endswith((".", "!", "?"))]
    return {"unmatched":len(missing), "sentence_initial":len(starts)}


def check_score(shadow):
    if shadow["status"] == "ok":
        require(all(0 <= shadow[k] <= 10 for k in ("draft_score","candidate_score"))
                and math.isclose(shadow["candidate_score"] - shadow["draft_score"], shadow["delta"]),
                "Invalid WQRM measurement")


def reconcile():
    folder = ROOT/"round-000001"
    summary = read_json(folder/"summary.json")
    snapshot = read_json(folder/"snapshot.json")
    rows = read_json(ROOT/"measurements.json")
    adapter = b1.NovelProseAdapter(benchmark_version="challenge-v2")
    tasks, _ = b1.panel(adapter)
    spans, expected = b1.manifest(adapter, tasks)
    require(spans == read_json(folder/"spans.json") and sorted(expected) == snapshot["approved"]
            and snapshot["runner"] == b1.digest(b1.Path(b1.__file__).read_text()), "Input drift")
    require(all({p.stem for p in (ROOT/d).glob("*.json")} == set(expected)
                for d in ("responses","writer-audit")), "Dispatch mismatch")
    require(len(expected) == CAP == summary["writer_requests"] and summary["judge_calls"] == 0
            and not (folder/"judge_audit").exists() and not (ROOT/"ratings").exists()
            and not summary["promotion_allowed"] and not summary["control_regressions"], "Unexpected authority")
    for arm in ARMS:
        require(b1.aggregate(list(rows[arm].values())) == summary["arms"][arm], "Aggregate mismatch")
        tree = folder/arm/"candidate"
        require(snapshot["arms"][arm] == b1.specialists._fingerprint(b1.evolution.tree_files(tree)),
                "Candidate changed")
    for key,(task,arm,prompt,_,(a,b)) in expected.items():
        name = f"W{tasks.index(task)+1}"
        row = rows[arm][name]
        response = read_json(ROOT/"responses"/(key+".json"))
        audit = read_json(ROOT/"writer-audit"/(key+".json"))
        route, answer = response["route"], response["response"]
        require(route["zero_cost"] is True and route["approved_payloads"] == [key]
                and route["purposes"] == ["phase3-dev"] and route["terms"] == b1.providers.FREE_PAGE
                and audit["model"] == MODEL.split("/",1)[1] and audit["temperature"] == .9
                and audit["finish_reason"] == "stop" and audit["matched_model"] and audit["characters"] == len(answer),
                "Writer evidence mismatch")
        result = read_json(folder/arm/"rollouts"/task/"result.json")
        trace, = result["attribution"]["calls"]
        require(trace["response_sha256"] == b1.digest(answer) == response["digest"]
                and trace["prompt_sha256"] == b1.digest("\0"+prompt) and trace["source_span"] == [a,b],
                "Writer call trace mismatch")
        draft = adapter.scene(task)["ai_draft"]
        original = draft[a:b]
        # Recompute the exact strict decisions and both normalized edit ratios.
        recorded = [row[s][level+"_shadow"] for s in ("raw","retained") if row[s]
                    for level in ("scene","passage")]
        replay = b1.measure(draft,arm,result,answer,lambda *args: recorded.pop(0))
        require(replay == row and not recorded,"Selection mismatch")
        protocol, body = diagnostic_text(answer)
        row["protocol"] = protocol
        if protocol == "missing_close":
            # No second writer call. Never submit this string to candidate selection.
            full = draft[:a]+body+draft[b:]
            row["raw"] = dict(scene_edit=b1.evolution._edit_ratio(draft,full),
                              passage_edit=b1.evolution._edit_ratio(original,body),
                              scene_shadow=b1.SHADOW.score(draft,full),
                              passage_shadow=b1.SHADOW.score(original,body),
                              words=len(craft.WORD.findall(body)), paragraphs=body.count("\n\n")+1,
                              paragraph_count_preserved=body.count("\n\n")==original.count("\n\n"),
                              sha256=b1.digest(body))
            row["additional_guard_if_tagged"] = b1.veto(original,body)
        if body:
            rejection = row.get("additional_guard_if_tagged", row["reason"])
            if rejection in ("added_capitalized_token","lost_capitalized_token"):
                pair = (original,body) if rejection=="added_capitalized_token" else (body,original)
                row["capital_mismatch"] = capital_mismatch(*pair)
        for stage in ("raw","retained"):
            if row[stage]:
                for level in ("scene","passage"):
                    check_score(row[stage][level+"_shadow"])
    counts = {arm:b1.aggregate(list(group.values())) for arm,group in rows.items()}
    return summary, spans, rows, counts


def pct(x):
    return "—" if x is None else f"{x:.2%}"


def delta(x):
    return "—" if x is None else f"{x:+.3f}"


def main():
    summary, spans, rows, totals = reconcile()
    require(summary["b2_eligible"] == any(t["retained"]["substantial"] >= 2 for t in totals.values()),
            "Screen gate mismatch")
    write_json(ROOT/"diagnostics.json",dict(summary=totals, rows=rows, strict=summary["arms"]))
    lines = ["# Phase B1 connected-passage screen", "",
             "**Paused before judging.** " + ("The edit threshold was reached." if summary["b2_eligible"]
                 else "Neither prompt retained edits of at least 3% on two weak scenes."), "",
             f"Five matched development passages. One free {MODEL} request per passage and prompt at temperature 0.9. "
             "One worker, ten completed writes, zero judge calls. The hidden control ran locally with a zero-call "
             "budget under both arms. Both outputs were identical to the input. No held-out evaluation or promotion.", "",
             "## Averages across five weak scenes", "",
             "| Arm | Stage | Available | Mean passage edit | Mean scene edit | Scenes ≥3% | Passage WQRM Δ | Scene WQRM Δ |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for arm in ARMS:
        for title,s in [("Raw including diagnostics",totals[arm]["raw"]),
                        ("Raw with complete tags",summary["arms"][arm]["raw"]),
                        ("Retained",totals[arm]["retained"])]:
            lines.append(f"| {arm} | {title} | {s['n']}/5 | {pct(s['passage_edit'])} | {pct(s['scene_edit'])} | "
                         f"{s['substantial']} | {delta(s['passage_delta'])} | {delta(s['scene_delta'])} |")
    lines += ["","## Per-passage evidence","",
              "| ID | Source words | Arm | Output words | Paragraphs in → out | Passage edit | Scene edit | Retained scene edit | Raw scene WQRM Δ | Retained scene WQRM Δ | First outcome |",
              "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for k,v in spans.items():
        for arm in ARMS:
            row=rows[arm][k]
            raw,kept=row["raw"] or {},row["retained"]
            why=row["reason"] if row["protocol"]=="complete" else row["protocol"]
            lines.append(f"| {k} | {v['words']} | {arm} | {raw.get('words','—')} | {v['paragraphs']} → "
                         f"{raw.get('paragraphs','—')} | {pct(raw.get('passage_edit'))} | {pct(raw.get('scene_edit'))} | "
                         f"{pct(kept['scene_edit'])} | {delta(raw.get('scene_shadow',{}).get('delta'))} | "
                         f"{delta(kept['scene_shadow'].get('delta'))} | {why.replace('_',' ')} |")
    all_rows = [row for group in rows.values() for row in group.values()]
    guards = Counter(row.get("additional_guard_if_tagged",row["reason"]) or "no anchor veto"
                     for row in all_rows)
    caps = [r["capital_mismatch"] for r in all_rows if "capital_mismatch" in r]
    initial = sum(x["sentence_initial"]==x["unmatched"]>0 for x in caps)
    lines += ["","## What blocked the changes","",
              f"{sum(r['protocol']=='missing_close' for r in all_rows)} responses had only the opening tag. "
              "The following check applies the frozen mechanical rules to the identifiable bodies offline. "
              "It does not change the original decisions or establish fidelity.", ""]
    lines += [f"- {reason.replace('_',' ')} ({n})" for reason,n in guards.items()]
    lines += ["",f"In {initial} of the {len(caps)} capitalization failures, every unmatched capitalized token "
              "occurred at a sentence opening. This is a possible source of false positives. A sentence can also "
              "begin with a real name, so review the proposed changes before relaxing any protection.",
              "","## Interpretation","",
              "The original panel was reused. Both prompts got the same whole paragraphs, selected closest to 200 words "
              "among quote-free passages that passed unchanged. W3 moved from 207 to 208 words during rehearsal because "
              "a capitalized contraction failed the frozen check against itself. The arm order alternated by scene.", "",
              "The strict parser requires both P1 tags. For raw diagnostics alone, a single opening tag with an unambiguous "
              "body permits measuring the returned prose when the closing tag is absent. No tag was added to an evaluated "
              "response. Unparsed bodies are missing, never imputed as zero. Rejected edits leave the original intact.", "",
              "Edits use normalized character differences at the passage and whole-scene levels. WQRM deltas compare each "
              "version against its own source. All scores are offline CPU observations. No WQRM threshold affected retention. "
              "These measurements establish neither fidelity nor literary wins.", "",
              "See [diagnostics](diagnostics.json), [strict results](round-000001/summary.json) and [frozen offsets](round-000001/spans.json)."]
    write_atomic(ROOT/"REPORT.md", "\n".join(lines)+"\n")
    print("\n".join(lines[:27]))


if __name__ == "__main__":
    main()
