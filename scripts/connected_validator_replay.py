"""Offline B1.5 validator ablations. No writer, judge, reflection or promotion."""
import hashlib
import re
from pathlib import Path
from statistics import mean

from sandbox import edit_policy
from scripts import b15_linguistics as ling
from scripts import connected_passage_trial as b1, connected_passage_report as archive
from scripts.connected_passage_trial import ARMS, ROOT, RUNS, read_json, require, write_atomic, write_json

FROZEN = "6cf797da2d13db709227609195243bf35eb13cccabae908f853aacfe1fdfad44"
VARIANTS = ("strict", "T", "T+C", "T+F", "T+C+F")
META = re.compile(r"(?im)^\s*(?:#|>|[-*]\s|(?:note|analysis|rewrite|rewritten passage|"
                  r"output|explanation|word count|end of passage)\s*[:\-]|here(?: is|'s) (?:the|my) rewrite)"
                  r"|\x60{3}|</?\w+[^>]*>")


def recover(reply, finish):
    protocol, body = archive.diagnostic_text(reply)
    if finish != "stop" or not body:
        return None
    if protocol == "missing_close":
        if META.search(body) or not re.search(r"""[.!?]["'’”)]*$""", body):
            return None
    return body


def selector(draft, start, end, body):
    if body == draft[start:end]:
        return "exact_echo"
    edit = dict(start=start, end=end, text=body, source_id=edit_policy.source_id(draft,start,end),
                weakness=.8, gain=.8, risk=.1, origin="writer", call_index=1)
    out = edit_policy.select_edits(draft, [edit])
    if out["applied"]:
        require(out["rewritten_text"] == draft[:start]+body+draft[end:], "Splice mismatch")
        return None
    require(out["rewritten_text"] == draft, "Unexpected fallback")
    return next(iter(out["edit_stats"]["rejected"]))


def decisions(draft, l, h, reply, finish, docs):
    before = draft[l:h]
    protocol, body = archive.diagnostic_text(reply)
    if recover(reply, finish) is None:
        return {v:"protocol" for v in VARIANTS}, {"protocol":protocol}
    old = b1.veto(before, body)
    src, names = ling.capital_forms(before, docs[before])
    dst, revised = ling.capital_forms(body, docs[body])
    ordinary = b1.veto(src, dst)
    case = ordinary or ("name_sequence" if names != revised else None)
    flags = ling.factual_flags(docs[before], docs[body])
    extra = ("fact_" + flags[0]) if flags else None
    selection = selector(draft, l, h, body)
    keep = selection or "accepted"
    outcomes = {
        "strict": "protocol" if protocol != "complete" else old or keep,
        "T": old or keep,
        "T+C": case or keep,
        "T+F": old or extra or keep,
        "T+C+F": case or extra or keep,
    }
    return outcomes, dict(protocol=protocol, legacy=old, normalized=ordinary,
                          names_changed=names != revised, factual_flags=flags, selector=selection,
                          lexical_flags=edit_policy._semantic_flags(before,body))


def metrics(draft, l, h, text, stored):
    result, drift = {}, []
    require(b1.digest(text) == stored["sha256"], "Body changed")
    for level, source, proposed in [("passage",draft[l:h],text), ("scene",draft,draft[:l]+text+draft[h:])]:
        edit = b1.evolution._edit_ratio(source, proposed)
        score = b1.SHADOW.score(source, proposed)
        prior = stored[level+"_shadow"]
        require(score["status"] == prior["status"] == "ok", "WQRM unavailable")
        archive.check_score(score)
        require(edit == stored[level+"_edit"], "Edit metric mismatch")
        for k in ("draft_score", "candidate_score", "delta"):
            drift.append(abs(score[k]-prior[k]))
            result[level+"_"+k] = score[k]
        result[level+"_edit"] = edit
    return result, max(drift)


def aggregate(rows):
    def stats(group, variant):
        metrics = [r["raw"] if variant == "raw" or r["decisions"][variant] == "accepted"
                   else r["unchanged"] for r in group]
        return dict(n=len(metrics), changed=sum(m["scene_edit"] > 0 for m in metrics),
                    substantial=sum(m["scene_edit"] >= .03 for m in metrics),
                    **{k:mean(m[k] for m in metrics) for k in (
                        "scene_edit","passage_edit","scene_delta","passage_delta")})
    return {v:{a:stats([r for r in rows if a == "both" or r["arm"] == a], v)
               for a in (*ARMS, "both")} for v in ("raw", *VARIANTS)}


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replay():
    require(checksum(ROOT/"diagnostics.json") == FROZEN, "Frozen diagnostics changed")
    stored = read_json(ROOT/"diagnostics.json")["rows"]
    _, _, checked, _ = archive.reconcile()
    adapter = b1.NovelProseAdapter(benchmark_version="challenge-v2")
    tasks, _ = b1.panel(adapter)
    _, bindings = b1.manifest(adapter, tasks)
    require(checksum(Path(edit_policy.__file__)) == checksum(
        ROOT/"round-000001"/ARMS[0]/"candidate/edit_policy.py"), "Selection policy drift")
    inputs, texts = [], []
    for key,(task,arm,_,_,(l,h)) in bindings.items():
        draft = adapter.scene(task)["ai_draft"]
        reply = read_json(ROOT/"responses"/(key+".json"))["response"]
        finish = read_json(ROOT/"writer-audit"/(key+".json"))["finish_reason"]
        name = f"W{tasks.index(task)+1}"
        body = archive.diagnostic_text(reply)[1]
        require(body is not None and b1.digest(body) == checked[arm][name]["raw"]["sha256"],
                "Saved reply no longer matches diagnostic")
        inputs.append((name,arm,draft,l,h,reply,finish,body))
        texts.extend((draft[l:h],body))
    docs = ling.parse(texts)
    rows, drift = [], []
    for name,arm,draft,l,h,reply,finish,body in inputs:
        original = stored[arm][name]
        reasons,checks = decisions(draft,l,h,reply,finish,docs)
        require(reasons["strict"] == original["reason"] == checked[arm][name]["reason"]
                and original["reason"] != "accepted", "Strict baseline mismatch")
        raw, d1 = metrics(draft,l,h,body,original["raw"])
        unchanged, d2 = metrics(draft,l,h,draft[l:h],original["retained"])
        drift.extend([d1,d2])
        rows.append(dict(id=name, arm=arm, reply_sha256=b1.digest(reply), decisions=reasons,
                         checks=checks, raw=raw, unchanged=unchanged,
                         paragraphs_preserved=original["raw"]["paragraph_count_preserved"]))
    require(len(rows) == 10 and checksum(ROOT/"diagnostics.json") == FROZEN, "Archive drift")
    files = [Path(p.__file__) for p in (b1, archive, ling, edit_policy, b1.craft)] + [Path(__file__)]
    return dict(source=ROOT.name, diagnostics_sha256=FROZEN, mechanics_sha256=b1.MECHANICS,
                scripts={p.name:checksum(p) for p in files}, parser=ling.FILES,
                writer_calls=0, judge_calls=0, max_score_drift=max(drift), rows=rows,
                averages=aggregate(rows))


def report(data):
    lines = ["# B1.5 offline validation replay", "",
             "Ten saved weak development responses from " + data["source"] + ". "
             "Five matched scenes per arm. No generation, judging, control rerun or promotion. "
             "WQRM is a local diagnostic only. Maximum absolute drift against archived scores "
             f"and deltas was {data['max_score_drift']:.8g}.", "",
             "Strict reproduces the original decisions. T additionally accepts a single unclosed "
             "P1 block after a verified normal stop, terminal punctuation and format checks. "
             "C lowercases ordinary sentence openings for validation only and checks the sequence "
             "of detected proper names and acronyms. F adds dependency and lexical checks for "
             "negation, uncertainty, counts, temporal links, roles and tense. "
             "Every variant uses the original scene selector. No text was repaired or regenerated.", "",
             "## Means including unchanged scenes", "",
             "| Variant | Arm | Changed | ≥3% | Passage edit | Scene edit | Passage WQRM Δ | Scene WQRM Δ |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for variant, groups in data["averages"].items():
        for arm,m in groups.items():
            lines.append(f"| {variant} | {arm} | {m['changed']}/{m['n']} | {m['substantial']} | "
                         f"{m['passage_edit']:.2%} | {m['scene_edit']:.2%} | {m['passage_delta']:+.4f} | "
                         f"{m['scene_delta']:+.4f} |")
    lines.extend(["", "## First rejection or acceptance by response", "",
                  "| ID | Arm | Raw passage edit | Raw scene edit | Passage Δ | Scene Δ | "
                  + " | ".join(VARIANTS) + " |", "|"+"---|"*(6+len(VARIANTS))])
    for row in data["rows"]:
        r = row["raw"]
        lines.append(f"| {row['id']} | {row['arm']} | {r['passage_edit']:.2%} | {r['scene_edit']:.2%} | "
                     f"{r['passage_delta']:+.4f} | {r['scene_delta']:+.4f} | "
                     + " | ".join(row["decisions"].values()) + " |")
    lines.extend(["", "An accepted row retains its entire raw edit and deltas. A rejection keeps the "
                  "original scene with zero edit and zero delta. Raw includes formatting-only changes.",
                  "", "## Independent factual flags", "",
                  "Computed on every body, including early rejections. Flags may overlap and are "
                  "heuristic. Synonyms, contractions and parser errors can trigger them. "
                  "These counts do not measure fidelity failures.", ""])
    for row in data["rows"]:
        flags = ", ".join(row["checks"]["factual_flags"]) or "none"
        lines.append(f"- {row['id']} {row['arm']} flagged {flags}")
    return "\n".join(lines)+"\n"


if __name__ == "__main__":
    data = replay()
    folder = RUNS/"validator-replays"/("b1-5-"+b1.digest(str(data["scripts"]))[:12])
    write_json(folder/"diagnostics.json", data)
    write_atomic(folder/"REPORT.md", report(data))
    print(folder)
