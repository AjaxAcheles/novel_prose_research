"""Read-only audit of B3 dispatches, selection and original WQRM measurements."""
from collections import Counter
import math

from scripts import connected_b3 as b
from scripts.connected_b3 import read_json, ROOT, require, digest, ARMS, b1
from scripts.prose_common import write_atomic, write_json


def copy_audit(cases,replies):
    """Account for every returned word independently of first-rejection labels."""
    spans=[]
    for key,(name,arm,draft,(l,h),targets,_) in cases.items():
        for i,((a,z),s) in enumerate(zip(targets,replies[key],strict=True),1):
            start=draft.find(s,l,h)
            require(start>=0 and start<=a<z<=start+len(s),"Outside-source output")
            require(s[a-start:z-start]==draft[a:z],"Target alignment")
            spans.append(dict(scene=name,arm=arm,index=i,exact=s==draft[a:z],
                              original=[a,z],returned_source=[start,start+len(s)],
                              extra_words=len(b.WORD.findall(s))-len(b.WORD.findall(draft[a:z]))))
    return spans


def verify():
    approved,cases=b.panel()
    require(read_json(ROOT/"snapshot.json")==b.snapshot(approved,cases),"Inputs changed")
    replies=b.load_replies(approved,cases)
    replay=b.validate(cases,replies)
    summary=read_json(ROOT/"summary.json")
    rows=read_json(ROOT/"measurements.json")
    require(summary["judge_calls"]==0 and summary["writer_requests"]==len(cases)==10
            and not summary["promotion_allowed"] and not summary["held_out"]
            and not (ROOT/"judge_audit").exists(),"Authority mismatch")
    scores={}
    for key,(name,arm,draft,(l,h),targets,context) in cases.items():
        raw,kept,checks,counts=replay[key]
        row=rows[arm][name]
        require(row==read_json(ROOT/"measurements"/(name+"-"+arm+".json"))
                and row["key"]==key and row["counts"]==counts and row["checks"]==checks,"Replay drift")
        for stage,text in (("raw",raw),("retained",kept)):
            m=row[stage]
            if text is None:
                require(m is None and stage=="raw","Missing metric")
                continue
            require(digest(text)==m["sha256"] and text[:l]==draft[:l] and text.endswith(draft[h:]),
                    "Outside passage changed")
            if stage=="retained":
                require(m["paragraph_count_preserved"] and .75<=m["word_ratio"]<=1.30,"Length")
            for level,x,y in (("passage",draft[l:h],text[l:len(text)-(len(draft)-h)]),
                              ("scene",draft,text)):
                score=m[level+"_shadow"]
                require(b1.evolution._edit_ratio(x,y)==m[level+"_edit"] and score["status"]=="ok"
                        and math.isclose(score["candidate_score"]-score["draft_score"],score["delta"]),
                        "Bad metric")
                for s,k in ((x,"draft_score"),(y,"candidate_score")):
                    require(0<=score[k]<=10 and scores.setdefault(digest(s),score[k])==score[k],
                            "Inconsistent WQRM")
    for arm in ARMS:
        require(b1.aggregate(list(rows[arm].values()))==summary["arms"][arm],"Aggregate drift")
    return summary,rows,copy_audit(cases,replies)


def report(summary,rows,spans):
    lines=["# B3 connected prose screen", "",
        "Five matched weak development scenes from B1. One call per arm per scene to "
        +summary["writer"]+" at temperature 0.9, alternating arm order, one worker. "
        "Ten completed requests and zero Codex calls. Each request passed the live NVIDIA "
        "free prototype check and the response cost guard. No paid fallback. No held-out "
        "scenes, control dispatches, promotion or production changes.", "",
        "The prior scene ending (up to 105 words), local lead-in and following draft were fixed. "
        "Only marked spans in the same 187–209 word B1 windows could change. "
        "The protected arm freezes whole sentences containing lexical risk markers for "
        "actions, speech, quantity, intent or uncertainty. The short arm selects one "
        "consecutive two-to-four sentence span within one paragraph. "
        "Targets differ in size. This is a comparison of strategies, not a pure prompt comparison.",
        "", "Each parseable response was spliced into its source offsets to measure raw edits. "
        "Retention uses B1.5 sentence-aware validation per span, a copied-context check on "
        "eight-word sequences, then the original joint scene selector. The additional "
        "dependency flags are advisory. Scenes with no edits contribute zero retained change. "
        "WQRM is a CPU diagnostic. No story fidelity or literary result is implied.",
        "", "## Arm means", "",
        "| Arm | Stage | Scored | Passage edit | Scene edit | ≥3% scene | Passage Δ | Scene Δ |",
        "|---|---|---:|---:|---:|---:|---:|---:|"]
    for arm in ARMS:
        for stage in ("raw","retained"):
            t=summary["arms"][arm][stage]
            if t["n"]:
                lines.append(f"| {arm} | {stage} | {t['n']}/5 | {t['passage_edit']:.2%} | "
                             f"{t['scene_edit']:.2%} | {t['substantial']} | {t['passage_delta']:+.4f} | "
                             f"{t['scene_delta']:+.4f} |")
    lines+=["","## Matched scene results","",
        "| ID | Arm | Target words | Spans retained | Raw scene edit | Kept scene edit | Raw scene Δ | Kept scene Δ | Kept passage Δ |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name in rows[ARMS[0]]:
        for arm in ARMS:
            r=rows[arm][name]
            raw,m=r["raw"],r["retained"]
            redit=f"{raw['scene_edit']:.2%}" if raw else "—"
            rd=f"{raw['scene_shadow']['delta']:+.4f}" if raw else "—"
            lines.append(f"| {name} | {arm} | {r['words']} | {r['counts'].get('accepted',0)}/{r['targets']} | "
                         f"{redit} | {m['scene_edit']:.2%} | {rd} | {m['scene_shadow']['delta']:+.4f} | "
                         f"{m['passage_shadow']['delta']:+.4f} |")
    extra=[x for x in spans if not x["exact"]]
    lines+=["","## Copy audit", "",
            f"All {len(spans)} spans came verbatim from the original window. "
            f"{len(spans)-len(extra)} matched the exact target. The other {len(extra)} "
            f"preserved the entire target and duplicated {sum(x['extra_words'] for x in extra)} "
            "neighboring words in total. The extra words came from the draft itself. "
            "No output introduced original prose. All three duplicated scenes gained raw WQRM "
            "at both scales. One even crossed the raw 3% scene threshold. None survived selection.",
            "", "The summary's outcomes field gives one primary reason per response. "
            "It labels mixed failures by their first rejected span. Use the per-span counts below "
            "and the [copy audit](copy-audit.json) for complete attribution. "
            "No Codex judging is warranted for these unchanged results.",
            "", "## Checks by scene", ""]
    for arm in ARMS:
        for name,r in rows[arm].items():
            flags=Counter(f for c in r["checks"] if c["reason"]=="accepted" for f in c["factual_flags"])
            lines.append(f"- {name} {arm} — "+", ".join(f"{n} {k}" for k,n in r["counts"].items())
                         +". Retained warnings — "+(", ".join(flags) or "none")+".")
    lines+=["","Replayed all source offsets, response fingerprints, isolated parser checks, "
            "joint selection, score arithmetic and aggregates against the saved data. "
            "The ≥3% threshold applies to the whole scene. Blank raw values indicate protocol rejection.",
            "", "[Summary](summary.json) · [Detailed measurements](measurements.json) · [Snapshot](snapshot.json)"]
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    summary,rows,spans=verify()
    write_json(ROOT/"copy-audit.json",spans)
    write_atomic(ROOT/"REPORT.md",report(summary,rows,spans))
    print("Verified",ROOT)
