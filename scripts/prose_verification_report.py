#!/usr/bin/env python3
"""Build a local, unblinded reviewer audit after every blind record is locked."""

import csv
import json
from collections import Counter

from scripts import prose_proxy_study as study
from scripts import prose_reader_study as archive
from scripts import prose_verify_study as natural
from scripts.prose_common import read_json, write_atomic
from scripts.prose_proxy_local import LocalStudy, unpack
from scripts.prose_proxy_report import esc, painted
from scripts.prose_reader_study import require
from scripts.prose_verification_results import ARMS, overlaps
from scripts.research_cases import digest, local


def read_samples(root):
    manifest, panels, config = natural.prepare()
    entries = LocalStudy(root, config).verify()
    notes = study.completed(root, "natural")
    readings = study.completed(root, "source-audit")
    scores = study.completed(root, "predictions")
    require(
        len(entries) == len(notes) == len(readings) == len(scores["items"]) == 24,
        "Incomplete results",
    )
    out = []
    for i, (r, p) in enumerate(zip(manifest["cases"], scores["items"], strict=True), 1):
        key = r["id"]
        brief = readings[key]
        old, new = panels[key]
        require(
            key == p["id"]
            and digest(old) == r["source"] == p["source"]
            and digest(new) == p["revision"] == r["output"],
            "Different texts",
        )
        require(
            old[slice(*brief["D"])] == brief["old"]
            and new[slice(*brief["R"])] == brief["new"],
            "Unsupported quotation",
        )
        slot = digest(["natural", key])
        receipt = unpack(read_json(local(root, f"receipts/{slot}.json")))
        ledger = entries[slot]
        result = notes[key]
        evidence = result.get("region")
        a = p["output"]["typed"]["alerts"]
        same = lambda item, brief=brief: (
            overlaps(item["source"], brief["D"])
            or overlaps(item["revision"], brief["R"])
        )
        families = sorted({z["family"] for z in a if same(z)})
        original = read_json(local(archive.AREA / archive.ARCHIVE, r["receipt"]))
        require(original.pop("receipt") == digest(original), "Corrupt reference")
        findings = (
            original["judge"]
            .get("story_audit", {})
            .get("findings", {})
            .get("introduced", [])
        )
        row = {
            "n": i,
            "story": r["story"],
            "round": r["round"],
            "arm": r["arm"],
            "group": r["group"],
            "stratum": r["stratum"],
            "edit_pct": round(r["edit"] * 100, 3),
            "v5": original["judge"]["gate"],
            "review": result["status"],
            "region": evidence["id"] if evidence else None,
            "points_near_note": bool(
                evidence
                and (
                    overlaps(evidence["D"], brief["D"])
                    or overlaps(evidence["R"], brief["R"])
                )
            ),
            "literal": p["output"]["literal"]["action"],
            "generic": p["output"]["generic"]["action"],
            "typed": p["output"]["typed"]["action"],
            "alerts": len(a),
            "typed_here": ", ".join(families),
            "reading": brief["status"],
            "focus": brief["relation"],
            "source_phrase": brief["old"],
            "new_phrase": brief["new"],
            "source_note": brief["note"],
            "seconds": round(ledger["finish"] - ledger["start"], 4),
            "input_tokens": receipt["prompt_eval_count"],
            "output_tokens": receipt["eval_count"],
            "after_gib": ledger["remaining_gib"],
            "receipt": slot,
            "prior": r["receipt"],
            "bias": study.BIAS,
        }
        out.append((row, old, new, result, findings, a))
    return out


def stats(samples):
    rows = [x[0] for x in samples]
    totals = {
        k: sum(r[k] for r in rows)
        for k in ("alerts", "input_tokens", "output_tokens", "seconds")
    }
    totals["min_after_gib"] = min(r["after_gib"] for r in rows)
    by = {}
    for k in ("pass", "reject", "small", "all"):
        group = [r for r in rows if r["stratum"] == k or k == "all"]
        by[k] = {
            "assigned": len(group),
            "groups": len({r["group"] for r in group}),
            "reviews": dict(Counter(r["review"] for r in group)),
            "reading": dict(Counter(r["reading"] for r in group)),
            "near": sum(r["points_near_note"] for r in group),
            "literal_withheld": sum(r["literal"] != "allow" for r in group),
            "typed_withheld": sum(r["typed"] != "allow" for r in group),
            "typed_flagged": sum(r["alerts"] > 0 for r in group),
            "alerts": sum(r["alerts"] for r in group),
        }
    return {
        "totals": totals,
        "breakdown": by,
        "bias": study.BIAS,
        "pending": 0,
        "settled": len(rows),
        "promotion": False,
    }


def viewer(samples):
    buff = [
        """<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Continuity review · Six exposed drafts</title>
<style>body{font:16px/1.55 system-ui;color:#182f37;margin:auto;max-width:85rem;background:#f6f5ee;padding:2rem clamp(1rem,4vw,4rem)}
h1,h2{font-family:Georgia,serif;line-height:1.15;margin:.65rem 0}h1{font-size:clamp(2rem,4vw,3.5rem)}
section{background:white;padding:1.4rem clamp(.8rem,2.4vw,2.2rem);margin:1.5rem 0;border-radius:.9rem;border:1px solid #d4dcd6}
label,summary{font-weight:bold;cursor:pointer}a{color:#056563}summary{color:#124f50;margin-top:.7rem}
address,small{font:600 .8rem system-ui;letter-spacing:.05em;text-transform:uppercase;color:#216365}
nav{display:flex;gap:.8rem;flex-wrap:wrap}p{max-width:90ch}.cols{display:grid;grid-template-columns:1fr 1fr;gap:1.6rem}
.p{font:1.12rem/1.63 Georgia,serif;white-space:pre-wrap;overflow-wrap:anywhere}ins{background:#cff6e4;text-decoration:none}
del{background:#ffe2d5;text-decoration:line-through 1px}#toggle:checked~main del,#toggle:checked~main ins{text-decoration:none;background:none}
@media(max-width:800px){.cols{grid-template-columns:1fr}}</style></head><body>
<small id="top">Harness² · Verification 01 · Exploratory</small><h1>What did the revision commit to?</h1>
<p>These 24 changes come from six previously exposed drafts. This is a diagnostic, unblinded record. The local reviewer saw only the aligned prose. Source notes were added after the assessments. No human labels or fresh confirmation. Shared model errors are possible.</p><nav>"""
    ]
    for r, *_ in samples:
        buff.append(f'<a href="#n{r["n"]}">{r["n"]} {esc(r["story"])}</a>')
    buff.append(
        '</nav><p></p><input type="checkbox" id="toggle"><label for="toggle"> Read with changes unmarked</label><main>'
    )
    for r, before, after, h, findings, alerts in samples:
        d, t = painted(before, after)
        buff.append(
            f'<section id="n{r["n"]}"><small>{r["n"]} · {esc(r["stratum"])} · R{r["round"]} {esc(r["arm"])} · {r["edit_pct"]:.2f}% edit</small><h2>{esc(r["story"])}</h2>'
        )
        buff.append(
            f"<p><b>Source check · {esc(r['reading'])}</b><br>“{esc(r['source_phrase'])}” → “{esc(r['new_phrase'])}”<br>{esc(r['source_note'])}</p>"
        )
        note = h.get("note")
        explanation = (
            esc(note["reason"])
            if note
            else "No accepted observation. The missing response was not replaced."
        )
        buff.append(f"<p><b>AI review · {esc(r['review'])}</b> · {explanation}</p>")
        if h.get("region"):
            old = before[slice(*h["region"]["D"])]
            new = after[slice(*h["region"]["R"])]
            buff.append(
                f"<details><summary>What the AI reader cited in region {h['region']['id']}</summary><p>{esc(old)} → {esc(new)}</p><p>Its account of the change was “{esc(note['source_claim'])}” → “{esc(note['new_claim'])}”.</p></details>"
            )
        buff.append(
            f'<details><summary>Original and revised texts</summary><div class="cols"><div><h3>Source</h3><div class="p">{d}</div></div><div><h3>Revision</h3><div class="p">{t}</div></div></div></details>'
        )
        buff.append(
            f"<details><summary>Archived v5 · {esc(r['v5'])} · {len(findings)} introduced findings</summary>"
        )
        for f in findings:
            buff.append(
                f"<p><b>{esc(f['axis'])}</b> · “{esc(f['source_quote'])}” → “{esc(f['revision_quote'])}”<br>{esc(f['effect'])}</p>"
            )
        if not findings:
            buff.append(
                "<p>No recorded introduction finding. A skipped edit had no v5 review.</p>"
            )
        buff.append(
            f"</details><details><summary>Diagnostic disposition · {esc(r['typed'])} · {len(alerts)} alerts</summary><ol>"
        )
        for a in alerts:
            x = before[slice(*a["source"])] or "∅"
            y = after[slice(*a["revision"])] or "∅"
            buff.append(f"<li>{esc(a['family'])} · {esc(x)} → {esc(y)}</li>")
        buff.append(
            '</ol><p>Multiple cues can refer to the same change. No live decision was made.</p></details><p><a href="#top">All comparisons</a></p></section>'
        )
    return "\n".join(buff) + "</main></body></html>"


def export(root=natural.ROOT):
    natural.execute("verify")
    samples = read_samples(root)
    report = stats(samples)
    study.snapshot(root, "audit", report)
    with (root / "NATURAL.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(samples[0][0]))
        w.writeheader()
        w.writerows(item[0] for item in samples)
    write_atomic(root / "READING.html", viewer(samples))
    evidence = study.completed(root, "controls")
    fixtures = study.completed(root, "fixtures")
    for bucket, items, filename in [
        ("base", evidence["items"], "CONTROLS.csv"),
        ("craft", evidence["craft"]["items"], "CRAFT.csv"),
    ]:
        rows = []
        for item in items:
            x = next(x for x in fixtures[bucket] if x["name"] == item["setting"])
            row = {
                "setting": item["setting"],
                "family": item["family"],
                "kind": item["kind"],
                "source": x["source"],
                "output": x["source" if item["kind"] == "identity" else item["kind"]],
                "target_before": x["old"] if item["kind"] == "hard" else "",
                "target_after": x["new"] if item["kind"] == "hard" else "",
                "question": x.get("obligation", ""),
                "lock_retained": item.get("literal_lock_preserved", ""),
                "retrieved": item["retrieved"],
                "wall_ms": round(item["elapsed"] * 1000, 5),
            }
            for a in ARMS:
                row[a] = item[a]["action"]
                row[a + "_hit"] = item[a]["localized"]
            rows.append(row)
        with (root / filename).open("w", encoding="utf8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    return report


if __name__ == "__main__":
    print(json.dumps(export(), indent=2))
