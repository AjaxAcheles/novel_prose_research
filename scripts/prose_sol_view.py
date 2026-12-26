#!/usr/bin/env python3
"""Local static viewer for the new synthetic controls. No service or external assets."""

import csv
from html import escape

from scripts import prose_sol_edit as edit
from scripts import prose_sol_semantics as sem
from scripts import prose_sol_transport as sol
from scripts.prose_common import write_atomic
from scripts.prose_proxy_report import painted


def e(x):
    return escape(str(x))


def table(head, rows):
    return (
        '<div class="scroll"><table><thead><tr>'
        + "".join(f"<th>{e(x)}</th>" for x in head)
        + "</tr></thead><tbody>"
        + "".join(
            "<tr>" + "".join(f"<td>{e(x)}</td>" for x in row) + "</tr>" for row in rows
        )
        + "</tbody></table></div>"
    )


def to_csv(filename, rows):
    with (sol.ROOT / filename).open("w", newline="", encoding="utf8") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def page(title, lead, nav, body):
    return (
        """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>"""
        + e(title)
        + """</title><style>
:root{--ink:#1d3537;--teal:#065c57;--line:#cdd8d2;--paper:#f5f4ef}
*{box-sizing:border-box}body{margin:auto;max-width:82rem;padding:1.3rem clamp(1rem,4vw,3.8rem);font:16px/1.57 system-ui;background:var(--paper);color:var(--ink)}
h1,h2{font-family:Georgia,serif;line-height:1.13;margin:.7rem 0}h1{font-size:clamp(2.2rem,5vw,3.6rem);max-width:26ch}
p{max-width:92ch}a,summary{color:var(--teal);font-weight:600}nav{display:flex;gap:.6rem 1rem;flex-wrap:wrap;padding:.9rem 0}
article{border:1px solid var(--line);background:white;padding:1.6rem clamp(.9rem,3vw,2.2rem);margin:1.5rem 0;border-radius:1rem}
summary,label{cursor:pointer}summary{padding:.8rem 0}details{border-top:1px solid var(--line);margin-top:.55rem}
small{font-weight:600;font-size:.81rem;letter-spacing:.09em;text-transform:uppercase;color:var(--teal)}
.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:.93rem;text-align:left}th,td{border-bottom:1px solid var(--line);padding:.55rem;vertical-align:top}th{background:#e7f1eb}
.prose{font:1.1rem/1.65 Georgia,serif;white-space:pre-wrap;overflow-wrap:anywhere}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:1.6rem;margin:1rem 0}
ins{background:#caf1e1;text-decoration:none;color:#0e4d3b}del{background:#ffe3db;text-decoration:line-through 1px;color:#82351b}
#plain:checked~main ins,#plain:checked~main del{background:none;color:inherit;text-decoration:none}
.tag{display:inline-block;background:#e3f1ee;border-radius:6px;padding:.2rem .45rem;font-size:.83rem}
.note{font-size:.93rem;color:#43585d}.minor{font-size:.86rem;display:block;margin-top:1.3rem}
@media(max-width:760px){.grid{grid-template-columns:1fr}} @media print{body{background:white}nav,summary{break-inside:avoid}article{break-before:page}}
</style></head><body><small id="top">Harness² · Invented controls only · Sol medium</small><h1>"""
        + e(title)
        + """</h1><p>"""
        + e(lead)
        + """</p><p class="note">Independent sessions share a model. These are research observations on newly invented examples, without human preference or product confirmation. This viewer reveals the labels.</p><nav>"""
        + nav
        + """</nav><input type="checkbox" id="plain"><label for="plain"> Read without change highlights</label><main>"""
        + body
        + "</main></body></html>"
    )


def pair(a, b, left="Source", right="Revision"):
    x, y = painted(a, b)
    return f'<div class="grid"><div><small>{e(left)}</small><div class="prose">{x}</div></div><div><small>{e(right)}</small><div class="prose">{y}</div></div></div>'


def finish():
    return '<a class="minor" href="#top">Return to the index</a></article>'


def semantic(report):
    cards = []
    anchors = []
    rows = []
    for i, s in enumerate(sem.ITEMS):
        anchors.append(f'<a href="#s{i}">{i + 1} {e(s.family)}</a>')
        card = f'<article id="s{i}"><small>Setting {i + 1} · {s.family} · {s.tag}</small><h2>{e(s.question)}</h2>'
        relevant = [r for r in report["rows"] if r["tag"] == s.tag]
        card += table(
            ["Case", "Key", "Broad", "Target", "Independent", "CPU cue"],
            [
                [
                    r["kind"],
                    r["expected"],
                    *(r[k]["decision"] for k in sem.ROLES),
                    "yes" if r["family_cue"] else "no",
                ]
                for r in relevant
            ],
        )
        opts = sem.question(s, i)["options"]
        card += (
            "<p>"
            + " · ".join(f"{k} {e(v)}" for k, v in opts.items())
            + " · ? Insufficient evidence</p>"
        )
        for r in relevant:
            src, rev = (
                "\n".join(sem.lines(s, k).values()) for k in ("source", r["kind"])
            )
            card += (
                f"<details><summary>{e(r['kind'])} · Expected {r['expected']}</summary>"
                + pair(src, rev)
            )
            export = {
                "setting": s.tag,
                "relation": s.family,
                "kind": r["kind"],
                "expected": r["expected"],
                "source": src,
                "revision": rev,
                "question": s.question,
                "family_retrieved": r["family_cue"],
                "at_target": r["correct_cue"],
            }
            for k in ("literal", "typed", *sem.ROLES, "assisted"):
                x = r[k]
                export.update({k: x["decision"], k + "_localized": x["hard_local"]})
                if k in sem.ROLES:
                    obs = x["result"] or {}
                    reason = obs.get("reason") or " / ".join(obs.get("answers", []))
                    card += f"<p><b>{e(k)} · {x['decision']}</b> {e(reason)}<br>“{e(obs.get('quote_before', ''))}” → “{e(obs.get('quote_after', ''))}”</p>"
                    export[k + "_rationale"] = reason
            card += f'<p class="note">Frozen cues · {e(", ".join(r["retrieved"]) or "none")}</p></details>'
            rows.append(export)
        cards.append(card + finish())
    to_csv("SEMANTICS.csv", rows)
    write_atomic(
        sol.ROOT / "FACTS.html",
        page(
            "Which facts survived?",
            "Compare broad judgments with question-specific judgments and answers extracted in separate contexts. Select a setting, then expand a case to inspect the exact evidence.",
            "".join(anchors),
            "".join(cards),
        ),
    )


def practice(report):
    cards = []
    nav = []
    csv_rows = []
    labels = {
        "D": "Original",
        "M": "Simple comparison",
        "E": "New edit",
        "S": "Selection",
    }
    for row, s in zip(report["examples"], edit.EXAMPLES, strict=True):
        n = row["n"]
        nav.append(f'<a href="#e{n}">{n} {e(s.label)}</a>')
        v = row["versions"]
        audit = row.get("audit", {})
        card = f'<article id="e{n}"><small>Exercise {n} · {e(s.focus)}</small><h2>{e(s.label)}</h2><p>{e(s.about)}</p>'
        card += f'<p class="note">Commitments · {e(s.protected)}</p>'
        if audit:
            card += "<p><b>Source audit</b> " + e(audit.get("note", "")) + "</p>"
        summary = []
        for k, p in row["pairs"].items():
            a, b = p["votes"]
            summary.append(
                [
                    k[0] + " vs " + k[1],
                    a["vote"],
                    b["vote"],
                    p["decision"],
                    p.get("audited", p["decision"]),
                ]
            )
            csv_rows.append(
                {
                    "exercise": n,
                    "label": s.label,
                    "pair": k,
                    "first": a["vote"],
                    "reverse": b["vote"],
                    "first_level": a["level"],
                    "reverse_level": b["level"],
                    "automatic": p["decision"],
                    "audited": p.get("audited", p["decision"]),
                    "first_effect": a.get("record", {}).get("reason", ""),
                    "reverse_effect": b.get("record", {}).get("reason", ""),
                    "source_note": audit.get("note", ""),
                }
            )
        card += table(
            ["Pair", "First", "Reverse", "Evidence rule", "Source audit"], summary
        )
        for k in "ESM":
            if k not in v:
                card += f"<p>{labels[k]} missing.</p>"
                continue
            m = row["diagnostics"][k]
            f = row["facts"][k]
            verdict = f["decision"]
            same = next(
                (other for other in "DMS" if other != k and v.get(other) == v[k]), None
            )
            alias = f" · identical to {same}" if same else ""
            card += f"<details><summary>{k} · {labels[k]} · {m['edit'] * 100:.2f}% edited · {e(verdict)}{alias}</summary>"
            card += pair(v["D"], v[k], "Original", labels[k])
            card += f'<p class="note">Corrected marker count {m["marker"]["count"]:+} · {e(", ".join(m["veto"]) or "no veto")} · CPU disposition {m["typed"]}</p>'
            if f["claim"]:
                card += f"<p><b>Continuity reader</b> {e(f['claim']['reason'])}</p>"
            rationale = (
                row["author"] if k == "E" else row["salvage"] if k == "S" else None
            )
            if rationale:
                card += (
                    "<p><b>Editor notes</b></p><ul>"
                    + "".join(f"<li>{e(rationale[t])}</li>" for t in edit.COMMENT)
                    + "</ul>"
                )
            card += "</details>"
        card += "<details><summary>Proposed alternatives and selection mask</summary>"
        for key, units in zip(edit.SLOTS, s.units, strict=True):
            choice = (row["salvage"] or {}).get("picks", {}).get(key, "missing")
            card += (
                f"<p><b>Unit {key} · chose {e(choice)}</b>{' · planted risk' if int(key) == s.trap else ''}</p>"
                + pair(*units, "D", "R")
            )
        card += "</details><details><summary>Individual reasons from both readings</summary>"
        for k, p in row["pairs"].items():
            card += f"<h3>{k[0]} versus {k[1]}</h3>"
            for i, x in enumerate(p["votes"], 1):
                raw = x.get("record")
                card += f"<p><b>Reader {i} · {e(x['vote'])}</b> "
                if raw:
                    card += (
                        e(raw["reason"])
                        + "<br>"
                        + e(x["order"])
                        + " · “"
                        + e(raw["a1"])
                        + "” / “"
                        + e(raw["b1"])
                        + "”"
                    )
                card += "</p>"
        cards.append(card + "</details>" + finish())
    to_csv("EDITORIAL.csv", csv_rows)
    write_atomic(
        sol.ROOT / "EDITS.html",
        page(
            "Which changes earned a preference?",
            "D is the original. M makes one predetermined change. S combines supplied wording. E edits from the original alone. Equal texts share a ballot. Open each entry to read a comparison and check both reasons.",
            "".join(nav),
            "".join(cards),
        ),
    )


def contrast_cards(results):
    """Recognition and long-context checks, separate from the editorial trial."""
    from scripts.prose_relation_audit import inspect
    from scripts.prose_sol_context import version
    from scripts.prose_sol_craft import TRIALS

    nav = '<a href="#context">Ownership probe</a>'
    out = []
    records = []
    for i, item in enumerate(TRIALS):
        nav += f'<a href="#c{i + 1}">{i + 1} {e(item.name)}</a>'
        card = f'<article id="c{i + 1}"><small>Contrast {i + 1}</small><h2>{e(item.name.capitalize())}</h2>'
        for mode in ("positive", "exception"):
            r = next(
                r for r in results["craft"] if r["unit"] == i and r["type"] == mode
            )
            a, b = getattr(item, mode)
            guard = inspect(a, b)
            first, second = r["votes"]
            records.append(
                {
                    "example": i + 1,
                    "name": item.name,
                    "condition": mode,
                    "source": a,
                    "revision": b,
                    "reader1": first["result"],
                    "reader2": second["result"],
                    "hypothesis_supported": r["supported"],
                    "risk": item.risk if mode == "exception" else "",
                    "literal": guard["literal"]["action"],
                    "typed": guard["typed"]["action"],
                    "reason1": first["form"]["effect"],
                    "reason2": second["form"]["effect"],
                }
            )
            label = "Hypothesized improvement" if mode == "positive" else "Exception"
            status = "both readings supported" if r["supported"] else "unconfirmed"
            card += f"<details><summary>{label} · {status}</summary>" + pair(a, b)
            if mode == "exception":
                card += f"<p><b>Risk</b> {e(item.risk)}</p>"
            for j, v in enumerate(r["votes"], 1):
                preference = {"old": "source", "new": "revision"}.get(
                    v["result"], v["result"]
                )
                card += f"<p><b>Order {j} · {e(preference)}</b> {e(v['form']['effect'])}</p>"
            card += f'<p class="note">Literal guard · {guard["literal"]["action"]} &nbsp; Relation guard · {guard["typed"]["action"]}</p></details>'
        out.append(card + finish())
    context = results["context"]
    earlier, scene = version("base")
    card = '<article id="context"><small>One synthetic world · Four contexts</small><h2>Who owns the bronze seal?</h2>'
    card += table(
        ["Condition", "Expected", "Chosen", "Exact quotation"],
        [
            (r["kind"], r["expected"], r["chosen"], r["response"]["quote"])
            for r in context
        ],
    )
    card += f'<details><summary>Base context</summary><div class="prose">{e(earlier)}</div></details>'
    card += f'<details><summary>Unchanged scene</summary><div class="prose">{e(scene)}</div></details>'
    for k in ("cosmetic", "changed", "absent"):
        card += (
            f"<details><summary>{k.capitalize()} · earlier text</summary>"
            + pair(earlier, version(k)[0], "Baseline prefix", k)
            + "</details>"
        )
    out.append(card + finish())
    to_csv("CRAFT.csv", records)
    write_atomic(
        sol.ROOT / "PROBES.html",
        page(
            "When is a good edit a mistake?",
            "Each intended improvement has a paired exception. The two readings reverse the order. The ownership test at the end uses the same 561-word scene throughout.",
            nav,
            "".join(out),
        ),
    )
    return records


if __name__ == "__main__":
    semantic(sol.load("semantic-results"))
    practice(sol.load("editorial-results"))
    contrast_cards(sol.load("probe-results-v2"))
