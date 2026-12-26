#!/usr/bin/env python3
"""Read-only analysis of locked judgments. Outputs are local and non-promotable."""

import csv
import difflib
import html
from collections import Counter, defaultdict

from scripts import prose_proxy_study as study
from scripts import prose_reader_study as frozen
from scripts.prose_common import read_json, write_atomic, write_json
from scripts.prose_proxy_local import LocalStudy, unpack
from scripts.prose_proxy_results import analysis, hashpair
from scripts.prose_proxy_review import texts
from scripts.research_cases import digest
from scripts.research_markers import compare

LABELS = {
    "D": "Original",
    "R": "Rejected two-pass",
    "S": "Recovered subset",
    "F": "Focused alternative",
    "M": "Small edit",
    "H": "AI control",
}
OUTCOME = {
    "W": "win",
    "L": "loss",
    "U": "unresolved",
    "I": "identical",
    "A": "abstention",
    "T": "no gain / tie",
}


def esc(s):
    return html.escape(str(s))


def table(head, rows):
    return (
        "\n".join(
            ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
            + ["| " + " | ".join(map(str, row)) + " |" for row in rows]
        )
        + "\n"
    )


def painted(a, b):
    words = [
        __import__("re").findall(r"\s+|[\w]+(?:[’'][\w]+)*|[^\w\s]", s) for s in (a, b)
    ]
    sides = [[], []]
    for op, i, j, k, l in difflib.SequenceMatcher(
        None, *words, autojunk=False
    ).get_opcodes():
        for n, (start, end) in enumerate(((i, j), (k, l))):
            s = esc("".join(words[n][start:end]))
            tag = ["del", "ins"][n]
            sides[n].append(s if not s or op == "equal" else f"<{tag}>{s}</{tag}>")
    return ["".join(side) for side in sides]


def history():
    table = frozen.AREA / frozen.ARCHIVE / "ALL_ROWS.csv"
    with table.open(encoding="utf-8") as f:
        names = {x["task"]: x["story"] for x in csv.DictReader(f)}
    selected = unpack(read_json(study.STUDY / "admin" / "allocation.json"))["cases"]
    return names, {c["source"]: c for c in selected}


def carryover(item, s):
    old = read_json(frozen.AREA / frozen.ARCHIVE / item["versions"]["R"]["receipt"])
    findings = old["judge"]["story_audit"]["findings"].get("introduced", [])
    return [
        {
            "axis": f["axis"],
            "source": f["source_quote"],
            "old": f["revision_quote"],
            "effect": f["effect"],
            "retained": bool(f["revision_quote"] and f["revision_quote"] in s)
            if s
            else None,
        }
        for f in findings
    ]


def html_study(results, view):
    pages = [
        """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Reader study 01 · Draft comparisons</title><style>
*{box-sizing:border-box}body{background:#f6f5ee;color:#203135;font:16px/1.55 system-ui,sans-serif;max-width:94rem;margin:auto;padding:2rem clamp(1rem,4vw,4rem)}
h1,h2{font-family:Georgia,serif;line-height:1.14;color:#153844;margin:.5rem 0}h1{font-size:clamp(2.1rem,5vw,3.8rem)}
.over{font-size:.8rem;font-weight:bold;letter-spacing:.1em;text-transform:uppercase;color:#165b5a}
a{color:#0a6460}nav{display:flex;flex-wrap:wrap;gap:.6rem 1rem;padding:1rem 0}
article{background:white;padding:clamp(1rem,3vw,2rem);margin:1.5rem 0;border-radius:1rem;border:1px solid #d4dcd6}
details{border-top:1px solid #cdd7d9;padding:1rem 0}summary{cursor:pointer;font-weight:650;color:#1b5558}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:2rem;padding:1rem 0}.prose{white-space:pre-wrap;font:1.13rem/1.62 Georgia,serif;overflow-wrap:anywhere}
ins{background:#caf6dd;text-decoration:none;color:#154935}del{background:#ffe2d5;color:#85331e;text-decoration:line-through 1px}
.meta{color:#51656b;font-size:.91rem;margin:.4rem 0 1rem}.note{max-width:85ch}
#clean:checked~main del,#clean:checked~main ins{background:none;color:inherit;text-decoration:none}
@media(max-width:830px){.pair{grid-template-columns:1fr}}@media print{article{break-before:page}}
</style></head><body><header id="top"><div class="over">Harness² · Local AI proxies · Development only</div><h1>What changed on the page?</h1>
<p class="note">These are exploratory AI assessments. Shared model preferences and errors are possible. There is no human vote or fresh confirmation. This is an unblinded audit viewer. Do not present it as a ballot.</p>
<p class="note">Compare each final text against the original. A local improvement may leave the whole passage unchanged in quality. An incomplete selection stays unknown.</p><nav>"""
    ]
    pages.extend(
        f'<a href="#case-{r["case"]}">{esc(view[r["case"]]["name"])}</a>'
        for r in results["rows"]
    )
    pages.append(
        '</nav></header><input id="clean" type="checkbox"><label for="clean"> Read without change highlights</label><main>'
    )
    for row in results["rows"]:
        key = row["case"]
        v = view[key]
        page = f'<article id="case-{key}"><div class="over">Case {key[:6]} · {esc(row["category"])} · {row["sites"]} anchored sites</div><h2>{esc(v["name"])}</h2>'
        pages.append(page)
        pages.append(
            '<p class="meta">Preliminary reader order is reversed for the second model. The recovery column requires complete choices, rationale and survivor evidence.</p>'
        )
        for tag in "SRFMH":
            if tag not in v["text"]:
                continue
            t = v["text"][tag]
            rec = row["pairs"][tag + "D"]
            first = " / ".join(
                {"left": tag, "right": "D"}.get(p, p) for p in rec["first"]
            )
            pages.append(
                f"<details><summary>{tag} · {LABELS[tag]} · {esc(rec['safety'][0])} · {esc(OUTCOME[rec['material']])}</summary>"
            )
            if not t:
                pages.append(
                    "<p>Unusable or missing response. No preference credited.</p></details>"
                )
                continue
            d = v["stats"][tag]
            pages.append(
                f'<div class="meta">Raw preferences {esc(first)} · final local result {esc(OUTCOME[rec["local"]])} · {esc(rec["reason"])} · edit {row["edits"][tag]:.2f}% · corrected count {d["count"]:+} · density {d["density"]:+.2f} per 1,000 · {esc(", ".join(d["veto"]) or "no marker veto")}</div>'
            )
            if row["fallback"] and tag == "F":
                pages.append("<p>Original supplied as fallback.</p>")
            else:
                before, after = painted(v["text"]["D"], t)
                pages.append(
                    f'<div class="pair"><div><div class="over">D · Original</div><div class="prose">{before}</div></div><div><div class="over">{LABELS[tag]}</div><div class="prose">{after}</div></div></div>'
                )
            fact = v["facts"].get(digest(t), {}).get("review")
            if fact:
                pages.append(
                    f'<p class="note"><b>AI fact review · {esc(fact["axis"])}</b> · {esc(fact["difference"])}<br>“{esc(fact["source_quote"])}” → “{esc(fact["revision_quote"])}”</p>'
                )
            for reader in (1, 2):
                note = (
                    v["traces"][reader - 1]
                    .get(hashpair(t, v["text"]["D"]), {})
                    .get("note")
                )
                if note:
                    pages.append(
                        f'<p class="note"><b>Reader {reader} · {esc(note["scope"])}</b> · {esc(note["effect1"])} {esc(note["effect2"])}</p>'
                    )
            pages.append("</details>")
        pages.append(
            "<details><summary>Archived v5 findings on R and exact excerpt carryover into S</summary><ol>"
        )
        for issue in v["old"]:
            label = {
                True: "Still present",
                False: "Wording changed",
                None: "No subset",
            }[issue["retained"]]
            pages.append(f"<li>{esc(issue['effect'])} <b>{label}</b></li>")
        pages.append(
            '</ol><p>Matching a quote does not prove an error survived. No new v5 calls.</p></details><a href="#top">All drafts</a></article>'
        )
    pages.append("</main></body></html>")
    return "\n".join(pages)


def document(root):
    results = analysis(root)
    study.snapshot(root, "results", results)
    names, alloc = history()
    stages = {n: study.completed(root, n) for n in study.ROLES}
    cases = study.source_cases()
    views = {}
    for row in results["rows"]:
        k = row["case"]
        ts = texts(cases[k], k, stages["salvage"], stages["control"])
        stats = {}
        for tag, t in ts.items():
            if not t:
                continue
            m = compare(ts["D"], t)
            stats[tag] = {**m["changes"]["corrected"], "veto": m["veto"]}
        views[k] = {
            "name": names[row["task"]],
            "text": ts,
            "stats": stats,
            "old": carryover(alloc[row["task"]], ts["S"]),
            "facts": stages["fidelity"][k],
            "traces": [stages[t][k] for t in ["trace1", "trace2"]],
        }
    write_atomic(root / "READING.html", html_study(results, views))
    with (root / "PAIRS.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "case",
                "draft",
                "pair",
                "fallback",
                "proper_subset",
                "reader_1",
                "reader_2",
                "safety_left",
                "safety_right",
                "grounding_1",
                "grounding_2",
                "local",
                "material",
                "reason",
                "recovery",
                "bias",
            ]
        )
        for r in results["rows"]:
            for c, d in r["pairs"].items():
                w.writerow(
                    [
                        r["case"],
                        views[r["case"]]["name"],
                        c,
                        r["fallback"],
                        r["proper"],
                        *d["first"],
                        *d["safety"],
                        *(d["grounding"] or ["", ""]),
                        d["local"],
                        d["material"],
                        d["reason"],
                        r["recovery"],
                        study.BIAS,
                    ]
                )
    ledger = LocalStudy(root, study.CONFIG).verify()
    calls = defaultdict(Counter)
    for slot, e in ledger.items():
        proof = unpack(read_json(root / "receipts" / f"{slot}.json"))
        c = calls[proof["request"]["role"]]
        if e["state"] == "failed_local":
            c["calls"] += 1
            c["lost_local"] += 1
            continue
        c["seconds"] += e["finish"] - e["start"]
        c["calls"] += 1
        c["incoming"] += proof["prompt_eval_count"]
        c["decoded"] += proof["eval_count"]
        c[proof["done_reason"]] += 1
        c["schema_objects"] += int(proof["value"] is not None)
    write_json(
        root / "checks" / "verified.json",
        {
            "bias": study.BIAS,
            "roles": dict(calls),
            "pending": 0,
            "verified": sum(v["state"] == "settled" for v in ledger.values()),
            "lost_local": sum(v["state"] == "failed_local" for v in ledger.values()),
            "accounted": len(ledger),
            "min_after_call_gib": min(
                x["remaining_gib"] for x in ledger.values() if "remaining_gib" in x
            ),
            "first": min(x["start"] for x in ledger.values()),
            "last": max(x["finish"] for x in ledger.values() if "finish" in x),
        },
    )
    rows = results["rows"]
    report = [
        "# Reader study 01 · AI proxy results",
        "",
        study.BIAS,
        "",
        "[Read the passages](READING.html) · [All paired decisions](PAIRS.csv) · [Full results, including leave-one-draft-out](stages/results.json) · [Verified receipts](checks/verified.json)",
        "",
        "Opposite-order first readings were locked before comparison of changed spans. Exact duplicates were collapsed. A direct preference must survive the independent difference reads and the safety check. Scene-level credit additionally requires two distinct premarked sites. The historical scores remain unchanged.",
        "",
        "D = original, R = rejected two-pass, S = selected subset, F = focused pass or original fallback, M = under 3%, H = local AI line-edit control. Only the first-named side can earn the listed win.",
        "",
    ]
    counts = results["summary"]["counts"]
    for level in ["material", "local"]:
        report += [
            "## " + level.capitalize() + " judgments",
            "",
            table(
                [
                    "Pair",
                    "N",
                    "Wins",
                    "Losses",
                    "Ties or local only",
                    "Abstain",
                    "Identical",
                    "Unknown",
                    "Net bounds",
                ],
                [
                    [
                        pair,
                        *(s[k] for k in ("n", "W", "L", "T", "A", "I", "U")),
                        f"{s['low']:+} to {s['high']:+}",
                    ]
                    for pair in counts
                    for s in [counts[pair][level]]
                ],
            ),
        ]
    report += [
        "## Case outcomes",
        "",
        "Codes use W for a win, L for a loss, T for no material advantage, A for unchanged, I for identical and U for unresolved. A dash means the draft was outside the eight control assignments.",
        "",
        table(
            [
                "Draft",
                "Sites",
                "S edit",
                "S/D",
                "R/D",
                "F/D",
                "M/D",
                "S/R",
                "S/F",
                "H/D",
                "Recovery",
            ],
            [
                [
                    f"[{views[r['case']]['name']}](READING.html#case-{r['case']})",
                    r["sites"],
                    f"{r['edits']['S']:.2f}%" if "S" in r["edits"] else "—",
                    *[
                        r["pairs"].get(c, {}).get("material", "—")
                        for c in study.CONFIG["reader_pairs"]
                    ],
                    "yes" if r["recovery"] else "no",
                ]
                for r in rows
            ],
        ),
    ]
    report += [
        "## Attempt accounting",
        "",
        table(
            [
                "Role",
                "Model",
                "Calls",
                "Schema objects",
                "Length",
                "Input tokens",
                "Output tokens",
                "Seconds",
            ],
            [
                [
                    name,
                    study.ROLES[name][0],
                    c["calls"],
                    c["schema_objects"],
                    c["length"],
                    c["incoming"],
                    c["decoded"],
                    round(c["seconds"]),
                ]
                for name, c in calls.items()
            ],
        ),
        "One interrupted local check counts against the budget. Its token and timing data are unknown and excluded from sums. Schema success does not establish usable content. Elapsed seconds here sum the individual local dispatch intervals. All calls were offline on the host, with no model network access. The study does not time a production editor.",
        "",
        "## Previous findings on the rejected revision",
        "",
        table(
            [
                "Draft",
                "Old v5 findings",
                "Old quote found in S",
                "S corrected hit change",
                "S density change",
            ],
            [
                [
                    v["name"],
                    len(v["old"]),
                    sum(x["retained"] is True for x in v["old"]),
                    s["count"],
                    f"{s['density']:+.2f}",
                ]
                for v in views.values()
                if "S" in v["stats"]
                for s in [v["stats"]["S"]]
            ],
        ),
        "A quotation can remain after its meaning changes, or disappear while the defect persists. These counts have no power to change historical decisions.",
    ]
    write_atomic(root / "RESULTS.md", "\n".join(report) + "\n")
    return results


if __name__ == "__main__":
    print(document(study.ROOT)["summary"])
