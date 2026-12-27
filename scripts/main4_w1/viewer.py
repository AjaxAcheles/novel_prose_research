"""Local operator view. Never load a reader profile, return or response."""

from scripts.main4_redesign.viewer import diff
from scripts.main4_w1 import papers, results
from scripts.main4_w1 import registry as g


def payload(log, audit, examples):
    cases = []
    for ex in examples:
        w = log.reg.works[ex["name"]]
        _, _, texts, marks = results.verified_inbox(log, w)
        show = {"A": w.paragraphs}
        links = {}
        for arm in "BCD":
            paragraphs = w.paragraphs
            if arm == "B":
                if w.active != "KEEP":
                    paragraphs[w.focus - 1] = w.active
            else:
                p = ex["writers"][arm]
                if p["site"]:
                    paragraphs[p["site"] - 1] = p["after"]
                i = p["attempt"]
                links[arm] = audit["rows"][i - 1] | {
                    "answer": log.results[i]["content"]["proof"]["delivery"]["raw"]
                }
            show[arm] = paragraphs
        g.require(
            all(
                "\n\n".join(z) == texts[k] and g.sha(texts[k]) == ex["versions"][k]
                for k, z in show.items()
            ),
            "Wrong visible text",
        )
        windows = []
        for i, old in enumerate(w.paragraphs):
            if i + 1 != w.focus and all(z[i] == old for z in show.values()):
                continue
            changes = {k: diff(old, v[i]) for k, v in show.items()}
            windows.append(
                {
                    "p": i + 1,
                    "left": w.paragraphs[i - 1] if i else "",
                    "right": w.paragraphs[i + 1] if i + 1 < len(w.paragraphs) else "",
                    "segments": changes,
                }
            )
        cases.append(
            {
                "title": ex["title"],
                "name": w.name,
                "intent": w.intent,
                "focus": w.focus,
                "context": w.context,
                "whole": texts,
                "hashes": ex["versions"],
                "windows": windows,
                "marks": marks,
                "receipts": links,
            }
        )
    return {"cases": cases, "total": {k: v for k, v in audit.items() if k != "rows"}}


def render(log, audit, examples):
    doc = papers.html("compare.html", payload(log, audit, examples))
    g.require(
        not any(
            tag in doc
            for tag in (
                "localStorage",
                "fetch(",
                "<form",
                "<iframe",
                "https://",
                "http://",
                "src=",
                "sendBeacon",
                "XMLHttpRequest",
                "<img",
            )
        ),
        "Unexpected state",
    )
    return doc


def emit(log, audit, examples, verify=True):
    return g.matches("COMPARE.html", render(log, audit, examples), verify)
