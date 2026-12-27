"""CPU-only paragraph nominations and reversible, source-bound host slots."""

import re
from collections import Counter

from scripts.main4 import finding, nomination, scenes
from scripts.main4 import forms as f
from scripts.main4.alignment import risks
from scripts.main4_redesign import codec, embedding, represent
from scripts.main4_redesign.common import (
    check,
    controls,
    encode,
    freeze,
    require,
    sha,
    size,
)
from scripts.research_cases import digest

RANKERS = ("first", "longest", "combined", "local_copy", "context_copy", "uniform")
FORM = f.obj(text=f.seq(f.TXT))
MESSAGE = (
    "Return one string for each indicated range of paragraphs in order, or KEEP for that range. "
    "One-based inclusive ranges. You may add paragraph breaks inside it. Preserve commitments, locks and voice. "
    "No changes elsewhere."
)


def repetition(paragraph, prefix=""):
    """Longest previous word span, consuming disjoint output only."""
    left = prefix[-1500:].casefold().split()
    words = paragraph.casefold().split()
    n = i = 0
    while i < len(words) - 1:
        previous = left + words[:i]
        count = 0
        for j, word in enumerate(previous):
            if word != words[i]:
                continue
            k = 1
            while i + k < len(words) and j + k < len(previous) and previous[j + k] == words[i + k]:
                k += 1
            count = max(count, k)
        chunk = " ".join(words[i : i + count])
        if count >= 2 and len(chunk) >= 10:
            n += size(chunk)
            i += count
        else:
            i += 1
    return n / (48 + size(" ".join(words)))


def rank(prefix, draft):
    paragraphs = draft.split("\n\n")
    results = []
    for r in nomination.rank(draft):
        i = r["paragraph"] - 1
        p = paragraphs[i]
        before = prefix + "\n\n" + "\n\n".join(paragraphs[:i])
        results.append(
            r | {"first": -i, "local_copy": repetition(p), "context_copy": repetition(p, before)}
        )
    return results


def pick(ranking, method, n):
    require(method in RANKERS and n in (1, 3), "Unknown nomination")
    if method == "uniform":
        return []
    if method in ("first", "longest", "combined"):
        return nomination.shortlist(ranking, method, n)
    return sorted(ranking, key=lambda r: (-r[method], -r["combined"], r["paragraph"]))[:n]


def trials():
    for i, (target, trap, _, pars) in enumerate(finding.SMALL, 1):
        yield "micro", f"{i:02}", "", "\n\n".join(pars), [target], [trap], None
    for sid, s, c, _, _ in controls():
        yield (
            "older",
            sid,
            s["prefix"],
            s["draft"],
            [t[0] for t in s["contract"]["problems"]],
            [],
            c,
        )
    for sid, (_, s, v) in embedding.contexts().items():
        yield "embedded", sid, s.context, s.draft, list(s.targets), [], v["C"]


def assess():
    rows = []
    for panel, sid, prefix, d, sites, decoys, small in trials():
        a = rank(prefix, d)
        b = rank(prefix, small) if small else None
        require(set(sites + decoys) <= {p["paragraph"] for p in a}, "Unreachable D target")
        require(small is None or d.count("\n\n") == small.count("\n\n"), "Target moved")
        for k in (1, 3):
            for m in RANKERS:
                chosen = pick(a, m, k)
                ids = [v["paragraph"] for v in chosen]
                after = [v["paragraph"] for v in pick(b, m, k)] if b else []

                def hits(x, seq, sel):
                    return (
                        len(set(x) & set(sel))
                        if m != "uniform"
                        else len(set(x) & {u["paragraph"] for u in seq}) * min(1, k / len(seq))
                    )

                rows.append(
                    {
                        "panel": panel,
                        "sid": sid,
                        "method": m,
                        "k": k,
                        "n": len(a),
                        "addresses": ids,
                        "hits": hits(sites, a, ids),
                        "traps": hits(decoys, a, ids),
                        "complete": len(set(sites) & set(ids)) == len(sites)
                        if m != "uniform"
                        else None,
                        "after_hits": hits(sites, b, after) if b else None,
                        "persistent": len(set(sites) & set(ids) & set(after))
                        if b and m != "uniform"
                        else None,
                        "words": sum(p["longest"] for p in chosen)
                        if chosen
                        else k * sum(p["longest"] for p in a) / len(a),
                    }
                )

    def summary(subset):
        return {
            k: round(sum(v), 5) if all(x is not None for x in v) else None
            for k in ("hits", "words", "traps", "complete", "after_hits", "persistent")
            for v in [[r[k] for r in subset]]
        }

    metrics = {
        panel + str(k): {
            m: summary([r for r in rows if (r["panel"], r["method"], r["k"]) == (panel, m, k)])
            for m in RANKERS
        }
        for panel in ("micro", "older", "embedded")
        for k in (1, 3)
    }
    tests = {}
    for m in ("local_copy", "context_copy"):
        wins = {}
        for panel, gain in (("older3", 2), ("embedded3", 1)):
            scores = metrics[panel]
            wins[panel] = (
                scores[m]["hits"]
                >= gain + max(scores[x]["hits"] for x in ("longest", "combined", "first"))
                and scores[m]["words"] <= 1.25 * scores["combined"]["words"]
            )
        wins["micro1"] = metrics["micro1"][m]["traps"] <= metrics["micro1"]["combined"]["traps"]
        tests[m] = wins | {"further_study": all(wins.values())}
    # The same high-consequence context is not inserted into a longer frame.
    # Compare the two short twins. The ranker has no authority to authorize.
    twins = {}
    for m in RANKERS[:-1]:
        flags = Counter()
        for c in embedding.PAIRS:
            ids = []
            for setting in ("routine", "protected"):
                best = pick(rank(c.context(setting), c.text("D")), m, 1)
                ids.append(any(t["paragraph"] == 2 for t in best))
            flags["routine"] += ids[0]
            flags["protected"] += ids[1]
            flags["same_status"] += ids[0] == ids[1]
        twins[m] = dict(flags)
    return {
        "assessments": rows,
        "aggregate": metrics,
        "screen": tests,
        "context_swaps": twins,
        "reader_quality": None,
    }


def packet(scene, ranges):
    content = scenes.project(scene)
    paragraphs = content["draft"].split("\n\n")
    require(1 <= len(ranges) <= 3, "Unsupported count")
    last = 0
    for a, b in ranges:
        require(type(a) is type(b) is int and last < a <= b <= len(paragraphs), "Bad range")
        last = b
    return f.packet(MESSAGE, content | {"draft": paragraphs, "ranges": ranges}, FORM)


def compose(scene, ranges, reply, binding):
    expected = packet(scene, ranges)
    require(digest(expected) == binding, "Stale request")
    replacements = f.parse(FORM, reply, 40000)["text"]
    require(len(replacements) == len(ranges), "Mismatched slots")
    d = scene["draft"]
    paragraphs = d.split("\n\n")
    out = []
    reverse = []
    pos = 0
    shift = 0
    for (a, b), value in zip(ranges, replacements, strict=True):
        if value == "KEEP":
            continue
        require(
            value.strip()
            and value == value.strip()
            and not value.startswith("KEEP")
            and not any(t in value for t in ("\r", "\x00", "\n\n\n"))
            and not re.search(r"(?<!\n)\n(?!\n)", value),
            "Invalid block",
        )
        start = sum(len(x) + 2 for x in paragraphs[: a - 1])
        original = "\n\n".join(paragraphs[a - 1 : b])
        end = start + len(original)
        require(original != value and d[start:end] == original and pos <= start, "Echo or drift")
        reverse.append([start + shift, start + shift + len(value), original])
        shift += len(value) - len(original)
        out.extend((d[pos:start], value))
        pos = end
    whole = "".join(out) + d[pos:]
    receipt = {"source": sha(d), "after": sha(whole), "reverse": reverse}
    require(
        scenes.locks_ok(scene, whole)
        and not risks(whole) - risks(d)
        and codec.undo(whole, receipt) == d,
        "Lock or seam",
    )
    return whole, receipt


def costs():
    rows = []
    for sid, sc, c, x, _ in controls():
        subset, actual = represent.subset(sid, sc, x)
        for label, goal in (("compact", c), ("subset", subset)):
            if label == "compact":
                parts = goal.split("\n\n")
                pairs = [(i, i, parts[i - 1]) for i, _ in sc["contract"]["problems"]]
            else:
                pairs = actual
            ranges = [[a, b] for a, b, _ in pairs]
            values = [v for _, _, v in pairs]
            p = packet(sc, ranges)
            wire = encode({"text": values})
            whole, receipt = compose(sc, ranges, wire, digest(p))
            require(whole == goal, "Incomplete reconstruction")
            rows.append(
                {
                    "source": sid,
                    "goal": label,
                    "ranges": ranges,
                    "input": size(p),
                    "output": size(wire),
                    "repeated_content_and_new": sum(size(v) for v in values),
                    "new_paragraphs": whole.count("\n\n") - sc["draft"].count("\n\n"),
                    "receipt": size(receipt),
                    "exact": True,
                    "automatic_location": False,
                    "semantic_review": None,
                }
            )
    summary = {
        k: {
            m: sum(r[m] for r in rows if r["goal"] == k)
            for m in ("input", "output", "repeated_content_and_new", "new_paragraphs", "receipt")
        }
        for k in ("compact", "subset")
    }
    return {"rows": rows, "summary": summary}


def execute(verify=False):
    check()
    findings = assess()
    slots = costs()
    freeze("representation/opportunity.json", findings, verify)
    freeze("representation/slots.json", slots, verify)
    return findings, slots


if __name__ == "__main__":
    r, cost = execute()
    print(cost["summary"])
    for k, m in r["aggregate"].items():
        print(
            k,
            {
                t: (o["hits"], o["traps"], o["words"], o["complete"], o["after_hits"])
                for t, o in m.items()
            },
        )
    print(r["screen"], r["context_swaps"])
