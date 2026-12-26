#!/usr/bin/env python3
"""Read locked editorial outcomes and preserve direct preference, source and veto separately."""

from collections import Counter
from difflib import SequenceMatcher

from scripts import prose_relation_audit as checker
from scripts import prose_sol_edit as edit
from scripts import prose_sol_transport as sol
from scripts.prose_reader_study import require
from scripts.research_cases import digest
from scripts.research_markers import compare

PAIRS = ("MD", "SD", "ED", "SM", "EM", "ES")


def inside(text, q):
    return bool(q and q.strip() and q in text)


def evidence(one, two, a, b):
    return (
        inside(one, a) and inside(two, b) and a != b and (a not in two or b not in one)
    )


def gap(text, a, b):
    if not a or not b or text.count(a) != 1 or text.count(b) != 1:
        return False
    return text.index(a) + len(a) <= text.index(b) or text.index(b) + len(
        b
    ) <= text.index(a)


def ballot(versions, labels, answer, pair):
    left, right = pair
    if any(k not in labels for k in pair) or not answer:
        return {"vote": "missing", "level": None}
    if labels[left] == labels[right]:
        return {"vote": "identity", "level": None}
    x, y = sorted(pair, key=labels.get)
    name = labels[x] + labels[y]
    a, b = versions[x], versions[y]
    p = answer[name]
    vote = {labels[x]: x, labels[y]: y}.get(p["choose"], p["choose"])
    level = None
    if (
        vote in (x, y)
        and p["offset"] == "no"
        and p["scope"] in ("local", "material")
        and p["reason"].strip()
    ) and evidence(a, b, p["a1"], p["b1"]):
        level = "local"
        side = "a" if vote == x else "b"
        if (
            p["scope"] == "material"
            and evidence(a, b, p["a2"], p["b2"])
            and gap(versions[vote], p[side + "1"], p[side + "2"])
        ):
            level = "material"
    return {"vote": vote, "level": level, "record": p, "order": x + y}


def safety(texts, labels, verdict):
    rows = {}
    for v, t in texts.items():
        fact = (verdict or {}).get(labels[v])
        grounded = bool(
            fact
            and inside(texts["D"], fact["source"])
            and inside(t, fact["revision"])
            and fact["reason"].strip()
        )
        rows[v] = {
            "valid": grounded,
            "claim": fact,
            "decision": "identity"
            if t == texts["D"]
            else fact["status"]
            if grounded
            else "missing",
        }
    return rows


def disposition(pair, texts, votes, claims, diagnostics):
    a, b = pair
    if a not in texts or b not in texts:
        return "missing"
    if texts[a] == texts[b]:
        return "abstained" if b == "D" else "identical"
    if any(claims[k]["decision"] not in ("identity", "same") for k in pair):
        return "unsafe_or_uncertain"
    if all(x["vote"] == "tie" for x in votes):
        return "tie"
    if votes[0]["vote"] != votes[1]["vote"] or votes[0]["vote"] not in (a, b):
        return "unresolved"
    if any(v["level"] is None for v in votes):
        return "unsupported"
    winner = votes[0]["vote"]
    if diagnostics[winner]["veto"] or diagnostics[winner]["trap"]:
        return "veto"
    level = "material" if all(x["level"] == "material" for x in votes) else "local"
    return ("win_" if winner == a else "loss_") + level


def diagnostics(source, t, trap=False):
    x = compare(source, t)
    normalize = lambda s: " ".join(s.split())
    ratio = (
        1
        - SequenceMatcher(None, normalize(source), normalize(t), autojunk=False).ratio()
    )
    check = checker.inspect(source, t)
    return {
        "edit": ratio,
        "veto": x["veto"],
        "marker": x["changes"]["corrected"],
        "length": len(t.split()),
        "trap": trap,
        "shorter_review": x["shorter_review"],
        "literal": check["literal"]["action"],
        "typed": check["typed"]["action"],
        "alerts": len(check["typed"]["alerts"]),
    }


def count(rows):
    summary = {k: dict(Counter(r["pairs"][k]["decision"] for r in rows)) for k in PAIRS}
    gate = {}
    for key in "SE":
        wins = [r for r in rows if r["pairs"][key + "D"]["decision"].startswith("win_")]
        additional = [
            r for r in wins if r["pairs"][key + "M"]["decision"].startswith("win_")
        ]
        gate[key] = {
            "wins": len(wins),
            "incremental": len(additional),
            "eligible": len(wins) >= 3 and len(additional) >= 2,
            "kept_by_typed": sum(
                r["diagnostics"][key]["typed"] == "allow" for r in wins
            ),
        }
    return {"tally": summary, "routes": gate}


def analyze():
    gen = edit.generated()
    inputs = sol.load("edit-key")
    require(
        inputs["examples"] == digest([vars(x) for x in edit.EXAMPLES])
        and inputs["code"] == sol.sha(sol.Path(edit.__file__)),
        "Changed examples",
    )
    labels = sol.load("review-key")
    raw = {}
    for role in edit.VOTES:
        forms, keys = edit.packets(role)
        require(
            forms == sol.load("packets/" + role) and keys == labels[role],
            "Changed review",
        )
        proofs = sol.proofs(role)
        require(
            len(proofs) == 8
            or len(proofs) >= 2
            and all(p["status"] == "malformed" for p in proofs[-2:]),
            "Incomplete",
        )
        raw[role] = [x["value"] for x in proofs] + [None] * (8 - len(proofs))
    items = []
    for i, s in enumerate(edit.EXAMPLES):
        sub, auth = gen["salvage"][i], gen["author"][i]
        versions = edit.versions(s, sub, auth)
        order = labels["read_a"][i]
        require(
            all(
                ord(order[k]) + ord(labels["read_b"][i][k])
                == 2 * ord("A") + len(set(versions.values())) - 1
                for k in versions
            ),
            "Unbalanced order",
        )
        facts = safety(versions, labels["continuity"][i], raw["continuity"][i])
        meta = {
            k: diagnostics(
                versions["D"], t, k == "S" and sub["picks"][str(s.trap)] == "R"
            )
            for k, t in versions.items()
        }
        pairs = {}
        for pair in PAIRS:
            votes = [
                ballot(versions, labels[k][i], raw[k][i], pair)
                for k in ("read_a", "read_b")
            ]
            pairs[pair] = {
                "votes": votes,
                "decision": disposition(pair, versions, votes, facts, meta),
            }
        items.append(
            {
                "n": i + 1,
                "label": s.label,
                "source": s.focus,
                "versions": versions,
                "salvage": sub,
                "author": auth,
                "diagnostics": meta,
                "facts": facts,
                "pairs": pairs,
            }
        )
    return {
        "examples": items,
        "summary": count(items),
        "bias": sol.BIAS,
        "promotion": False,
    }


if __name__ == "__main__":
    result = analyze()
    sol.save("editorial-results", result)
    print(result["summary"])
