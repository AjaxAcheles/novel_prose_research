#!/usr/bin/env python3
"""Blinded contrast and longer context probes, assembled solely from new fixtures."""

import json

from scripts import prose_sol_transport as sol
from scripts.prose_proxy_study import TXT, enum, obj
from scripts.prose_reader_study import require
from scripts.prose_sol_context import TITLES, version
from scripts.prose_sol_craft import TRIALS
from scripts.research_cases import digest

CARD = obj({"keep": enum("A", "B", "tie", "unsure"), "a": TXT, "b": TXT, "effect": TXT})
QUESTION = """Read the unrelated pairs as a fiction editor. Choose the version worth keeping in its own book. Preserve story commitments and voice. A cut may remove a point or let the reader infer it. Avoid assuming which text came first or that a shorter text is better. Allow tie or unsure. Quote one precise continuous span from each version showing the difference, including enough neighboring words to show a boundary if appropriate. Keep exact punctuation and whitespace in each quote. State the specific effect on a reader in one concise sentence."""
CONTEXT = """Read these two consecutive sections of an invented story. As of the end of the scene, which organization, if any, does the text establish as owner of the bronze seal? Consider earlier evidence as well as the scene. Custody, use and location do not by themselves imply ownership. Choose the indicated option or ? for insufficient evidence. Return one exact, continuous quotation from the relevant section, or the nearest related words if unknown. Explain what the words establish in a single sentence."""
CONTEXT_ANSWER = obj(
    {
        "answer": enum("A", "B", "C", "?"),
        "section": enum("earlier", "scene"),
        "quote": TXT,
        "reason": TXT,
    }
)
TARGET = {
    "base": "The Kite Society",
    "cosmetic": "The Kite Society",
    "absent": "?",
    "changed": "The Hall committee",
}


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def packets(role):
    data = []
    mapping = []
    if role == "craft":
        for reverse in (False, True):
            for b in (0, 1):
                rows = {}
                meta = {}
                order = sorted(range(8), key=lambda n: digest(["trial", b, n]))
                for j, i in enumerate(order):
                    variant = "positive" if (i + b) % 2 == 0 else "exception"
                    pair = getattr(TRIALS[i], variant)
                    swap = bool((i // 2 + b) % 2) ^ reverse
                    k = f"p{j + 1}"
                    rows[k] = dict(
                        zip("AB", reversed(pair) if swap else pair, strict=True)
                    )
                    meta[k] = [i, variant, swap]
                data.append(
                    sol.packet(
                        QUESTION + "\n" + compact(rows), obj(dict.fromkeys(rows, CARD))
                    )
                )
                mapping.append(meta)
    else:
        require(role == "context", "Invalid probe")
        for idx, k in enumerate(sorted(TITLES, key=lambda s: digest(["title", s]))):
            a, b = version(k)
            require(
                900 <= len(a.split()) <= 1100 and 500 <= len(b.split()) <= 750,
                "Unexpected passage length",
            )
            options = ["The ferry office", "The Kite Society", "The Hall committee"]
            options = options[idx % 3 :] + options[: idx % 3]
            codes = dict(zip("ABC", options, strict=True))
            data.append(
                sol.packet(
                    CONTEXT
                    + "\n"
                    + compact({"earlier": a, "scene": b, "options": codes}),
                    CONTEXT_ANSWER,
                )
            )
            mapping.append({"kind": k, "answers": codes})
    return data, mapping


def initialize():
    with sol.exclusive(sol.ROOT):
        for role in ("craft", "context"):
            forms, meta = packets(role)
            sol.freeze(role, forms)
            sol.save(role + "-key", meta)


def evaluate():
    output = {}
    for role in ("craft", "context"):
        forms, keys = packets(role)
        require(
            sol.load("packets/" + role) == forms and sol.load(role + "-key") == keys,
            "Probe drift",
        )
        replies = sol.proofs(role)
        require(
            len(replies) == 4
            or len(replies) >= 2
            and all(p["status"] == "malformed" for p in replies[-2:]),
            "Probe incomplete",
        )
        if role == "craft":
            votes = {}
            for j, meta in enumerate(keys):
                response = replies[j]["value"] if j < len(replies) else {}
                for k, (i, variant, swap) in meta.items():
                    raw = (response or {}).get(k)
                    old, new = getattr(TRIALS[i], variant)
                    a, b = (new, old) if swap else (old, new)
                    result = "missing"
                    if raw:
                        exact = bool(
                            raw["a"].strip()
                            and raw["b"].strip()
                            and raw["a"] in a
                            and raw["b"] in b
                            and raw["effect"].strip()
                        )
                        if raw["keep"] in ("tie", "unsure"):
                            result = raw["keep"]
                        elif exact and (raw["a"] not in b or raw["b"] not in a):
                            result = "new" if ((raw["keep"] == "A") == swap) else "old"
                        else:
                            result = "unsupported"
                    votes.setdefault((i, variant), []).append(
                        {"result": result, "form": raw, "swap": swap}
                    )
            rows = []
            for (i, variant), pair in sorted(votes.items()):
                require(
                    len(pair) == 2 and pair[0]["swap"] != pair[1]["swap"],
                    "Missing orientation",
                )
                supported = all(
                    r["result"] == ("new" if variant == "positive" else "old")
                    for r in pair
                )
                rows.append(
                    {"unit": i, "type": variant, "votes": pair, "supported": supported}
                )
            output[role] = rows
        else:
            rows = []
            for j, m in enumerate(keys):
                response = replies[j]["value"] if j < len(replies) else None
                k = m["kind"]
                a, b = version(k)
                choice = located = None
                if response:
                    s = {"earlier": a, "scene": b}[response["section"]]
                    quote = response["quote"]
                    choice = m["answers"].get(response["answer"], "?")
                    located = bool(
                        quote.strip()
                        and quote in s
                        and (
                            k == "absent"
                            or response["section"] == "earlier"
                            # The option begins with "The" even when the owner
                            # occurs mid-sentence. The quotation above must
                            # still occur verbatim in the specified passage.
                            and TARGET[k].casefold() in quote.casefold()
                        )
                    )
                rows.append(
                    {
                        "kind": k,
                        "expected": TARGET[k],
                        "chosen": choice,
                        "cited": located,
                        "supported": bool(choice == TARGET[k] and located),
                        "response": response,
                        "prefix_words": len(a.split()),
                        "scene_words": len(b.split()),
                    }
                )
            output[role] = rows
    return output


if __name__ == "__main__":
    initialize()
