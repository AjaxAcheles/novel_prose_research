"""Advisory paragraph nominations. No manuscript filtering or changes."""

import re
from collections import Counter

from scripts.research_polish import STOP, tokens

FRAMES = re.compile(
    r"\b(?:the fact that|of the fact|(?:there|it) (?:was|were|is|are)|"
    r"the (?:sound|sight|feeling|idea|purpose|question) of|(?:sense|feeling|expression|degree) of|"
    r"as (?:if|though)|in (?:order to|an effort to|the process of|the direction of|the course of)|"
    r"(?:could|was able to) (?:hear|see|feel)|(?:realiz|notic|observ)ed that|"
    r"began to|started to|(?:make|makes|made) (?:a|an|the)|(?:very|quite|really|actually|rather|suddenly|particularly|completely|entirely))\b",
    re.I,
)
IGNORE = STOP | set(
    "had this what that her she his them they was were one there would did you could him with all when then from which their both now into us my me no our".split()
)
METHODS = ("longest", "echo", "frames", "combined")


def rank(text):
    result = []
    for i, p in enumerate(text.split("\n\n"), 1):
        raw = tokens(p)
        n = len(p.split())
        if n < 5:
            continue
        words = [w for w in raw if w not in IGNORE and len(w) > 2]
        repeats = sum(t in words[max(0, j - 12) : j] for j, t in enumerate(words))
        duplicate = sum(c - 1 for c in Counter(zip(words, words[1:])).values())
        echo = (repeats + 2 * duplicate) / (10 + len(words))
        frames = len(FRAMES.findall(p)) / (len(raw) + 16)
        result.append(
            {
                "paragraph": i,
                "longest": n,
                "echo": echo,
                "frames": frames,
                "combined": echo + 3 * frames,
            }
        )
    return result


def shortlist(candidates, method, budget):
    return sorted(candidates, key=lambda c: (-c[method], c["paragraph"]))[:budget]
