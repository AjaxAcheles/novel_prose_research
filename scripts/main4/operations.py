"""Opt-in zero-writer nomination operators, separate from production release."""

import re
from dataclasses import dataclass

from scripts import research_polish as old
from scripts.main4.common import require, sha

OPERATIONS = ("gloss", "pause", "verb", "summary")
RECAP = re.compile(
    r"^(?:In other words, |That is to say, |This meant that |To put it simply, )(.+)[.]$"
)
DURATION = re.compile(
    r"\b(?:for|over) ((?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve) (?:days?|weeks?|months?|years?|hours?))\b",
    re.I,
)
PAUSE = re.compile(
    r"^(?:It was|It wasn't|It was[n’']|Only |There was|There were|Inside |Instead, |Nothing |Nobody |The last )"
)
STYLE_RISK = re.compile(
    r"\b(?:exact words|recit\w*|refrain|word for word|mantra|repeat\w*|ritual|transcript|verbatim|official form|oath|password|in one breath|single line|single paragraph|without a pause)\b",
    re.I,
)
VOICE = re.compile(r"""["“”]|(?<!\w)['‘]|[’'](?!\w)""")
VERBS = (
    (r"\bmade (?:a|the) decision to\b", "decided to"),
    (r"\bmade an attempt to\b", "tried to"),
    (r"\bgave an explanation of\b", "explained"),
    (r"\bmade a careful examination of\b", "carefully examined"),
    (r"\bmade an inspection of\b", "inspected"),
    (r"\bmade an examination of\b", "examined"),
)


@dataclass(frozen=True)
class Suggestion:
    operation: str
    source: str
    start: int
    stop: int
    replacement: str
    anchor: tuple
    warnings: tuple


def paint(text, chosen):
    """Revalidate addresses against the exact draft and reject crossing splices."""
    ordered = sorted(chosen, key=lambda s: s.start)
    require(len(ordered) <= 3, "Maximum three operations")
    earlier = -1
    for s in ordered:
        require(
            s.source == sha(text) and earlier <= s.start < s.stop <= len(text),
            "Invalid or stale patch",
        )
        require(text[s.start : s.stop] != s.replacement, "Echo")
        earlier = s.stop
    out = text
    for s in reversed(ordered):
        out = out[: s.start] + s.replacement + out[s.stop :]
    require(out.strip(), "Empty reconstruction")
    return out


def propose(draft, prefix="", locks=(), *, legacy=False):
    require(type(draft) is str and draft.strip() and len(draft) < 35000, "Unsupported input")
    spans = list(old.spans(draft))
    text_hash = sha(draft)
    result = []
    for i, (a, b) in enumerate(spans):
        start, prev = spans[i - 1] if i else (a, a)
        s = draft[a:b]
        before = draft[start:prev]

        def add(kind, lo, hi, replacement, paired=False):
            warnings = []
            local = draft[start if paired else a : b]
            if any(not lock or draft.count(lock) != 1 for lock in locks):
                warnings.append("unbound_author_lock")
            if any(max(draft.find(k), lo) < min(draft.find(k) + len(k), hi) for k in locks):
                warnings.append("literal_lock")
            if (
                VOICE.search(local)
                or draft[:a].count("“") != draft[:a].count("”")
                or draft[:a].count('"') % 2
            ):
                warnings.append("possible_speech")
            if STYLE_RISK.search(prefix[-600:] + " " + draft[max(0, start - 120) : b]):
                warnings.append("intentional_presentation")
            if kind == "verb" and re.search(
                r"\b(?:almost|would|might|if|never|not|hardly|could|planned|wanted|without)\b",
                s,
                re.I,
            ):
                warnings.append("scope")
            if kind == "pause" and re.search(
                r"\b(?:said|asked|answered|replied|shouted)\b", local, re.I
            ):
                warnings.append("turn")
            if kind in ("gloss", "summary") and re.search(
                r"\b(?:I thought|because|I meant|only|until|except|unless)\b", s, re.I
            ):
                warnings.append("possibly_unique_evidence")
            result.append(
                Suggestion(
                    kind,
                    text_hash,
                    lo,
                    hi,
                    replacement,
                    (start if paired else a, b),
                    tuple(warnings),
                )
            )

        if legacy:
            if old.editable(s):
                for pat, repl in old.LEXICAL:
                    new = re.sub(pat, repl, s, count=1)
                    if old.sane(s, new):
                        add("legacy", a, b, new)
                        break
            continue
        for pat, repl in VERBS:
            m = re.search(pat, s)
            if m:
                add("verb", a + m.start(), a + m.end(), repl)
        if not i or not before or draft[prev:a] != " ":
            continue
        m = RECAP.match(s)
        if m and old.tokens(m[1]) == old.tokens(before):
            add("gloss", prev, b, "", True)
        if (
            5 <= len(before.split()) <= 50
            and 2 <= len(s.split()) <= 10
            and s.endswith(".")
            and PAUSE.match(s)
            and before.endswith(".")
        ):
            add("pause", prev, a, "\n\n", True)
        duration = DURATION.search(before)
        if duration and re.fullmatch(
            r"(?:This|That|It) (?:lasted|went on|continued) for " + re.escape(duration[1]) + r"\.",
            s,
            re.I,
        ):
            add("summary", prev, b, "", True)
    return sorted(result, key=lambda s: (s.start, s.stop, s.operation))


def choose(pool, limit, *, guard=True):
    result = []
    for x in pool:
        if guard and x.warnings:
            continue
        if all(max(c.start, x.start) >= min(c.stop, x.stop) for c in result):
            result.append(x)
        if len(result) >= limit:
            break
    return result
