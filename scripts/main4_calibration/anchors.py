"""Shadow-only anchor diagnostics. Even an unflagged replacement needs a source judgment."""

from __future__ import annotations

import re
from collections import Counter

from sandbox.edit_policy import _quote_spans
from scripts.main4 import alignment
from scripts.main4.common import require
from scripts.research_editor import anchor_match

WORD = re.compile(r"[^\W\d_]+(?:[’'\-][^\W\d_]+)*", re.UNICODE)
STARTERS = set(
    """a an the as when after before at there here but yet and or nor though still then meanwhile
now later again however perhaps maybe even no nobody nothing neither please yes why how who what if
they she he we you it i this that these those in by from to for on with without only all some so his
her its their ours my your our once suddenly finally where while instead because until""".split()
)
QUANTITY = re.compile(
    r"\b(?:\d+(?:[.,:]\d+)*(?:st|nd|rd|th)?|zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|million|billion|dozen|half|quarter|both|once|twice|thrice)\b",
    re.I,
)
NEGATIVE = re.compile(
    r"\b(?:no|nobody|nothing|never|neither|nor|without|none|nowhere|not)\b|n['’]t\b", re.I
)
QUALIFIER = re.compile(
    r"\b(?:may|might|could|should|must|would|can|will|shall|maybe|apparently|possibly|probably|likely|seem(?:s|ed|ing)?|perhaps|roughly|nearly|approximately|almost|about|around|unclear|uncertain|supposedly|[\w]+-(?:ish|looking|seeming)|suspect(?:s|ed|ing)?|imagin(?:e|es|ed|ing)|guess(?:es|ed|ing)?|assum(?:e|es|ed|ing)|believ(?:e|es|ed|ing)|think|thinks|thought)\b"
)
TIME = re.compile(
    r"\b(?:then|before|after|until|unless|because|instead|during|while|already|still|since|first|last|later|earlier|only)\b"
)
PEOPLE = re.compile(
    r"\b(?:i|me|he|him|his|she|her|hers|we|us|you|they|them|their|mine|my|ours|our|its|your)\b"
)
VERBS = re.compile(r"\b(?:is|are|was|were|am|has|have|had|did|do|does|[a-z]{3,}(?:ed|ing))\b")


def _start(text, index):
    # A word after an opening quote starts speech even within a containing sentence.
    left = text[:index].rstrip(" \t")
    if not left or left.endswith(("\n", "“", "‘")):
        return True
    if left.endswith(('"', "'")) and (len(left) == 1 or left[-2] in " \t\n,:—"):
        return True
    bare = left.rstrip("”’\"')]}").rstrip()
    return bool(
        bare
        and bare[-1] in ".!?…"
        and not re.search(r"(?:\b(?:Dr|Mr|Mrs|Ms|St|Prof)|\b[A-Z])\.$", bare)
    )


def _caps(text, known=()):
    for m in WORD.finditer(text):
        token = m[0]
        if not token[0].isupper():
            continue
        norm = token.casefold().replace("’", "'").removesuffix("'s")
        if norm == "i":
            continue
        start = _start(text, m.start())
        if start and norm in STARTERS and norm not in known:
            continue
        yield norm, m.span(), start


def _quantities(text):
    # Mask the indefinite pronoun only. Preserve literal compounds and "no one of".
    text = re.sub(r"\bno[ \t]+one\b(?![-’']|\s+of\b)", "nobody", text)
    return QUANTITY.findall(text), NEGATIVE.findall(
        text.replace("cannot", "can not").replace("n’t", " not").replace("n't", " not")
    )


def _qualifiers(text):
    expanded = re.sub(r"\b(can)not\b", r"\1 not", text)
    expanded = re.sub(
        r"\b(ca|wo|could|would|should|must)n['’]t\b",
        lambda m: {"ca": "can", "wo": "will"}.get(m[1], m[1]) + " not",
        expanded,
    )
    return QUALIFIER.findall(expanded)


def _fold(w):
    for name in ("suspect", "guess", "believ", "imagin", "assum", "seem"):
        if w.startswith(name):
            return name
    return w


def _nameshape(text, entities):
    for _, (a, b), _ in reversed(entities):
        text = text[:a] + "#" + text[b:]
    return " ".join(text.casefold().split())


def locks_intact(before, after, locks):
    """Locks must bind unique source strings, once each, in order and unsplit."""
    if not locks:
        return True
    require(
        all(isinstance(v, str) and v.strip() and before.count(v) == 1 for v in locks)
        and len(set(locks)) == len(locks),
        "Missing or ambiguous source lock",
    )
    positions = sorted((before.index(v), v) for v in locks)
    if any(after.count(v) != 1 for _, v in positions):
        return False
    starts = [after.index(v) for _, v in positions]
    if starts != sorted(starts):
        return False
    for p in alignment.atoms(before, after):
        for a, v in positions:
            if alignment.overlap(p.old, (a, a + len(v))) or a < p.old[0] == p.old[1] < a + len(v):
                return False
    return True


def inspect(before, after, *, context="", locks=()):
    """Run on the same source unit on both sides. Context can disambiguate a flag, never waive it."""
    require(
        isinstance(before, str)
        and before.strip()
        and isinstance(after, str)
        and isinstance(context, str),
        "Missing source",
    )
    hard, review = set(), set()
    legacy = anchor_match(before, after, "strict")
    if not after.strip():
        hard.add("empty")
    if not locks_intact(before, after, locks):
        hard.add("lock")
    x, y = [s.casefold() for s in (before, after)]
    (qx, nx), (qy, ny) = _quantities(x), _quantities(y)
    if qx != qy:
        hard.add("quantity")
    if nx != ny:
        # A form change can preserve a negative. Keep count changes blocking.
        if nx and len(nx) == len(ny):
            review.add("negation_form")
        else:
            hard.add("polarity")
    elif nx and x != y:
        review.add("negation_scope")
    if qx and qx == qy and x != y:
        review.add("quantity_binding")
    ox, oy = _qualifiers(x), _qualifiers(y)
    if ox != oy:
        if list(map(_fold, ox)) == list(map(_fold, oy)) or (
            legacy and "suspect" in ox and "suspected" in oy
        ):
            review.add("inflection_or_scope")
        elif not (Counter(ox) - Counter(oy)) and len(oy) > len(ox):
            # New cues can be grammatical or genuinely weaken certainty. A
            # full context review must address the uncertainty risk explicitly.
            review.add("added_qualification")
        else:
            hard.add("uncertainty")
    elif ox and x != y:
        review.add("uncertainty_scope")
    if VERBS.findall(x) != VERBS.findall(y):
        review.add("tense_or_action")
    if TIME.findall(x) != TIME.findall(y):
        if ("before" in TIME.findall(x) and "after" in TIME.findall(y)) or (
            "after" in TIME.findall(x) and "before" in TIME.findall(y)
        ):
            hard.add("chronology")
        else:
            review.add("temporal_or_logical_scope")
    if PEOPLE.findall(x) != PEOPLE.findall(y):
        review.add("pronoun_or_possession")
    context_names = {n for n, _, _ in _caps(context)}
    old = list(_caps(before, context_names))
    prior = [n for n, _, _ in old]
    new = list(_caps(after, context_names | set(prior)))
    current = [n for n, _, _ in new]
    if Counter(prior) == Counter(current) and prior != current:
        if _nameshape(before, old) == _nameshape(after, new):
            hard.add("entity_swap")
        else:
            review.add("entity_roles")
    elif prior != current:
        if Counter(prior) - Counter(current):
            review.add("entity_removed")
        for n, (a, _), _ in new:
            if n in prior:
                continue
            if n in context_names:
                review.add("context_entity")
            elif a == 0 and re.match(r"^(?:he|she|they|we|i|it|you)\b", x):
                hard.add("new_initial_actor")
            else:
                review.add("possible_entity")
    if [before[a:b] for a, b in _quote_spans(before)] != [
        after[a:b] for a, b in _quote_spans(after)
    ]:
        review.add("speech")
    if before != after and legacy is False and not (review or hard):
        review.add("legacy_divergence")
    needs = set()
    if "added_qualification" in review:
        needs.add("uncertainty")
    if "negation_form" in review:
        needs.add("negation")
    if "entity_roles" in review:
        needs.add("actor")
    return dict(
        explicit_checks=sorted(needs),
        legacy=legacy,
        action="reject"
        if hard
        else "identity"
        if before == after
        else "review"
        if review
        else "screened",
        hard=sorted(hard),
        risks=sorted(review),
        requires_fidelity=before != after,
        release=False,
    )
