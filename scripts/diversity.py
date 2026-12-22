"""Offline, draft-relative checks for repetitive editing and loss of narrative voice."""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from itertools import combinations
from statistics import mean

from scripts.prose_common import words

_QUOTE = re.compile(r'“[^”\n]*”|"[^"\n]*"|‘[^’\n]*’|(?<!\w)\'[^\'\n]+\'(?!\w)|^[ \t]*—[^\n]*', re.M)
_SENTENCE = re.compile(r'(?<=[.!?])\s+|\n+')
_FUNCTION_GROUPS = (
    frozenset("i me my mine myself we us our ours ourselves".split()),
    frozenset("he him his she her hers they them their it its".split()),
    frozenset("and but or yet so nor".split()),
    frozenset("although because if when while since unless as though before after".split()),
    frozenset("a an the this that these those".split()),
    frozenset("to in on at by of from with for into over under through between".split()),
    frozenset("is am are was were been be being has have had does do did".split()),
    frozenset("will would can could shall should may might must".split()),
    frozenset("not no never only just still even then now".split()),
)


def _narrative(text):
    return _QUOTE.sub(" ", text)


def _sentences(text):
    return [tokens for sentence in _SENTENCE.split(text) if (tokens := words(sentence.casefold()))]


def _bucket(length):
    return 0 if length <= 5 else 1 if length <= 12 else 2 if length <= 24 else 3


def _distribution(counts, size):
    total = sum(counts.values())
    return tuple(counts[i] / total if total else 0.0 for i in range(size))


def _opener(token):
    for i, group in enumerate(_FUNCTION_GROUPS):
        if token in group:
            return i
    return len(_FUNCTION_GROUPS)


def _profile(text):
    narrative = _narrative(text)
    tokens = words(narrative.casefold())
    sentences = _sentences(narrative)
    # Function-word classes are topical-vocabulary independent. Count them relative
    # to all words so both frequency and composition remain visible.
    denominator = max(1, len(tokens))
    counts = Counter(_opener(token) for token in tokens)
    function = tuple(counts[i] / denominator for i in range(len(_FUNCTION_GROUPS) + 1))
    lengths = _distribution(Counter(_bucket(len(s)) for s in sentences), 4)
    openers = _distribution(Counter(_opener(s[0]) for s in sentences), len(_FUNCTION_GROUPS) + 1)
    punctuation = tuple(min(1.0, narrative.count(mark) / denominator * 12) for mark in (",", ";", ":", "—", "?", "!"))
    quoted = sum(len(words(match.group())) for match in _QUOTE.finditer(text))
    return (function, lengths, openers, punctuation, quoted / max(1, len(words(text))))


def _distance(a, b):
    def variation(x, y):
        return sum(abs(i - j) for i, j in zip(x, y)) / 2

    return (0.35 * variation(a[0], b[0]) + 0.25 * variation(a[1], b[1])
            + 0.20 * variation(a[2], b[2]) + 0.10 * mean(abs(i - j) for i, j in zip(a[3], b[3]))
            + 0.10 * abs(a[4] - b[4]))


def _phrases(text, length=5):
    # Within sentence, outside quotations; never fabricate a phrase across a quote boundary.
    counts = Counter()
    for span in _QUOTE.split(text):
        for sentence in _sentences(span):
            counts.update(tuple(sentence[i:i + length]) for i in range(len(sentence) - length + 1))
    return counts


_FUNCTION_WORDS = frozenset().union(*_FUNCTION_GROUPS)


def _short_phrases(text):
    """Find recurrent short diction habits, excluding ubiquitous function-word chains."""
    return Counter({phrase: count for length in (2, 3, 4)
                    for phrase, count in _phrases(text, length).items()
                    if sum(word not in _FUNCTION_WORDS for word in phrase) >= 2})


def _patterns(text):
    # An invariant structural signature: opener class, length band and clause punctuation.
    counts = Counter()
    for span in _QUOTE.split(text):
        for line in _SENTENCE.split(span):
            tokens = words(line.casefold())
            if tokens:
                counts[(_opener(tokens[0]), _bucket(len(tokens)), min(2, line.count(",") + line.count(";")))] += 1
    total = sum(counts.values())
    return {key: count / total for key, count in counts.items()} if total else {}


def audit_corpus(scenes):
    """Compare candidate outputs to their own drafts; tolerate natural source repetitions.

    Each entry contains scene_id, book_id, draft, rewrite, and optional context.
    Returned diagnostics use aggregates only, so held-out text is never leaked to the proposer.
    """
    scenes = [scene for scene in scenes if len(words(scene["draft"])) >= 30 and len(words(scene["rewrite"])) >= 20]
    if not scenes:
        return {"passed": True, "score": 1.0, "voice_preservation": 1.0, "scenes": 0,
                "reasons": [], "new_shared_phrases": 0, "template_collapse": False,
                "cross_book_retention": None, "mean_voice_drift": 0.0,
                "new_shared_short_phrases": 0, "short_phrase_risk": [], "context_coverage": 0.0}
    original_counts, new_counts = Counter(), defaultdict(set)
    repeated_intrusions = 0
    pattern_support = defaultdict(set)
    originals, rewrites, drift, context_drift = [], [], [], []
    anchors, voice_penalties = [], []
    short_original, short_added = Counter(), defaultdict(dict)
    books = [scene["book_id"] for scene in scenes]
    for i, scene in enumerate(scenes):
        draft, rewrite = scene["draft"], scene["rewrite"]
        before, after = _phrases(draft), _phrases(rewrite)
        original_counts.update(before.keys())
        introduced = after - before
        for phrase, count in introduced.items():
            new_counts[phrase].add(i)
            if before[phrase] == 0 and count >= 3:
                repeated_intrusions += 1
        short_before, short_after = _short_phrases(draft), _short_phrases(rewrite)
        short_original.update(short_before.keys())
        for phrase, count in (short_after - short_before).items():
            short_added[phrase][i] = 1000 * count / max(1, len(words(rewrite)) - len(phrase) + 1)
        old_patterns, new_patterns = _patterns(draft), _patterns(rewrite)
        for pattern, share in new_patterns.items():
            if share >= .40 and share - old_patterns.get(pattern, 0.0) >= .20:
                pattern_support[pattern].add(i)
        original, revised = _profile(draft), _profile(rewrite)
        originals.append(original)
        rewrites.append(revised)
        drift.append(_distance(original, revised))
        context = scene.get("context", "")
        strong = scene.get("quality_tier") == "strong" or scene.get("human_control", False)
        if len(words(context)) >= 80 and scene.get("context_reliable", True):
            anchor = _profile(context)
            degradation = max(0.0, _distance(revised, anchor) - _distance(original, anchor))
            context_drift.append(degradation)
            voice_penalties.append(max(0., degradation - .04))
            anchors.append(original if strong else anchor)
        else:
            anchors.append(original)
        if strong:
            voice_penalties.append(max(0., drift[-1] - .06))
    shared = [indices for phrase, indices in new_counts.items()
              if len(indices) >= 3 and len({books[i] for i in indices}) >= 2 and original_counts[phrase] == 0]
    template_collapse = any(len(indices) >= max(3, math.ceil(len(scenes) / 2))
                            and len({books[i] for i in indices}) >= 2 for indices in pattern_support.values())
    cross_pairs = [(i, j) for i, j in combinations(range(len(scenes)), 2) if books[i] != books[j]]
    before_spread = mean(_distance(originals[i], originals[j]) for i, j in cross_pairs) if cross_pairs else 0.0
    after_spread = mean(_distance(rewrites[i], rewrites[j]) for i, j in cross_pairs) if cross_pairs else 0.0
    context_spread = mean(_distance(anchors[i], anchors[j]) for i, j in cross_pairs) if cross_pairs else 0.0
    retention = after_spread / before_spread if before_spread > .02 else None
    collapse = retention is not None and retention < .60 and before_spread - after_spread > .035
    severe_voice = any(d > .25 for scene, d in zip(scenes, drift)
                       if scene.get("quality_tier") == "strong" or scene.get("human_control", False))
    severe_context = (len(context_drift) >= 3 and
                      sum(d > .12 for d in context_drift) >= math.ceil(len(context_drift) / 2))
    reasons = []
    if shared:
        reasons.append("Same new five-word phrase introduced in at least three scenes across books")
    if template_collapse:
        reasons.append("Same newly dominant sentence structure across unrelated scenes")
    if collapse:
        reasons.append("Cross-book stylistic differences substantially collapsed")
    if severe_voice:
        reasons.append("Large voice drift away from a strong control")
    if severe_context:
        reasons.append("Rewrites moved substantially farther from surrounding narrative voice")
    voice = max(0.0, 1 - mean(voice_penalties) / .35) if voice_penalties else 1.0
    # Short phrases are a screening risk, rather than a blanket veto. High
    # frequency across different voices needs inspection of the actual examples.
    short = [(phrase, support) for phrase, support in short_added.items()
             if len(support) >= 3 and len({books[i] for i in support}) >= 2
             and short_original[phrase] == 0]
    # Include only counts/rates, not underlying phrases or held-out source text.
    short_risks = sorted(({"words": len(phrase), "scenes": len(support),
                           "books": len({books[i] for i in support}),
                           "mean_new_per_1000": round(mean(support.values()), 3)}
                          for phrase, support in short),
                         key=lambda risk: (risk["books"], risk["scenes"], risk["mean_new_per_1000"]),
                         reverse=True)[:10]
    diversity = max(0.0, 1 - min(.35, .035 * repeated_intrusions)
                    - min(.50, .15 * len(shared)) - (.25 if template_collapse else 0.0)
                    - (max(0.0, .85 - retention) * .6 if retention is not None else 0.0))
    return {"passed": not reasons, "score": (voice + diversity) / 2, "voice_preservation": voice,
            "scenes": len(scenes), "reasons": reasons, "new_shared_phrases": len(shared),
            "repeated_new_phrases_within_scenes": repeated_intrusions, "template_collapse": template_collapse,
            "cross_book_retention": retention, "mean_voice_drift": mean(drift),
            "mean_context_voice_drift": mean(context_drift) if context_drift else None,
            "context_coverage": len(context_drift) / len(scenes),
            "contextual_book_spread": context_spread,
            "new_shared_short_phrases": len(short), "short_phrase_risk": short_risks}
