"""Shared span selection for fiction editors. All offsets refer to the original draft."""
from __future__ import annotations

import hashlib
import re
from collections import Counter

_WORD = re.compile(r"[^\W_]+(?:[’'-][^\W_]+)*")
# Unmatched quotation marks must never claim an arbitrary later paragraph.
# Longer continued speeches are handled explicitly below.
_QUOTE = re.compile(r'''“[^”“\n]*”|"[^"\n]*"|‘[^‘\n]*?’(?!\w)|(?<!\w)'[^\n]*?'(?!\w)''')
_LEGACY_QUOTE = re.compile(r'''“[^”]*”|"[^"]*"|‘.*?’(?!\w)|(?<!\w)'.*?'(?!\w)''', re.S)
_NUMBER = re.compile(r"\d+(?:[.:,]\d+)*")
_NEGATION = re.compile(r"\b(?:no|not|never|neither|nor|nothing|nobody|without)\b|n['’]t\b", re.I)
_MODAL = re.compile(r"\b(?:must|might|may|should|would|could|can|cannot|will|shall)\b", re.I)
_ORDER = re.compile(r"\b(?:before|after|until|unless|because|instead|despite)\b", re.I)
_ESTIMATE = re.compile(r"\b(?:roughly|about|around|perhaps|approximately|nearly|almost|some|maybe)\b", re.I)
_FIRST_PERSON = re.compile(r"\b(?:I|me|my|mine|myself|we|our|ours|ourselves|us)\b", re.I)
_BLOCK = re.compile(r"\[(P\d+)\]([^\[\]]+)\[/\1\]", re.S)
_ACTOR = re.compile(r"\b([A-Z][a-z]+|I|he|she|we|they|you|the narrator)\s+"
                    r"(suspect|think|say|ask|tell|see|notice|believe|know|realize|want|feel|"
                    r"remember|call|watch|give|follow|hit|push|help|blame|meet|trust|betray|"
                    r"said|told|saw|knew|felt|thought|gave|met)(?:s|ed|ing)?\b")
MAX_ALTERNATIVES = 64
MAX_ALTERNATIVE_CHARS = 24_000
MAX_TRACE_CHARS = 160_000


def source_id(draft, start, end):
    """Bind a proposed change to one exact occurrence in the input."""
    digest = hashlib.sha256(draft[start:end].encode()).hexdigest()
    return f"{start}:{end}:{digest}"


def tagged_blocks(reply, targets):
    """Accept only one complete [P3]...[/P3] per requested ID, in any order."""
    counts = Counter(re.findall(r"\[(P\d+)\]", reply))
    ends = Counter(re.findall(r"\[/(P\d+)\]", reply))
    for key, replacement in _BLOCK.findall(reply):
        if key in targets and counts[key] == ends[key] == 1 and replacement.strip():
            yield targets[key], replacement.strip()


def _roles(text):
    return {(actor.casefold(), verb) for actor, verb in _ACTOR.findall(text)}


def _drift(source, text):
    original, changed = _roles(source), _roles(text)
    for actor, verb in changed - original:
        if any(old_verb == verb for _, old_verb in original):
            return True
    # A fronted participle can be mistaken for a character during clause splitting.
    participle = re.match(r"([A-Z][a-z]+ed)\b[^,.]*,", source)
    if participle and any(actor == participle[1].casefold() for actor, _ in changed - original):
        return True
    if _ESTIMATE.search(source) and not _ESTIMATE.search(text):
        quantity = r"\b(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|dozen|hundred)\b"
        if re.search(_ESTIMATE.pattern + r"\s+" + quantity, source, re.I):
            return True
    return False


def _windows(text):
    tokens = _WORD.findall(text.casefold())
    return {tuple(tokens[i:i + 8]) for i in range(len(tokens) - 7)}


def _legacy_conflict(source, text):
    """Historical selector used only for replay and versioned old candidates."""
    if not text.strip():
        return "empty"
    if _WORD.findall(source.casefold()) == _WORD.findall(text.casefold()):
        return "cosmetic"
    if _LEGACY_QUOTE.findall(source) != _LEGACY_QUOTE.findall(text):
        return "dialogue"
    if _NUMBER.findall(source) != _NUMBER.findall(text):
        return "quantity"
    if _drift(source, text):
        return "story"
    if len(_NEGATION.findall(source)) != len(_NEGATION.findall(text)):
        return "polarity"
    for pattern, reason in ((_MODAL, "modality"), (_ORDER, "logic")):
        if pattern.findall(source.casefold()) != pattern.findall(text.casefold()):
            return reason
    return None


def _quote_spans(text):
    """Recognize within-paragraph dialogue and explicitly continued speech.

    A stray quotation mark may remain ambiguous but cannot consume later narration.
    """
    spans = [match.span() for match in _QUOTE.finditer(text)]
    paragraphs = list(re.finditer(r"[^\n]+", text))
    for i, paragraph in enumerate(paragraphs):
        stripped = paragraph.group().lstrip()
        if not stripped or stripped[0] not in '“"‘\'':
            continue
        opening = stripped[0]
        closing = {"“": "”", "‘": "’"}.get(opening, opening)
        start = paragraph.start() + len(paragraph.group()) - len(stripped)
        if any(left == start for left, _ in spans):
            continue
        # Traditional continued speech opens each successive paragraph again.
        for subsequent in paragraphs[i + 1:]:
            segment = subsequent.group().lstrip()
            if not segment.startswith(opening):
                break
            if closing in segment[1:]:
                offset = subsequent.start() + len(subsequent.group()) - len(segment)
                end = offset + 1 + segment[1:].index(closing) + 1
                spans.append((start, end))
                break
    # Dialogue introduced with an em dash is also a possible speaker turn.
    spans.extend(match.span() for match in re.finditer(r"(?m)^[ \t]*—[^\n]+", text))
    return sorted(set(spans))


def _semantic_flags(source, text):
    """Lexical differences are evidence to review, never proof of changed story."""
    flags = []
    if not text.strip() or _WORD.findall(source.casefold()) == _WORD.findall(text.casefold()):
        flags.append("cosmetic" if text.strip() else "deletion")
    if _QUOTE.findall(source) != _QUOTE.findall(text):
        flags.append("dialogue")
    if _NUMBER.findall(source) != _NUMBER.findall(text):
        flags.append("quantity")
    if _drift(source, text):
        flags.append("story")
    if len(_NEGATION.findall(source)) != len(_NEGATION.findall(text)):
        flags.append("polarity")
    for pattern, reason in ((_MODAL, "modality"), (_ORDER, "logic")):
        if pattern.findall(source.casefold()) != pattern.findall(text.casefold()):
            flags.append(reason)
    return flags


def _conflict(source, text):
    """Structural decision. The scene judge checks actual meaning independently."""
    if " ".join(source.split()) == " ".join(text.split()):
        return "cosmetic"
    return None


def revision_copy(draft, start, end, text):
    """Reject source reuse before computing an edit distance."""
    original = draft[start:end]
    normal = lambda s: " ".join(s.casefold().split())
    a, b = normal(original), normal(text)
    if a == b:
        return "exact_echo"
    if not b or _WORD.findall(a) == _WORD.findall(b):
        return "formatting"
    if len(a.split()) >= 3 and b.count(a) > 1:
        return "cross_span_copy"
    if b in normal(draft) or ((_windows(text) - _windows(original)) & _windows(draft)):
        return "cross_span_copy"
    return None


def select_edits(ai_draft, edits, *, policy="semantic"):
    """Splice independent alternatives and preserve diagnostic provenance.

    Each dict has start, end (exclusive), text, weakness, gain and risk. Estimate
    weakness from source defects, gain from craft improvement and risk from residual
    uncertainty, all in [0,1]. Estimates rank competing alternatives. Independent
    scene judging determines literary quality and semantic fidelity.
    Set conflict to 'story' or 'voice' only for a known violation.
    """
    if policy not in ("semantic", "legacy", "revision"):
        raise ValueError("Unknown edit policy")
    legacy = policy == "legacy"
    rejected = Counter()
    viable = []
    quote_pattern = _LEGACY_QUOTE if legacy else _QUOTE
    quotes = ([match.span() for match in quote_pattern.finditer(ai_draft)] if legacy
              else _quote_spans(ai_draft))
    first_person = _FIRST_PERSON.search(quote_pattern.sub(" ", ai_draft))
    existing = _windows(ai_draft)
    alternatives = []
    for index, edit in enumerate(edits):
        start, end, text = edit["start"], edit["end"], edit["text"]
        if (type(start) is not int or type(end) is not int or not 0 <= start < end <= len(ai_draft)
                or not isinstance(text, str)):
            raise ValueError("Expected nonempty original span offsets and replacement string")
        weakness, gain, risk = edit.get("weakness", .5), edit.get("gain", .5), edit.get("risk", 0)
        if any(type(v) not in (int, float) or not 0 <= v <= 1 for v in (weakness, gain, risk)):
            raise ValueError("Expected weakness, gain and risk in [0,1]")
        conflict = edit.get("conflict")
        if conflict and conflict not in ("story", "voice"):
            raise ValueError("Use story or voice for a known conflict")
        cuts_dialogue = any(left < start < right or left < end < right for left, right in quotes)
        original = ai_draft[start:end]
        anchor = edit.get("source_id") or source_id(ai_draft, start, end)
        flags = _semantic_flags(original, text)
        if cuts_dialogue and "dialogue" not in flags:
            flags.append("dialogue")
        if not first_person and _FIRST_PERSON.search(quote_pattern.sub(" ", text)):
            flags.append("voice")
        if (_windows(text) - _windows(original)) & existing:
            flags.append("duplicate")
        record = dict(alternative_id=f"alt-{index + 1}", start=start, end=end, source_id=anchor,
                      text=text, weakness=weakness, gain=gain, risk=risk, conflict=conflict,
                      component=edit.get("component"), origin=edit.get("origin"),
                      call_index=edit.get("call_index"), parent_id=edit.get("parent_id"), flags=flags)
        alternatives.append(record)
        reason = conflict or ("dialogue" if legacy and cuts_dialogue
                              else (_legacy_conflict if legacy else _conflict)(original, text))
        if policy == "revision":
            if not edit.get("source_id"):
                raise ValueError("Missing revision source ID")
            if revision_copy(ai_draft, start, end, text):
                reason = "duplicate"
            elif not re.search(r"""[.!?…]["'”’)]*$""", text.strip()):
                reason = "empty"
        if anchor != source_id(ai_draft, start, end):
            reason = "alignment"
        if legacy and not reason and "voice" in flags:
            reason = "voice"
        if legacy and not reason and "duplicate" in flags:
            reason = "duplicate"
        if reason:
            rejected[reason] += 1
            record.update(status="rejected", reason=reason)
            continue
        value = gain - risk + .1 * weakness
        if legacy:
            value = gain - risk - (.04 + .40 * (1 - weakness) ** 2)
        if legacy and value <= 0:
            rejected["low_gain"] += 1
            record.update(status="rejected", reason="low_gain")
            continue
        viable.append((value, record))

    selected = {}
    word_count = len(_WORD.findall(ai_draft))
    original_count = word_count
    introduced = set()
    for _, record in sorted(viable, key=lambda item: -item[0]):
        start, end, text = record["start"], record["end"], record["text"]
        if any(start < item["end"] and left < end for left, item in selected.items()):
            rejected["overlap"] += 1
            record.update(status="rejected", reason="overlap")
            continue
        novel = _windows(text) - existing
        if (legacy or policy == "revision") and novel & introduced:
            rejected["duplicate"] += 1
            record.update(status="rejected", reason="duplicate")
            continue
        if novel & introduced and "duplicate" not in record["flags"]:
            record["flags"].append("duplicate")
        revised_count = word_count + len(_WORD.findall(text)) - len(_WORD.findall(ai_draft[start:end]))
        if legacy and not .75 * original_count <= revised_count <= min(2500, 1.30 * original_count):
            rejected["scene_length"] += 1
            record.update(status="rejected", reason="scene_length")
            continue
        record.update(status="accepted", reason=None)
        selected[start] = record
        introduced.update(novel)
        word_count = revised_count

    if not legacy:
        # Check the final scene, because a longer reconstruction in one region
        # may be offset by removing redundant prose elsewhere.
        minimum, maximum = .75 * original_count, min(2500, 1.30 * original_count)
        while selected and not minimum <= word_count <= maximum:
            def change(record):
                return len(_WORD.findall(record["text"])) - len(_WORD.findall(ai_draft[record["start"]:record["end"]]))
            oversized = word_count > maximum
            candidates = [record for record in selected.values()
                          if (change(record) > 0 if oversized else change(record) < 0)]
            if not candidates:
                break
            record = min(candidates, key=lambda r: r["gain"] - r["risk"] + .1 * r["weakness"])
            word_count -= change(record)
            del selected[record["start"]]
            record.update(status="rejected", reason="scene_length")
            rejected["scene_length"] += 1

    pieces = []
    cursor = 0
    applied = []
    for start, edit in sorted(selected.items()):
        pieces.extend((ai_draft[cursor:start], edit["text"]))
        applied.append(edit)
        cursor = edit["end"]
    pieces.append(ai_draft[cursor:])
    stats = {"generated": len(selected) + sum(rejected.values()), "accepted": len(selected),
             "rejected": dict(rejected)}
    # Prefer accepted alternatives, then sample the rejected alternatives in stable order.
    trace = []
    remaining = MAX_TRACE_CHARS
    for record in [*applied, *(a for a in alternatives if a["status"] == "rejected")]:
        if len(trace) >= MAX_ALTERNATIVES:
            break
        if len(record["text"]) <= min(remaining, MAX_ALTERNATIVE_CHARS):
            trace.append(record)
            remaining -= len(record["text"])
    return {"rewritten_text": "".join(pieces), "edit_stats": stats, "applied": applied,
            "alternatives": trace}
