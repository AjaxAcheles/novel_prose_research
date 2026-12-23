"""Source-bound passage and context utilities shared by independent candidates."""
import re


def paragraph_spans(text):
    return [m.span() for m in re.finditer(r"[^\n]+(?:\n(?!\n)[^\n]+)*", text)]


def beat_span(text):
    spans = paragraph_spans(text)
    if not spans:
        return 0, len(text)
    index = min(range(len(spans)), key=lambda i: abs(spans[i][1] - spans[i][0] - 900))
    start, end = spans[index]
    if index + 1 < len(spans):
        end = spans[index + 1][1]
    return start, end


def boundary_context(draft, start, end, before="", after="", limit=150):
    left = ((before or "") + "\n" + draft[:start]).split()
    right = (draft[end:] + "\n" + (after or "")).split()
    return " ".join(left[-limit:]), " ".join(right[:limit])


def reconstruction_request(draft, span, before="", after="", metadata=None):
    start, end = span
    if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(draft):
        raise ValueError("Invalid source-bound rewrite span")
    left, right = boundary_context(draft, start, end, before, after)
    passage = draft[start:end]
    count = len(passage.split())
    prompt = ("Improve immersion, characterization, specificity and voice using existing evidence. "
              "Preserve every story beat, chronology, dialogue intent, viewpoint and facts. "
              f"Return only the complete revised passage in approximately {count} words. "
              "Preserve it if already effective.\n"
              f"Before: {left}\nAfter: {right}\nMetadata: {metadata or {}}\nDraft: {passage}")
    return prompt, count
