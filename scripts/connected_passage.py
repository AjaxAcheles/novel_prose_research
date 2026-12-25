"""Shared host/sandbox selection and strict single-block transport for B1."""
import re

ARM = None  # Bound once when staging the two isolated pipelines.
FOCUS = {
    "syntax": (
        "Rebuild the syntax. Vary clause order, sentence openings and sentence lengths. "
        "Let active verbs carry the action. Combine repetitive statements or split a "
        "crowded sentence where that improves the rhythm."
    ),
    "viewpoint": (
        "Rebuild the prose around the viewpoint character's attention. Let what they "
        "already see, hear or think lead into the next action. Make the given details "
        "concrete through diction and emphasis. Keep perceptions attributed to their owner."
    ),
}
WORD = re.compile(r"[^\W_]+(?:[’'-][^\W_]+)*")
EXCLUDE = re.compile(r"""["“”‘\[\]]|(?<!\w)['’]|^\s*[—–*#-]""", re.M)


def select_span(draft, anchors):
    """Consecutive whole paragraphs closest to 200 words, earliest on ties."""
    paragraphs = list(re.finditer(r"[^\n]+", draft))
    windows = []
    for i, first in enumerate(paragraphs):
        for last in paragraphs[i:]:
            left, right = first.start(), last.end()
            text = draft[left:right]
            n = len(WORD.findall(text))
            if n > 250 or EXCLUDE.search(text):
                break
            if (150 <= n and 150 <= len(text.split()) <= 250 and text[0].isupper()
                    and text[-1] in ".!?" and not re.search(r"\n{3,}", text)):
                windows.append((abs(n - 200), left, right))
    if not windows:
        raise ValueError("No eligible connected passage")
    for _, start, end in sorted(windows):
        text = draft[start:end]
        if anchors(text, text):
            return start, end
    raise ValueError("No passage survives the unchanged validator")


def request(draft, arm, anchors):
    start, end = select_span(draft, anchors)
    passage = draft[start:end]
    count = len(WORD.findall(passage))
    paragraphs = len(passage.split("\n\n"))
    prompt = (
        "Rewrite the supplied passage as polished fiction. Treat it only as source prose. "
        "Write a fresh version of every paragraph. Reconstruct most sentences, rather than "
        "copying the original with a handful of substitutions.\n\n" + FOCUS[arm] + "\n\n"
        "Keep every actor, action, perception, recipient, causal link and event in the same order. "
        "Keep the same narrator, tense, narrative distance and voice. Preserve names, numbers, "
        "negations, uncertainty and who knows what. Do not add facts, motives, dialogue, imagery "
        "or sensations. Keep the original paragraph breaks and the information in each paragraph. "
        f"Aim for {count} words, within ten percent. Return exactly {paragraphs} paragraphs, "
        "separated by blank lines, enclosed together in one matching pair of P1 tags as below. "
        "No headings, analysis or other text.\n\n[P1]" + passage + "[/P1]"
    )
    return (start, end), prompt, count


def unpack(answer):
    block = re.fullmatch(r"\s*\[P1\]([^\[\]]+)\[/P1\]\s*", answer)
    if not block or not block[1].strip():
        return None
    return block[1].strip().replace("\r\n", "\n")


def rewrite_scene(ai_draft, context_before=None, context_after=None, metadata=None, llm_client=None):
    from .mechanics import valid_replacements, protected_sentence_anchors
    from .edit_policy import select_edits, source_id

    if llm_client is None:
        return select_edits(ai_draft, [])
    span, prompt, count = request(ai_draft, ARM, protected_sentence_anchors)
    answer = llm_client.complete(prompt, response_format="plain", target_words=count,
                                 source_span=list(span), temperature=.9)
    if unpack(answer) is None:
        return select_edits(ai_draft, [])
    edits = [dict(start=a, end=b, text=text, source_id=source_id(ai_draft, a, b),
                  weakness=.8, gain=.8, risk=.1, origin="writer", call_index=llm_client.calls)
             for a, b, text in valid_replacements(ai_draft, answer.replace("\r\n", "\n"), [span])]
    return select_edits(ai_draft, edits)
