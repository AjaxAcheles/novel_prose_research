"""Phase 1 source-bound reconstruction with the normal Harness2 edit contract."""
from .craft import make_request
from .mechanics import valid_replacements
from .edit_policy import select_edits, source_id


def rewrite_scene(ai_draft, context_before=None, context_after=None, metadata=None, llm_client=None,
                  outline=None, revision_mode=False):
    if revision_mode:
        from .revision import request, parse
        targets, prompt, count = request(ai_draft, context_before, outline)
    else:
        targets, prompt, count = make_request(ai_draft)
    if not targets or llm_client is None:
        return select_edits(ai_draft, [])
    answer = llm_client.complete(prompt, response_format="plain", target_words=count,
                                 source_span=[0, len(ai_draft)], temperature=0.9)
    if revision_mode and parse(answer, targets)[0] != "complete":
        return select_edits(ai_draft, [])
    edits = []
    for start, end, replacement in valid_replacements(ai_draft, answer, targets):
        edits.append(dict(start=start, end=end, source_id=source_id(ai_draft,start,end),
                          text=replacement, weakness=.8, gain=.8, risk=.1,
                          origin="writer", call_index=llm_client.calls))
    return select_edits(ai_draft, edits, policy="revision" if revision_mode else "semantic")
