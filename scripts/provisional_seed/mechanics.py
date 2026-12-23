"""Source-ID response recovery and conservative fidelity anchors."""
import re
from .edit_policy import tagged_blocks

def protected_sentence_anchors(original, replacement):
    """Reject new proper-name tokens and lost explicitly qualified observations."""
    def proper_tokens(text):
        tokens = list(re.finditer(r"\b[A-Z][a-z]+(?:['’]s)?\b", text))
        return {match[0].casefold() for match in tokens if match.start() > 0}
    original_words = set(re.findall(r"\b[\w’'-]+\b", original.casefold()))
    if any(name not in original_words for name in proper_tokens(replacement)):
        return False
    replacement_words = set(re.findall(r"\b[\w’'-]+\b", replacement.casefold()))
    if any(name not in replacement_words for name in proper_tokens(original)):
        return False
    qualifiers = re.compile(
        r"\b(?:[a-z]+-(?:looking|seeming|ish)|apparently|seem(?:s|ed|ing)?|"
        r"may|might|could|possibly|probably|perhaps|likely|supposedly|almost|approximately|"
        r"around|roughly|about|uncertain|unclear|suspect(?:s|ed|ing)?|"
        r"imagine(?:s|d)?|guess(?:es|ed)?|assume(?:s|d)?|believe(?:s|d)?)\b", re.I)
    required = {m[0].casefold() for m in qualifiers.finditer(original)}
    retained = {m[0].casefold() for m in qualifiers.finditer(replacement)}
    return required <= retained

def valid_replacements(source, response, spans):
    targets={f"P{i+1}": (a,b) for i,(a,b) in enumerate(spans)}
    replacements=list(tagged_blocks(response,targets))
    if not replacements:
        # A separate one-line-per-ID protocol is unambiguous when every line
        # contains one unique original ID, with no extra untagged material.
        lines=[line.strip() for line in response.splitlines() if line.strip()]
        matches=[re.fullmatch(r"\[(P\d+)\]([^\[\]]+)",line) for line in lines]
        if all(matches) and len(matches)==len(targets):
            keys=[match[1] for match in matches]
            if len(set(keys))==len(keys) and set(keys)==set(targets):
                replacements=[(targets[match[1]],match[2].strip()) for match in matches]
    if targets and not replacements:
        raise ValueError("No complete, uniquely source-bound sentence responses")
    accepted = []
    for (start,end),replacement in sorted(replacements,key=lambda item: item[0][0]):
        original=source[start:end]
        if not .70 <= len(replacement.split()) / max(1,len(original.split())) <= 1.30:
            continue
        if re.findall(r"\b\d+(?:[.,]\d+)?\b",original) != re.findall(r"\b\d+(?:[.,]\d+)?\b",replacement):
            continue
        if not protected_sentence_anchors(original, replacement):
            continue
        accepted.append((start,end,replacement))
    return accepted
