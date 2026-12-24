"""Source-ID response recovery and conservative fidelity anchors."""
import re
from .edit_policy import tagged_blocks

def _past_suspicion(source, target):
    """License just a past causative becoming a past parenthetical.

    Compare the two clauses in their causal roles, preserving all arguments,
    negatives and ordering within each. No general tense or modal stemming.
    """
    found = re.fullmatch(
        r"(?:The fact that )?([^.!?,;]+) made (him|her|them|me|[A-Z][a-z]+) "
        r"suspect that ([^.!?,;]+)\.", source)
    if not found:
        return False
    cause, actor, claim = found.groups()
    subject = {"him": "he", "her": "she", "them": "they", "me": "I"}.get(actor, actor)
    claims = {claim, re.sub(r"^somebody\b", "someone", claim)}
    # In the parenthetical only, past suspicion scopes the perfect modal.
    for statement in tuple(claims):
        if re.fullmatch(r"(?:someone|somebody|he|she|they|[A-Z][a-z]+) had [a-z]+(?:ed|en)", statement):
            claims.add(statement.replace(" had ", " might have ", 1))
    causes = {cause}
    if re.fullmatch(r"the [a-z]+ had been [a-z]+ed again", cause):
        causes.add(cause.replace(" had been ", " was "))
    return any(target == f"{s[0].upper() + s[1:]}, {subject} suspected, because {reason}."
               for s in claims for reason in causes)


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
    if "suspect" in required and "suspected" in retained and "suspect" not in retained:
        return _past_suspicion(original, replacement)
    if not required <= retained:
        return False
    # Protect the actor sequence and polarity of qualified observations even
    # when a rewrite retains the same set of names and uncertainty words.
    names = set(re.findall(r"\b[A-Z][a-z]+\b", original)) & set(re.findall(r"\b[A-Z][a-z]+\b", replacement))
    def ordered_names(text):
        return [w for w in re.findall(r"\b[A-Z][a-z]+\b", text) if w in names]
    if ordered_names(original) != ordered_names(replacement):
        return False
    if required:
        anchors = re.compile(r"\b(?:I|he|she|they|we|you|him|her|them|me|us|not|never|no|"
                             r"before|after|then|until|first|later|\w+n['’]t)\b", re.I)
        def roles(text):
            return [m[0].casefold() for m in anchors.finditer(text)]
        if roles(original) != roles(replacement):
            return False
        if [m[0].lower() for m in qualifiers.finditer(original)] != [m[0].lower() for m in qualifiers.finditer(replacement)]:
            return False
    quantities = re.compile(r"\b(?:\d+(?:[.,]\d+)?|zero|one|two|three|four|five|six|seven|eight|nine|ten|"
                            r"eleven|twelve|hundred|thousand|million|twice|once)\b", re.I)
    return quantities.findall(original.casefold()) == quantities.findall(replacement.casefold())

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
