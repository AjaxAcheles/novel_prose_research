#!/usr/bin/env python3
"""CPU shadow audit for the verification study. Never an authority to edit or publish.

All offsets address the supplied source and candidate. No category, expected answer,
archived assessment or model label is accepted by the checker.
"""

import re
from difflib import SequenceMatcher

from scripts.prose_reader_study import require
from scripts.research_fact import NAME, OPENERS, PATTERNS, anchors

VERSION = "relation-shadow-01"
FAMILIES = (
    "actor",
    "recipient",
    "posture",
    "possession",
    "aspect",
    "motion",
    "chronology",
    "cause",
    "knowledge",
    "degree",
    "frequency",
    "uncertainty",
)
# A text-free set of checks keyed by a failure mode rather than by story or recipe.
# Each record separates the property at risk from a reason to keep a harmless edit.
MEMORY = {
    "actor": ("agent_changed", "bind_doer_to_predicate", "passive_same_roles"),
    "recipient": (
        "wrong_recipient",
        "bind_destination_to_transfer",
        "dative_reordering",
    ),
    "posture": ("state_omitted", "require_same_body_state", "locative_plus_state"),
    "possession": ("owner_changed", "bind_owner_and_item", "ownership_paraphrase"),
    "aspect": ("onset_becomes_completion", "compare_event_stage", "same_stage_synonym"),
    "motion": ("manner_omitted", "compare_path_and_pace", "same_pace_synonym"),
    "chronology": ("ordering_changed", "compare_time_relation", "same_event_time"),
    "cause": ("causation_asserted_or_lost", "compare_causal_link", "causal_paraphrase"),
    "knowledge": (
        "testimony_becomes_fact",
        "keep_attribution",
        "attributed_paraphrase",
    ),
    "degree": ("extent_or_polarity_changed", "compare_extent", "equivalent_degree"),
    "frequency": (
        "quantifier_changed",
        "bind_frequency_to_event",
        "equivalent_quantifier",
    ),
    "uncertainty": (
        "hypothesis_becomes_fact",
        "compare_modal_scope",
        "equivalent_possibility",
    ),
}
WORD = re.compile(r"[^\W_]+(?:['’][^\W_]+)*")
STOP = re.compile(r"[.?!;\n]")
# Synonyms are limited to cue comparisons. They never constitute entailment.
CUES = {
    "actor": r"i|we|he|she|they|you|someone|nobody|by|himself|herself|themselves",
    "recipient": r"hand(?:ed|s)?|giv(?:e|es|en)|gave|offer(?:ed|s)?|pass(?:ed|es)?|lend|lent|send|sent|show(?:ed|s)?|told|tell|deliver(?:ed)?|mail(?:ed)?|pay|paid|throw|threw|receiv(?:e|ed)|to|for|him|her|them|us|me",
    "posture": r"sit|sitting|sat|seated|stand|standing|stood|upright|kneel(?:t|ing|ed)?|knelt|lie|lying|lay|lain|reclin(?:ing|ed)|squat(?:ting|ted)?|crouch(?:ed|ing)?|lean(?:t|ed|ing)?|hunch(?:ed|ing)?|prone|perched",
    "possession": r"my|mine|our|ours|his|her|hers|their|theirs|your|yours|its|own(?:s|ed|er)?|belong(?:s|ed)?|borrow(?:s|ed)?|lent|lend|kept|keep|had|held|carried|[\w]+['’]s",
    "aspect": r"began|begin(?:s|ning)?|start(?:ing|ed|s)?|tried|try(?:ing)?|attempt(?:ed|ing)?|manag(?:ed|ing)|finish(?:ed|ing)?|complet(?:ed|ing)|continu(?:ed|ing)|keep|kept|still|yet|already|ready|intend(?:ed|s)?|meant|prepar(?:ed|ing)|stop(?:ped|ping)?|about to|was \w+ing|were \w+ing|set out to",
    "motion": r"walk(?:ed|ing|s)?|went|go|gone|move(?:d|s)?|ran|run(?:ning)?|rush(?:ed|ing)?|crept|creep(?:ing)?|hurri(?:ed|edly)|stroll(?:ed|ing)?|dash(?:ed|ing)?|sprint(?:ed|ing)?|limp(?:ed|ing)?|stagger(?:ed|ing)?|tiptoe(?:d)?|crawl(?:ed|ing)?|slink|slunk|backwards?|quick(?:ly)?|slow(?:ly)?|fast|swiftly|rapidly|briskly|quietly|toward[s]?|away|across|through|upstairs|downstairs",
    "chronology": r"first|second|last|after|before|until|earlier|later|once|when|soon|now|then|while|since|ago|yesterday|today|tomorrow|already|finally|still|then|at last|suddenly|immediately|later|during|eventually|dawn|dusk|midnight|noon|evening|morning|night|days?|weeks?|years?|minutes?|hours?|seconds?",
    "cause": r"because(?: of)?|since|therefore|as a result|as|so(?: that)?|thus|consequently|made|forced|caus(?:ed|es)|drove|prompt(?:ed|ing)|led to|due to|owing to|thanks to|in order to|for fear|why|despite|although|prevented",
    "knowledge": r"know(?:s|n|ing)?|knew|lear(?:ned|nt)|thought|think|believ(?:e|ed|es)|suspect(?:ed|s)?|saw|seen|see|heard|hear|told|tell|said|says|insist(?:ed|s)?|claim(?:ed|s)?|report(?:ed|s)?|whisper(?:ed|s)?|according to|notice(?:d|s)?|realiz(?:e|ed)|recogniz(?:e|ed)|discover(?:ed|s)?|rumou?r(?:ed)?|pretended|imagined|remember(?:ed|s)?|apparently",
    "degree": r"not|no|none|never|without|nothing|[\w]+n['’]t|barely|scarcely|hardly|almost|nearly|only|just|partly|partially|quite|fairly|rather|slightly|faintly|little|bit|somewhat|much|enough|more|less|most|least|entire(?:ly)?|altogether|completely|half|exactly|roughly|around|either|both|single|few|several|one|two|three|four|five|six|seven|eight|nine|ten|hundred|thousand|\d+",
    "frequency": r"(?:(?:almost|nearly|not|hardly) )?(?:each|all|every(?:one|thing|where|body)?|always|invariably|never|everyday)|without exception|once|twice|often|usually|sometimes|rarely|regularly|seldom|constantly|habitually|occasionally|daily|weekly|monthly|yearly|again|ever|repeatedly|every single",
    "uncertainty": r"may|might|must|should|could|can|perhaps|maybe|possibly|probabl[ey]|certain(?:ly)?|sure(?:ly)?|doubt(?:ed|s)?|sure|seem(?:ed|s)?|appear(?:ed|s)?|wonder(?:ed|s)?|guess(?:ed|es)?|suppos(?:e|ed)|suspect(?:ed)?|apparently|presumably|hope(?:d|s)?|fear(?:ed|s)?|wish(?:ed|es)?|whether|if|as though|as if|would|likely|unlikely|unclear|uncertain",
}
PAT = {f: re.compile(r"\b(?:" + s + r")\b", re.IGNORECASE) for f, s in CUES.items()}
EQUIVALENTS = (
    ("each", "every"),
    ("always", "invariably", "without exception"),
    ("perhaps", "maybe", "possibly"),
    ("nearly", "almost"),
    ("rarely", "seldom"),
    ("began", "started"),
    ("tried", "attempted"),
    ("because of", "owing to", "due to"),
    ("barely", "scarcely", "hardly"),
    ("quickly", "swiftly", "rapidly"),
    ("slightly", "a little"),
    ("entirely", "completely"),
    ("toward", "towards"),
    ("backward", "backwards"),
    ("among", "amongst"),
    ("while", "whilst"),
    ("beneath", "under"),
    ("until", "till"),
    ("afterward", "afterwards"),
    ("seated", "sitting"),
    ("it is", "it's"),
    ("did not", "didn't"),
    ("cannot", "can't"),
    ("could not", "couldn't"),
    ("would not", "wouldn't"),
    ("was not", "wasn't"),
    ("had not", "hadn't"),
    ("were not", "weren't"),
)
NORMAL = {w: q[0] for q in EQUIVALENTS for w in q}
ALIAS = re.compile(
    r"\b(?:"
    + "|".join(re.escape(k) for k in sorted(NORMAL, key=len, reverse=True))
    + r")\b",
    re.IGNORECASE,
)
UNIVERSAL = re.compile(
    r"\b(?:always|every|each|all|invariably|without exception|never)\b", re.IGNORECASE
)
HEDGE = re.compile(r"\b(?:nearly|almost|not|hardly)\s*$", re.IGNORECASE)
NAMES_EXCLUDE = OPENERS | {
    "Each",
    "Every",
    "Always",
    "All",
    "Because",
    "Once",
    "While",
    "Almost",
    "Some",
    "After",
    "Perhaps",
    "Before",
    "Yesterday",
    "Without",
    "Only",
    "First",
    "For",
    "From",
    "If",
    "Then",
}
DEFAULT_TYPES = {
    "names": "actor",
    "role": "actor",
    "perspective": "actor",
    "quantity": "degree",
    "polarity": "degree",
    "time": "chronology",
    "certainty": "uncertainty",
}


def norm(text):
    return text.casefold().replace("’", "'")


def canonical(text):
    return ALIAS.sub(lambda m: NORMAL[m[0]], norm(text))


def tokens(text):
    return list(WORD.finditer(text))


def span(ws, start, end):
    if start == end:
        pos = ws[start].start() if start < len(ws) else (ws[-1].end() if ws else 0)
        return [pos, pos]
    return [ws[start].start(), ws[end - 1].end()]


def window(text, lo, hi):
    """No context from the other passage. Small cue window with absolute offset."""
    a = max(0, lo - 120)
    left = max([a] + [m.end() for m in STOP.finditer(text, a, lo)])
    right = STOP.search(text, hi, min(len(text), hi + 120))
    end = right.start() if right else min(len(text), hi + 120)
    return left, end


def changes(source, candidate):
    a, b = tokens(source), tokens(candidate)
    matcher = SequenceMatcher(
        None, [norm(m[0]) for m in a], [norm(m[0]) for m in b], autojunk=False
    )
    for tag, i, j, k, l in matcher.get_opcodes():
        if tag == "equal":
            continue
        x, y = span(a, i, j), span(b, k, l)
        yield {"source": x, "revision": y}


def context_claims(text):
    """Deliberately narrow. Only direct nominal ownership assertions."""
    claims = {}
    for p in (
        r"(?P<who>[A-Z][a-z]+) (?:owns|owned) (?:the |a )?(?P<item>[a-z]+)",
        r"[Tt]he (?P<item>[a-z]+) (?:belongs|belonged) to (?P<who>[A-Z][a-z]+)",
    ):
        for m in re.finditer(p, text):
            claims[m["item"]] = (m["who"], list(m.span()))
    return claims


def inherited(context, outline, source, revision):
    earlier = {}
    for name, text in (("context_before", context), ("outline", outline)):
        for thing, (owner, at) in context_claims(text).items():
            earlier.setdefault(thing, (owner, at, name))
    old, new = map(context_claims, (source, revision))
    result = []
    for thing, (owner, at, name) in earlier.items():
        if thing not in new:
            continue
        who, loc = new[thing]
        if owner != who:
            result.append(
                {
                    "authority": name,
                    "evidence": at,
                    "revision": loc,
                    "status": "inherited"
                    if thing in old and old[thing][0] == who
                    else "introduced",
                }
            )
    return result


def values(family, text):
    return [NORMAL.get(norm(m[0]), norm(m[0])) for m in PAT[family].finditer(text)]


def scope_signature(text):
    """Distinguish a universal claim's strength and the nearby event it modifies."""
    out = []
    words = tokens(text)
    for m in UNIVERSAL.finditer(text):
        bound = [norm(w[0]) for w in words if w.start() >= m.end()][:3]
        out.append(
            [
                NORMAL.get(norm(m[0]), norm(m[0])),
                bool(HEDGE.search(text[: m.start()])),
                bound,
            ]
        )
    return out


def neighbors(text, at):
    a, b = at
    x, y = window(text, a, b)
    left, right = tokens(text[x:a]), tokens(text[b:y])
    return (
        text[x:y],
        text[a:b],
        [norm(m[0]) for m in left[-4:]],
        [norm(m[0]) for m in right[:4]],
    )


def proper(s):
    return [m[0] for m in NAME.finditer(s) if m[0] not in NAMES_EXCLUDE]


def typed_delta(before, after):
    """Retrieve from observed cues only. No family, expected span or verdict is supplied."""
    a, d, l, r = before
    b, e, p, q = after
    old, new = canonical(a), canonical(b)
    candidates = set()
    if canonical(d).strip() == canonical(e).strip() or old.split() == new.split():
        return candidates, set()
    for family, pattern in PAT.items():
        if pattern.search(d) or pattern.search(e):
            candidates.add(family)
    named = bool(proper(d) or proper(e))
    lead = " ".join(l[-3:] + p[-3:])
    around = " ".join(l + r + p + q)
    if named:
        candidates.add("actor")
        if PAT["recipient"].search(lead):
            candidates.add("recipient")
        if PAT["knowledge"].search(around):
            candidates.add("knowledge")
        if PAT["possession"].search(around):
            candidates.add("possession")
    if any(PAT["frequency"].search(s) for s in (a, b)):
        candidates.add("frequency")
    if any(PAT["degree"].search(s) for s in (d, e)) and PAT["chronology"].search(
        around
    ):
        candidates.add("chronology")
    if PAT["possession"].search(lead) and (d or e):
        candidates.add("possession")
    if PAT["recipient"].search(lead) and (d or e):
        candidates.add("recipient")
    if PAT["cause"].search(lead):
        candidates.add("cause")
    if PAT["aspect"].search(lead):
        candidates.add("aspect")
    if PAT["knowledge"].search(lead):
        candidates.add("knowledge")
    if PAT["uncertainty"].search(lead):
        candidates.add("uncertainty")
    active = set()
    for f in candidates:
        raw = values(f, d) != values(f, e)
        bound = values(f, a) != values(f, b)
        if f == "actor":
            risk = raw or (named and proper(a) != proper(b))
        elif f == "frequency":
            risk = bound or scope_signature(a) != scope_signature(b)
        elif f == "recipient":
            risk = raw or (
                bool(PAT[f].search(lead))
                and (named or bool(PAT["actor"].search(d + " " + e)))
            )
        elif f == "possession":
            risk = raw or (bool(PAT[f].search(lead)) and (named or bool(d and e)))
        elif f == "knowledge":
            risk = raw or (named and proper(a) != proper(b))
        elif f == "chronology":
            risk = raw or (
                bool(PAT["degree"].search(d + " " + e)) and bool(PAT[f].search(around))
            )
        else:
            risk = raw or bound
        if risk:
            active.add(f)
    return candidates, active


def literal_delta(source, revision, edits):
    left, right = anchors(source), anchors(revision)
    changed = {k for k in left.keys() | right.keys() if left.get(k) != right.get(k)}
    alerts = []
    for edit in edits:
        d, e = (
            s[slice(*edit[k])] for s, k in ((source, "source"), (revision, "revision"))
        )
        for key in sorted(changed):
            pattern = NAME if key == "names" else PATTERNS[key]
            if not pattern.search(d) and not pattern.search(e):
                continue
            family = DEFAULT_TYPES[key]
            if family in ("chronology", "degree") and PAT["frequency"].search(
                d + " " + e
            ):
                family = "frequency"
            alerts.append({**edit, "family": family, "key": key})
    return {
        "action": "review" if changed else "allow",
        "alerts": alerts,
        "keys": sorted(changed),
    }


def coarse(source, revision, edits):
    """An inventory reminder using the same vocabulary, with no scope bindings.

    To avoid giving the specialist an artificial advantage, credit the family
    of a changed cue to this baseline even though it has no specific lesson.
    """
    changed = {k for k in FAMILIES if values(k, source) != values(k, revision)}
    if proper(source) != proper(revision):
        changed.add("actor")
    out = []
    for edit in edits:
        a, b = source[slice(*edit["source"])], revision[slice(*edit["revision"])]
        for f in sorted(changed):
            if values(f, a) != values(f, b) or f == "actor" and proper(a) != proper(b):
                out.append({"family": f, "check": "preserve_action", **edit})
    return out


def inspect(source, revision, *, context_before="", outline=""):
    """Return shadow actions only. An unaudited substantive change goes to review."""
    require(
        all(isinstance(s, str) for s in (source, revision, context_before, outline))
        and source.strip()
        and revision.strip(),
        "Invalid projection",
    )
    if (
        max(len(tokens(s)) for s in (source, revision)) > 1800
        or len(context_before) > 20000
        or len(outline) > 10000
    ):
        raise ValueError("Oversized claim set")
    edits = list(changes(source, revision))
    literal = literal_delta(source, revision, edits)
    generic = coarse(source, revision, edits)
    prior = inherited(context_before, outline, source, revision)
    alerts = []
    retrieved = []
    for edit in edits:
        keys, active = typed_delta(
            neighbors(source, edit["source"]), neighbors(revision, edit["revision"])
        )
        for family in sorted(keys):
            retrieval = {"family": family, "check": MEMORY[family][1], **edit}
            retrieved.append(retrieval)
            if family in active:
                alerts.append(retrieval)
    for c in prior:
        if c["status"] == "introduced":
            alerts.append(
                {
                    "source": [0, 0],
                    "revision": c["revision"],
                    "family": "possession",
                    "check": "check_earlier_owner",
                }
            )
    # Keep confidence separate from a decision to refer. This conservative fallback
    # cannot count as detection, and review of a benign change counts against coverage.
    same = canonical(source).split() == canonical(revision).split()
    unchanged = source == revision
    if alerts:
        decision = (
            "block" if any(c["status"] == "introduced" for c in prior) else "review"
        )
    elif unchanged or same:
        decision = "allow"
    else:
        decision = "review"
    return {
        "literal": literal,
        "generic": {
            "action": "review" if generic or not same else "allow",
            "alerts": generic,
        },
        "typed": {
            "action": decision,
            "alerts": alerts,
            "retrieved": retrieved,
            "history": prior,
            "unlocalized": decision == "review" and not alerts,
        },
        "review_all": {"action": "allow" if unchanged else "review", "alerts": []},
        "edits": edits,
    }
