"""Exploratory lexical diagnostic and selection guard. Never feeds rd-quality-1."""

import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

from scripts import research_signals as legacy
from scripts.research_split import TOKEN

VERSION = "markers-lemma-1"
RULE = "stock-phrase-veto-1"
DICTIONARY = Path("/usr/share/dict/american-english")
# Exclude literal locatives, not the surrounding adjectives (e.g. "bustling").
PLACES = frozenset(
    """
room kitchen hall hallway bedroom bathroom lounge parlor cellar basement attic
balcony courtyard corridor lobby porch driveway alley alleyway door doorway
sidewalk street road square school church hospital office library shop bar
apartment house home hotel restaurant cafe café station market garden park
""".split()
)
LOCATIVES = {
    tuple(s.split())
    for s in (
        "living room",
        "dining room",
        "sitting room",
        "waiting room",
        "drawing room",
        "family room",
        "bed room",
        "coffee shop",
        "train station",
        "police station",
        "bus stop",
        "front door",
        "back door",
        "front porch",
        "kitchen table",
    )
}
# Phrases missed by the historical stop-word projection, including gapped idioms.
IDIOMS = {
    "speak volumes": r"\bspeak volume\b",
    "crack in armor": r"\bcrack(?: \w+){1,6} (?:armor|armour)\b",
    "deafening silence": r"\bdeafen silence\b",
    "eye window to soul": r"\beye(?: \w+){0,3} window(?: \w+){1,3} soul\b",
    "time stand still": r"\btime (?:seem to )?stand still\b",
    "breath held unknowingly": r"\bbreath(?: \w+){1,9} (?:know|realize)(?: \w+){1,5} hold\b",
    "heavy with things unsaid": r"\bheavy with (?:\w+ ){0,4}unsaid\b",
    "shiver down spine": r"\bshiver(?: \w+){0,4} down (?:\w+ )?spine\b",
}
IRREGULAR = {
    "spoke": "speak",
    "spoken": "speak",
    "felt": "feel",
    "left": "leave",
    "kept": "keep",
    "crept": "creep",
    "stood": "stand",
    "stole": "steal",
    "grew": "grow",
    "grown": "grow",
    "held": "hold",
    "hung": "hang",
    "ran": "run",
    "rose": "rise",
    "sank": "sink",
    "caught": "catch",
    "shook": "shake",
    "shaken": "shake",
    "clung": "cling",
    "broke": "break",
    "broken": "break",
    "lay": "lie",
    "swept": "sweep",
    "took": "take",
    "taken": "take",
    "knelt": "kneel",
    "knew": "know",
    "known": "know",
    "lit": "light",
    "drew": "draw",
    "drawn": "draw",
    "met": "meet",
    "saw": "see",
    "eyes": "eye",
    "dying": "die",
    "lying": "lie",
    "tinged": "tinge",
    "raced": "race",
    "staring": "stare",
    "stared": "stare",
    "hoped": "hope",
    "hoping": "hope",
    "using": "use",
    "used": "use",
    "faded": "fade",
    "fading": "fade",
    "gaped": "gape",
    "gaping": "gape",
    "paled": "pale",
    "paling": "pale",
}


@lru_cache(maxsize=1)
def vocabulary():
    words = DICTIONARY.read_text().splitlines()
    common = {w for w in words if w.islower()}
    proper = {w.casefold() for w in words if w.istitle()} - common
    return common, proper


@lru_cache(maxsize=16384)
def lemma(word):
    """Dictionary-constrained English inflections. No stemming across derivations."""
    if word in IRREGULAR:
        return IRREGULAR[word]
    common, _ = vocabulary()
    forms = []
    if word.endswith(("ied", "ies")):
        forms.append(word[:-3] + "y")
    if word.endswith(("ing", "ed")):
        root = word[:-3] if word.endswith("ing") else word[:-2]
        if len(root) > 2 and root[-1] == root[-2] and root[-1] not in "lsz":
            forms.append(root[:-1])
        # Prefer an attested silent-e verb when the shorter form is a noun.
        forms.extend(
            [root + "e", root]
            if root.endswith(("v", "c", "g", "at", "it", "iz", "ur"))
            else [root, root + "e"]
        )
    if word.endswith(("ches", "shes", "sses", "xes", "zes", "oes")):
        forms.append(word[:-2])
    if word.endswith("s") and not word.endswith(("ss", "us", "is")):
        forms.append(word[:-1])
    return next((w for w in forms if len(w) >= 2 and w in common), word)


@lru_cache(maxsize=1)
def normalized():
    places = {tuple(lemma(w) for w in phrase) for phrase in LOCATIVES}
    table = {}
    for phrase, weight in legacy.lexicon().items():
        key = tuple(lemma(w) for w in phrase)
        if key in places or (len(key) == 1 and key[0] in PLACES):
            continue
        table[key] = max(weight, table.get(key, 0.0))
    return table


def tokens(text):
    """Preserve proper-name tokens as boundaries instead of joining their neighbours."""
    common, proper = vocabulary()
    result = []
    for m in TOKEN.finditer(text):
        word = m[0].casefold()
        capital = m[0][0].isupper()
        initial = (
            not text[: m.start()].rstrip(' “"\n\t') or text[: m.start()].rstrip(' “"\n\t')[-1] in ".!?"
        )
        name = word in proper or (
            capital and (word not in common or not initial) and word not in legacy.STOP
        )
        result.append((m, word, None if name else lemma(word)))
    return result


def matches(text, *, corrected):
    records = tokens(text)
    table = normalized() if corrected else legacy.lexicon()
    seq = []
    for i, (m, w, base) in enumerate(records):
        if w in legacy.STOP:
            continue
        if (
            corrected
            and w in {"is", "are", "was", "were", "be", "been"}
            and i + 1 < len(records)
            and records[i + 1][1].endswith("ing")
        ):
            continue
        seq.append((m, base if corrected else w))
    for n in (1, 2, 3):
        for i in range(len(seq) - n + 1):
            chunk = seq[i : i + n]
            phrase = tuple(w for _, w in chunk)
            if phrase in table:
                yield chunk[0][0].start(), chunk[-1][0].end(), " ".join(phrase), table[phrase]
    if corrected:
        # Do not bridge punctuation when matching non-contiguous clichés.
        for sent in re.finditer(r"[^.!?;\n]+", text):
            recs = [(m, base) for m, _, base in records if sent.start() <= m.start() < sent.end()]
            line = " ".join(base or "name" for _, base in recs)
            for label, pattern in IDIOMS.items():
                for hit in re.finditer(pattern, line):
                    i = line[: hit.start()].count(" ")
                    j = i + hit[0].count(" ")
                    yield recs[i][0].start(), recs[j][0].end(), label, 1.0


def measure(text):
    n = len(TOKEN.findall(text.casefold()))
    result = {"tokens": n, "words": len(text.split())}
    for name in ("historical", "corrected"):
        hits = list(matches(text, corrected=name == "corrected"))
        counts = Counter(h[2] for h in hits)
        mass = sum(h[3] for h in hits)
        result[name] = dict(
            count=len(hits), weighted=mass, density=1000 * mass / max(1, n), phrases=dict(counts)
        )
    return result


def compare(draft, output):
    before, after = measure(draft), measure(output)
    deltas = {}
    for kind in ("historical", "corrected"):
        old, new = before[kind], after[kind]
        a, b = Counter(old["phrases"]), Counter(new["phrases"])
        deltas[kind] = dict(
            added=dict(b - a),
            removed=dict(a - b),
            count=new["count"] - old["count"],
            density=new["density"] - old["density"],
        )
    change = deltas["corrected"]
    reasons = []
    if any(" " in phrase for phrase in change["added"]):
        reasons.append("new_cliche")
    if change["count"] > 0:
        reasons.append("marker_count")
    review = (
        not reasons
        and after["tokens"] < before["tokens"]
        and change["density"] > 1e-9
        and after["corrected"]["weighted"] <= before["corrected"]["weighted"] + 1e-9
    )
    return dict(
        version=VERSION,
        rule=RULE,
        before=before,
        after=after,
        changes=deltas,
        veto=reasons,
        shorter_review=review,
    )
