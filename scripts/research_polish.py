"""Small fit-only prose models and constrained variation. Also mounted in the CPU sandbox."""

import math
import re
from collections import Counter
from difflib import SequenceMatcher

TOKEN = re.compile(r"[^\W_]+")
STOP = set(
    "a an the this that of to as and but for in on at with from by is was are were be it he she they his her their its or so we i".split()
)
SENSITIVE = re.compile(
    r"\b(?:never|no|not|none|nothing|neither|nor|nobody|nowhere|without|except|hardly|merely|only|"
    r"before|after|until|while|unless|since|because|then|if|despite|either|instead|against|toward|"
    r"perhaps|maybe|probably|possibly|allegedly|apparently|almost|about|may|might|must|could|would|"
    r"should|can|will|shall|ought|always|ever|every|all|any|few|some|more|less|one|two|three|"
    r"was|were|has|have|had|is|am|are|did|do|does|seem(?:s|ed)?|suspect(?:s|ed)?|"
    r"know|knew|knows|thought|think|thinks|believe(?:s|d)?|said|says|asked|"
    r"he|she|i|they|you|we|it|his|her|its|my|our|your|their|hers|him|them|us|me|"
    r"\w+n['’]t|\w*\d\w*)\b",
    re.I,
)
END = re.compile(r"""[.!?…]+[”"’')\]]*(?=\s|$)|\n+""")
ABBR = re.compile(
    r"(?i)\b(?:mr|mrs|ms|dr|st|prof|sr|jr|gen|col|rev|capt|vs|fig|no|etc|[a-z]|[a-z]\.[a-z])\.$"
)
# A change must be an instance of one of the generator rules, not just anchor-compatible.
LEXICAL = (
    (r"made an attempt to (?=[a-z])", "tried to "),
    (r"makes an attempt to (?=[a-z])", "tries to "),
    (r"make an attempt to (?=[a-z])", "try to "),
    (r"made (?:a|the) decision to (?=[a-z])", "decided to "),
    (r"in order to (?=[a-z])", "to "),
    (r"in the vicinity of (?=the )", "near "),
    (r"for the purpose of (?=[a-z]+ing\b)", "for "),
    (r"for a brief moment\b", "for a moment"),
    (
        r"(heard|saw|felt|noticed|knew|realized|thought|believed|said) that (?=(?:he|she|they|it|I|we) (?:was|were|had|would|could|might|did|needed|wanted|knew|felt|saw)\b)",
        r"\1 ",
    ),
    (
        r"(seemed|seems|appeared|appears) to be (?=(?:odd|strange|quiet|empty|tired|angry|calm|safe|impossible|different|silent|clear|certain|unlikely)\b)",
        r"\1 ",
    ),
    (r"past history\b", "history"),
    (r"final outcome\b", "outcome"),
    (r"end result\b", "result"),
    (r"(return(?:ed|s|ing)?) back to\b", r"\1 to"),
    (r"(revert(?:ed|s|ing)?) back to\b", r"\1 to"),
    (r"whole entire\b", "entire"),
)
STOCK = (
    (
        r"dimly lit (?=room|hall|corridor|street|alley|bar|club|bathroom|office|kitchen|café|corner|space)",
        "dim ",
    ),
    (r"an unspoken (?=(?:agreement|understanding|pact|truce)\b)", "a tacit "),
    (r"a fleeting (?=glance|glimpse|moment|smile|look|thought|expression)", "a brief "),
    (
        r"a flicker of (?=(?:doubt|fear|hope|anger|recognition|amusement|surprise|interest)\b)",
        "a flash of ",
    ),
    (
        r"with a (?:mix|mixture|combination) of (fear|anger|hope|pride|joy|sadness|awe|excitement|anxiety|relief|grief|love|dread|curiosity|nervousness|amusement|surprise) and (fear|anger|hope|pride|joy|sadness|awe|excitement|anxiety|relief|grief|love|dread|curiosity|nervousness|amusement|surprise)(?=[.,;])",
        r"with both \1 and \2",
    ),
    (r"the bustling (?=street|market|city|town|station|crowd)", "the busy "),
    (r"(?:amidst) (?=the )", "amid "),
)
# Limit substitutions to grammatical constructions. Preserve scope and lexical
# aspect in reporting verbs, even when a human editor might omit the filter.
JOIN = re.compile(
    r", (and|but|yet) (he|she|they|it|we|I) (?:[a-z]+ed|was|were|felt|knew|saw|stood|took|went|had|said|could|would|did|turned|is|are|has|sees|finds|knows|feels|looks|walks|stands|takes)\b"
)
SUBORD = re.compile(
    r"\b(?:if|when|since|before|after|until|unless|while|where|though|whether|because|as|that|which|whose|who|either|neither|both|between|although|despite|once|until|only|even|nor|without|rather|than)\b",
    re.I,
)
FIN = r"(?:was|were|felt|knew|saw|stood|took|went|had|said|did|left|sat|heard|[a-z]+ed|is|are|has|sees|finds|knows|feels|looks|walks|stands|takes)"
SIMPLE = re.compile(rf"^(He|She|They|We|I|It) {FIN}\b[^,;:?!]+\.$")


def tokens(text):
    return TOKEN.findall(text.casefold())


def spans(text):
    """Stable offsets, no crossing paragraph, honorific or initial boundary."""
    start = 0
    for m in END.finditer(text):
        if m[0] == "." and ABBR.search(text[start : m.end()]):
            continue
        end = m.start() if m[0].startswith("\n") else m.end()
        a = start + len(text[start:end]) - len(text[start:end].lstrip())
        if end > a:
            yield a, end
        start = m.end()
    if text[start:].strip():
        yield start + len(text[start:]) - len(text[start:].lstrip()), len(text)


def editable(s):
    return (
        5 <= len(s.split()) <= 75
        and s[-1:] == "."
        and s[0].isupper()
        and s.count("(") == s.count(")") == 0
        and not re.search(
            r"""["“”‘\[\]{}<>#\t\\]|\s['’]|['’](?:\s|$)|https?://|\.\.|\b[A-Z]{2,}\b""",
            s,
        )
    )


def anchors(s):
    # Retain every named token in order, including the first word.
    names = [
        w
        for w in TOKEN.findall(s)
        if w[0].isupper()
        and w.lower()
        not in {
            "she",
            "he",
            "they",
            "it",
            "we",
            "i",
            "and",
            "yet",
            "but",
            "her",
            "their",
            "its",
            "his",
        }
    ]
    return names, [x.casefold() for x in SENSITIVE.findall(s)]


def sane(a, b):
    if a == b or not 0.78 <= len(b.split()) / max(1, len(a.split())) <= 1.16:
        return False

    # Check past-tense inflections, mapping only sanctioned finite reductions.
    def past(s):
        normalize = {"tried": "made", "decided": "made"}
        return [
            normalize.get(w, w)
            for w in tokens(s)
            if w.endswith("ed") or w in PAST or w == "made"
        ]

    if anchors(a) != anchors(b) or past(a) != past(b) or a[-1:] != b[-1:]:
        return False
    return not re.search(
        r"\b(?:tried|tries|decided|attempted) (?:stay|stand|leave|reach|keep|go|hold|see|remain|be)\b|\b(?:a a|an a|the the|to to|and and)\b|\s[,.]|[,.]{2}|\b(?:to|a|an|the|and|but)\.",
        b,
        re.I,
    )


def probability(fit, x):
    z = fit["intercept"] + sum(b * v for b, v in zip(fit["coef"], x, strict=True))
    return 1 / (1 + math.exp(-min(30, max(-30, z))))


def overlap(x, y, n):
    def bag(z):
        return Counter(zip(*(z[i:] for i in range(n))))

    return 2 * sum((bag(x) & bag(y)).values()) / max(1, len(x) + len(y) - 2 * n + 2)


def pair_features(a, b):
    x, y = tokens(a), tokens(b)
    common = set(x) & set(y)
    # Match occurrences in order, so swapping two names or numbers isn't
    # equivalent to adding a harmless adjective.
    positions = {}
    for i, w in enumerate(y):
        positions.setdefault(w, []).append(i)
    loc = [positions[w].pop(0) for w in x if positions.get(w)]
    switches = sum(i > j for i, j in zip(loc, loc[1:]))
    return [
        overlap(x, y, 1),
        overlap(x, y, 2),
        overlap(x, y, 3),
        SequenceMatcher(None, x, y, autojunk=False).ratio(),
        switches / max(1, len(loc)),
        len(common) / max(1, len(set(x + y))),
        abs(len(x) - len(y)) / max(1, len(x) + len(y)),
        float(anchors(a)[0] == anchors(b)[0]),
        float(anchors(a)[1] == anchors(b)[1]),
        float(x == y),
        float(switches == 0),
    ]


def style(s, model):
    seq = tokens(s)
    n = max(1, len(seq))
    reduced = [w for w in seq if w not in model["stop"]]
    markers = sum(
        model["weights"].get(" ".join(z), 0.0)
        for k in (1, 2, 3)
        for z in zip(*(reduced[i:] for i in range(k)))
    )
    j = 0
    for k in (1, 2, 3):
        j += sum(
            model["mined"].get(" ".join(z), 0.0)
            for z in zip(*(seq[i:] for i in range(k)))
        )
    return [
        n / 25,
        len(set(seq)) / n,
        markers / n,
        j / n,
        sum(w.endswith("ly") for w in seq) / n,
        s.count(",") / n,
        s.count("—") / n,
        sum(w.endswith("ing") for w in seq) / n,
        sum(
            w
            in {
                "felt",
                "realized",
                "noticed",
                "saw",
                "knew",
                "seemed",
                "was",
                "were",
                "that",
                "as",
            }
            for w in seq
        )
        / n,
        sum(len(w) > 7 for w in seq) / n,
        len(re.findall(r", [a-z]+ing\b", s)) / n,
        sum(w in STOP for w in seq) / n,
        len(seq) / max(1, len(list(spans(s)))) / 25,
    ]


def change_features(a, b, model):
    x, y = style(a, model), style(b, model)
    return [j - i for i, j in zip(x, y)] + [
        y[0] / x[0],
        abs(y[0] / x[0] - 1),
        x[2],
        x[3],
        float(x[2] > y[2]),
        float(y[2] > x[2]),
        probability(model["weak"], y) - probability(model["weak"], x),
    ]


def narration(text):
    """Do not let the middle of a multi-sentence quotation become a target."""
    quoted = False
    for a, b in spans(text):
        s = text[a:b]
        inside = quoted
        for m in re.finditer(r"""[“”"]|(?<!\w)['‘]|[’'](?!\w)""", s):
            t = m[0]
            if t in "“‘":
                quoted = True
            elif t in "”’":
                quoted = False
            elif t == '"' or quoted or m.start() == 0:
                quoted = not quoted
        if not inside and not quoted and editable(s):
            yield a, b


def rank(text, model):
    """Rank complete sentences over the entire draft, preserving offsets for splicing."""
    items = list(narration(text))
    ranked = []
    for i, (a, b) in enumerate(items):
        s = text[a:b]
        x = style(s, model)
        opening = tokens(s)[:2]
        repeated = sum(
            tokens(text[c:d])[:2] == opening for c, d in items[max(0, i - 2) : i]
        )
        # Combine learned pre-edit probability with marker excess and local cadence.
        score = (
            probability(model["weak"], x)
            + min(0.45, 4 * x[2])
            + min(0.25, 2 * x[3])
            + 0.12 * repeated
        )
        if 8 <= len(s.split()) <= 65:
            ranked.append((score, a, b))
    ranked.sort(key=lambda z: (-z[0], z[1]))
    return sorted((a, b) for score, a, b in ranked[: min(8, (len(ranked) + 1) // 2)])


def cadence(s):
    """Split only coordinated finite clauses. Retain connective, subject and order."""
    if (
        len(tokens(s)) < 16
        or SUBORD.search(s.split(", ")[0])
        or s.count(",") != 1
        or re.search("[;:—]", s)
    ):
        return s
    m = JOIN.search(s)
    if m and min(len(tokens(s[: m.start()])), len(tokens(s[m.start() :]))) >= 4:
        return s[: m.start()] + ". " + m[1].capitalize() + s[m.end(1) :]
    return s


PLURAL = {
    "hands",
    "eyes",
    "feet",
    "thoughts",
    "fingers",
    "lips",
    "shoulders",
    "voices",
    "arms",
    "legs",
    "steps",
    "knees",
    "words",
    "cheeks",
    "tears",
    "heels",
    "shoes",
    "boots",
    "movements",
    "worries",
    "memories",
    "giggles",
    "faces",
    "wings",
    "nerves",
}
ABS = re.compile(
    r", ((?:his|her|their|its) (?:[a-z]+ )?(?:"
    + "|".join(sorted(PLURAL))
    + r"|voice|heart|hand|head|gaze|attention|face|mind|frame|breath|smile|body|coffee|chest|"
    r"stomach|grip|hair|expression|jaw|blood|presence|laughter|shadow|skin|tail|arm|nose|pulse|"
    r"foot|back|brow|soul|spirit|mouth|throat|step|life|scent|chin|tone|name|dress|sound|"
    r"weight|silence|reflection|light|world|neck|pain|focus|fist)) "
    r"((?:slowly |still |already |almost |now )?(?:trembling|shaking|pounding|racing|"
    r"beating|hovering|resting|waiting|hanging|ringing|shining|working|aching|"
    r"clutching|tightening|holding|moving|reaching|dropping|swinging|echoing|"
    r"darting|burning|falling|searching|rising|fading|tracing|throbbing|"
    r"clenching|drumming|growing|watering|streaming|following|fixed|tight|pale|"
    r"blank|unread|narrowed|locked|closed|open|clenched|folded|wide|full|heavy|bent|"
    r"lost|twisted|empty|low|drawn|cold|warm|dark|silent|bright|red|shut|quiet)\b[^,;:.?!]*)\.$"
)
PRESENT = set(
    "is are sees finds knows feels looks walks stands takes listens hears "
    "holds grips watches waits steps runs moves tries thinks stares rests smiles "
    "turns glances pauses sits leaves approaches nods keeps notices leans smiles "
    "says reaches continues wonders smiles hesitates raises carries reads writes "
    "breathes opens closes looks speaks follows makes drives stops remains seems".split()
)
PAST = set(
    "was were saw found knew felt stood took went said left sat heard held kept ran came "
    "sank lay fell broke woke grew rose drew wrote gave threw caught knelt bent froze "
    "leapt spoke drove shook".split()
)
BLOCK = re.compile(
    r"\b(?:has|had|have|did|will|would|could|might|must|can|may|should|"
    r"never|not|no|if|unless|while|when|because|yet|although|but|though|"
    r"before|after|until|then|as|which|whom|that|once|since|without|who|"
    r"despite|perhaps|maybe|nor|either|neither|seems?|seemed|almost|only|"
    r"hardly|or|instead|every|always|sometimes|usually|often)\b|n['’]t\b",
    re.I,
)


def absolute(s):
    """Give an existing descriptive absolute its own finite clause, retaining aspect."""
    if s.count(",") != 1 or re.search("[;:—]", s) or not 8 <= len(tokens(s)) <= 48:
        return s
    match = ABS.search(s)
    if not match:
        return s
    main = s[: match.start()]
    if BLOCK.search(main) or re.search(r"\b(?:and|to be)\b", main) or main.count("."):
        return s
    terms = tokens(main)
    if len(terms) < 2 or terms[0] in {
        "in",
        "by",
        "for",
        "to",
        "during",
        "on",
        "under",
        "with",
        "at",
        "since",
    }:
        return s
    # Ignore participles before the head noun when a determiner begins the clause.
    begin = (
        2
        if terms[0] in {"a", "an", "the", "his", "her", "their", "its", "our", "my"}
        else 1
    )
    candidates = [t for t in terms[begin:6] if t in PRESENT | PAST or t.endswith("ed")]
    if len(candidates) != 1:
        return s
    verb = candidates[0]
    if (
        verb.endswith("ed")
        and verb not in PAST
        and not re.search(
            r"^(?:[A-Z][a-z]+(?: [A-Z][a-z]+)?|I) (?:[a-z]+ly )?" + verb + r"\b", main
        )
    ):
        return s
    plural = match[1].split()[-1] in PLURAL
    auxiliary = (("is", "are") if verb in PRESENT else ("was", "were"))[plural]
    return main + "; " + match[1] + " " + auxiliary + " " + match[2] + "."


def transition(s):
    """Condense an explicitly adversative sentence opening. Never touch 'however much'."""
    return re.sub(
        r"^However, (?=(?:he|she|they|it|we|the|this|these|there|such|I|its|his|her|their|a|an)\b)",
        "But ",
        s,
    )


def front(s):
    """Move an intact simultaneous adjunct only with a uniquely bound pronoun subject."""
    if s.count(",") != 1 or BLOCK.search(s) or re.search("[;:—]", s):
        return s
    match = re.fullmatch(
        r"(She|He|They|We|I) (.+), ((?:trying|looking|searching|hoping|"
        r"holding|wearing|carrying|staring|listening|thinking|waiting|shaking|"
        r"wishing|wondering|watching|clutching|sitting|walking|standing|smiling|"
        r"fighting|struggling|keeping|remembering|reading|feeling|avoiding|"
        r"wanting|using|seeking|considering|frowning|wincing|taking|sensing) [a-z][^.!?]+)\.",
        s,
    )
    if not match:
        return s
    subject, action, adjunct = match.groups()
    if not 3 <= len(adjunct.split()) <= 13 or not 3 <= len(action.split()) <= 18:
        return s
    verb = action.split()[0]
    if verb not in PRESENT | PAST and not verb.endswith("ed"):
        return s
    if verb in {
        "felt",
        "feels",
        "wanted",
        "saw",
        "heard",
        "watched",
        "found",
        "knew",
        "thought",
        "told",
        "said",
        "asked",
        "considered",
    }:
        return s
    if re.search(
        r"\b(?:and|him|us|them|you|we|they|she|he|her|me|I)\b|[A-Z]",
        action + " " + adjunct,
    ):
        return s
    return (
        adjunct.capitalize()
        + ", "
        + (subject if subject == "I" else subject.lower())
        + " "
        + action
        + "."
    )


def valid(a, b, mechanism):
    if mechanism == "transition":
        return b != a and transition(a) == b and anchors(a[9:]) == anchors(b[4:])
    if mechanism == "front":
        return (
            b != a
            and front(a) == b
            and Counter(tokens(a)) == Counter(tokens(b))
            and anchors(a)[1] == anchors(b)[1]
        )
    if mechanism == "absolute":
        m = ABS.search(a)
        if not m or b == a or absolute(a) != b:
            return False
        # Proof by reversing the sole authorized finite-verb insertion.
        restored = re.sub(
            r"; " + re.escape(m[1]) + r" (?:was|were|is|are) ",
            ", " + m[1] + " ",
            b,
            count=1,
        )
        return restored == a
    return sane(a, b)


def rewrite_lexical(s, model, stock):
    for pattern, replacement in LEXICAL:
        s = re.sub(r"\b" + pattern, replacement, s)
    if stock:
        for pattern, replacement in STOCK:

            def apply(m):
                seq = tokens(m[0])
                if not any(
                    " ".join(x) in model["mined"]
                    for n in (1, 2, 3)
                    for x in zip(*(seq[i:] for i in range(n)))
                ):
                    return m[0]
                return m.expand(replacement)

            s = re.sub(r"\b" + pattern, apply, s)
    return s


def candidates(text, model):
    """Return nonoverlapping primitive choices. The host chooses passage variants."""
    places = list(narration(text))
    for pos, (a, b) in enumerate(places):
        s = text[a:b]
        variants = {
            "clean": rewrite_lexical(s, model, False),
            "diction": rewrite_lexical(s, model, True),
            "split": cadence(s),
            "absolute": absolute(s),
            "front": front(s),
            "transition": transition(s),
        }
        if s != variants["clean"] and not sane(s, variants["clean"]):
            # A full set of contractions might over-shorten the sentence.
            for pattern, replacement in LEXICAL:
                partial = re.sub(r"\b" + pattern, replacement, s, count=1)
                if sane(s, partial):
                    variants["clean"] = partial
                    break
        seen = {s}
        for kind, t in variants.items():
            if t not in seen:
                seen.add(t)
                yield a, b, t, kind
        if pos + 1 < len(places) and SIMPLE.match(s) and len(tokens(s)) <= 9:
            c, d = places[pos + 1]
            nxt = text[c:d]
            if (
                text[b:c] == " "
                and SIMPLE.match(nxt)
                and len(tokens(nxt)) <= 9
                and s.split()[0] == nxt.split()[0]
                and s != nxt
                and not SUBORD.search(s + " " + nxt)
            ):
                yield (
                    a,
                    d,
                    s[:-1]
                    + ", and "
                    + (nxt if nxt.startswith("I ") else nxt[0].lower() + nxt[1:]),
                    "fusion",
                )


def propose(text, model):
    """Filter independently of WQRM. Track generated, refused and accepted opportunities."""
    items = []
    veto = Counter()
    for a, b, t, k in candidates(text, model):
        s = text[a:b]
        if not valid(s, t, k):
            veto["grammar_or_anchor"] += 1
            continue
        sem = probability(model["semantic"], pair_features(s, t))
        if sem < 0.5:
            veto["paws"] += 1
            continue
        accept = probability(model["accept"], change_features(s, t, model))
        items.append([a, b, t, k, round(accept, 6), round(sem, 6)])
    return dict(items=items, veto=dict(veto))


def splice(text, items):
    out = []
    last = 0
    for a, b, t, *_ in sorted(items):
        if not last <= a < b <= len(text):
            raise ValueError("Overlapping patches")
        out.extend([text[last:a], t])
        last = b
    return "".join(out) + text[last:]


def variants(text, items):
    """Bounded deterministic beam. Each variant keeps a different kind of local evidence."""
    arms = {}
    for method, allowed in {
        "clean": {"clean"},
        "diction": {"clean", "diction"},
        "rhythm": {"split", "fusion", "absolute", "front", "transition"},
        "classifier": {
            "clean",
            "diction",
            "split",
            "fusion",
            "absolute",
            "front",
            "transition",
        },
        "combined": {
            "clean",
            "diction",
            "split",
            "fusion",
            "absolute",
            "front",
            "transition",
        },
    }.items():
        selected = []
        for item in sorted(
            items,
            key=lambda x: (
                -x[4] if method == "classifier" else 0,
                x[0],
                0 if x[3] == "diction" else 1,
                x[1],
            ),
        ):
            a, b, t, k, prob, sem = item
            if k not in allowed or method == "classifier" and prob < 0.5:
                continue
            if any(a < y and x < b for x, y, *_ in selected):
                continue
            selected.append(item)
        arms[method] = selected
    return arms


def apply(view, model):
    draft = view["draft"]
    action = view["action"]
    if action == "rank":
        return rank(draft, model)
    options = propose(draft, model)
    if action == "bundle":
        return options
    if action == "rewrite":
        return splice(draft, variants(draft, options["items"])[view["method"]])
    raise ValueError("Unknown CPU action")
