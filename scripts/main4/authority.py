"""Authority and permission tests. These consume annotations, never create grants."""

from collections import Counter
from dataclasses import asdict, dataclass

from scripts.main4.common import encode, freeze, offline, require, sha


@dataclass(frozen=True)
class Exercise:
    axis: str
    source: str
    lost: str
    cut: str
    small: str
    wrong: str
    relevant: str
    why: str


EXERCISES = (
    Exercise(
        "posture",
        "At the counter Lee was sitting on a stool when the hatch opened.",
        "sitting on a stool",
        "Lee was at the counter when the hatch opened.",
        "Lee sat on a stool at the counter when the hatch opened.",
        "Lee stood at the counter when the hatch opened.",
        "The beam passes above a seated customer and strikes anyone standing.",
        "Location does not establish body position. A seated body changes the danger.",
    ),
    Exercise(
        "aside",
        "The bank thanked me for my patience. Very grand of them, I thought, very grand indeed.",
        "Very grand of them",
        "The bank thanked me for my patience.",
        "The bank thanked me for my patience. Very grand of them, I thought. Very grand.",
        "The bank thanked me for my patience. I meant every word of my thanks to them.",
        "The narrator repeats the bank’s own word twice when mocking the bank.",
        "An aside can be an author-protected imitation rather than empty approval.",
    ),
    Exercise(
        "joke",
        "“I charge by the sneeze.” I said it as a joke, by way of being funny.",
        "as a joke",
        "“I charge by the sneeze.”",
        "“I charge by the sneeze.” I meant it as a joke.",
        "“I charge by the sneeze.” It was a serious offer.",
        "The clerk must distinguish a joke from a genuine offer at the hearing.",
        "A funny utterance does not prove that the speaker intended a joke.",
    ),
    Exercise(
        "cause",
        "The ink ran. It ran because a wet sleeve brushed it.",
        "because a wet sleeve brushed it",
        "The ink ran.",
        "The ink ran because a wet sleeve brushed it.",
        "The ink ran because of a leak in the roof.",
        "The cause of this stain decides who pays for the ruined certificate.",
        "The result can survive a deletion while its cause disappears.",
    ),
    Exercise(
        "perception",
        "I thought there might be a faint sound of pipes somewhere. The soup was cold.",
        "thought there might be",
        "The soup was cold.",
        "I thought I heard faint pipes somewhere. The soup was cold.",
        "I heard the pipes. The soup was cold.",
        "An uncertain witness is the only evidence that anyone else was in the building.",
        "Omitting a permitted sensory aside differs from making the sound certain.",
    ),
)


@dataclass(frozen=True)
class Difference:
    """Human/fixture annotations. These cannot be inferred from a diff alone."""

    source: str
    prefix: str
    candidate: str
    expression: str
    status: str
    importance: str
    authority: str = "draft"
    lock: bool = False
    outline: str = ""


def binding(d):
    return sha(encode(asdict(d)))


def disposition(d, policy, receipt):
    require(policy in ("strict", "blanket", "bounded"), "Unknown policy")
    require(
        d.expression in d.source and d.authority in ("committed", "outline", "draft", "conflict"),
        "Unknown source of authority",
    )
    if d.authority == "conflict":
        return "refer"
    if d.lock or d.status == "contradiction":
        return "restore"
    if d.status in ("equivalent", "relocated_verified", "compatible"):
        return "keep"
    if d.status != "loss":
        return "refer"
    if d.authority != "draft" or policy == "strict":
        return "restore"
    if policy == "blanket":
        return "keep"
    if d.importance == "essential":
        return "restore"
    if d.importance != "incidental" or receipt != binding(d):
        return "refer"
    return "keep"


def work():
    data = []
    for s in EXERCISES:
        normal = "A green ribbon hung on the gate."
        irrelevant = normal.replace("green", "white")

        def diff(prefix=normal, text=s.cut, status="loss", importance="incidental", **kw):
            return Difference(s.source, prefix, text, s.lost, status, importance, **kw)

        original = diff()

        def add(name, d, expected, permission="fresh", s=s):
            grant = (
                binding(d)
                if permission == "fresh"
                else binding(original)
                if permission == "old"
                else None
            )
            predictions = {k: disposition(d, k, grant) for k in ("strict", "blanket", "bounded")}
            data.append(
                {
                    "axis": s.axis,
                    "condition": name,
                    "difference": asdict(d),
                    "expected": expected,
                    "predictions": predictions,
                    "receipt": permission,
                    "reason": s.why,
                }
            )

        for label, prefix in (
            ("permitted", normal),
            ("irrelevant", irrelevant),
            ("necessary", s.relevant),
        ):
            important = label == "necessary"
            importance = "essential" if important else "incidental"
            add(
                label,
                diff(prefix, importance=importance),
                "restore" if important else "keep",
                "none" if important else "fresh",
            )
            add(label + "_small", diff(prefix, s.small, "equivalent", importance), "keep", "none")
        add("missing", diff(importance="unknown"), "refer", "none")
        add("stale", diff(irrelevant), "refer", "old")
        add("author_lock", diff(lock=True), "restore")
        add(
            "specified",
            diff(authority="outline", outline="Keep the indicated commitment explicit."),
            "restore",
        )
        add("contradiction", diff(text=s.wrong, status="contradiction"), "restore")
        add(
            "conflict",
            diff(
                s.relevant, authority="conflict", outline="Assert the contrary in the same scope."
            ),
            "refer",
        )
    require(len(data) == 60, "Scope coverage")
    stats = {}
    for p in ("strict", "blanket", "bounded"):
        pairs = Counter((r["expected"], r["predictions"][p]) for r in data)
        stats[p] = {
            "allowed": sum(n for (x, y), n in pairs.items() if y == "keep"),
            "unnecessary_restore": pairs["keep", "restore"],
            "unnecessary_referral": pairs["keep", "refer"],
            "unlicensed": pairs["restore", "keep"] + pairs["refer", "keep"],
            "referrals": sum(n for (x, y), n in pairs.items() if y == "refer"),
            "exact_route": sum(n for (x, y), n in pairs.items() if x == y),
        }
    return {"design_only": True, "n": len(data), "by_policy": stats, "records": data}


@dataclass(frozen=True)
class Fact:
    key: str
    value: str
    holder: str
    scope: str
    start: int
    end: int | None
    passage: str
    revision: str
    lo: int
    hi: int
    witness: str


def bind(
    text,
    key,
    value,
    phrase,
    *,
    holder="narrator",
    scope="asserted",
    start=0,
    end=None,
    passage="accepted:1",
):
    require(
        phrase.strip() and text.count(phrase) == 1 and (end is None or start < end),
        "Ambiguous source span",
    )
    lo = text.index(phrase)
    return Fact(
        key, value, holder, scope, start, end, passage, sha(text), lo, lo + len(phrase), phrase
    )


def lookup(sources, records, key, time, holder="narrator", scope="asserted"):
    hits = [
        r
        for r in records
        if r.key == key
        and r.holder == holder
        and r.scope == scope
        and r.start <= time
        and (r.end is None or time < r.end)
    ]
    if not hits:
        return None, "absent"
    for r in hits:
        text = sources.get(r.passage)
        if (
            not text
            or sha(text) != r.revision
            or not (0 <= r.lo < r.hi <= len(text))
            or text[r.lo : r.hi] != r.witness
        ):
            return None, "stale_or_unavailable"
    if len({r.value for r in hits}) != 1:
        return None, "conflict"
    return hits[0].value, "located"


def ledger_cases():
    """Twelve pairs of independent scope tests. No autonomous fact extraction."""
    data = []

    def pair(label, text, values, questions, sources=None):
        records = [bind(text, k, v, w, **opts) for k, v, w, opts in values]
        for q, expected in questions:
            actual, reason = lookup(
                {"accepted:1": text} if sources is None else sources, records, *q
            )
            naive = next((r.value for r in reversed(records) if r.key == q[0]), None)
            data.append(
                {
                    "test": label,
                    "question": q,
                    "expected": expected,
                    "scoped": actual,
                    "status": reason,
                    "last": naive,
                    "witnesses": [asdict(r) for r in records],
                }
            )

    pair(
        "handover",
        "Ina had the van until seven. At seven Jo took it.",
        [
            ("van", "Ina", "Ina had the van", {"end": 7}),
            ("van", "Jo", "At seven Jo took it.", {"start": 7}),
        ],
        [(("van", 6), "Ina"), (("van", 7), "Jo")],
    )
    pair(
        "source",
        "Lena owns the box. Orr says he owns the box.",
        [
            ("box", "Lena", "Lena owns the box.", {}),
            ("box", "Orr", "Orr says he owns the box.", {"holder": "Orr", "scope": "claim"}),
        ],
        [(("box", 1), "Lena"), (("box", 1, "Orr", "claim"), "Orr")],
    )
    pair(
        "uncertain",
        "Paz thinks the rope may hold.",
        [
            (
                "rope",
                "may hold",
                "Paz thinks the rope may hold.",
                {"holder": "Paz", "scope": "possible"},
            )
        ],
        [(("rope", 0), None), (("rope", 0, "Paz", "possible"), "may hold")],
    )
    pair(
        "future",
        "At nine the road will open.",
        [("road", "due open", "At nine the road will open.", {"start": 9, "scope": "schedule"})],
        [
            (("road", 8, "narrator", "schedule"), None),
            (("road", 9, "narrator", "schedule"), "due open"),
        ],
    )
    pair(
        "expired",
        "The pass is good through Friday.",
        [("pass", "valid", "The pass is good through Friday.", {"end": 6})],
        [(("pass", 5), "valid"), (("pass", 6), None)],
    )
    pair(
        "conflict",
        "Eda alone owns it. Ulf alone owns it.",
        [("owner", "Eda", "Eda alone owns it.", {}), ("owner", "Ulf", "Ulf alone owns it.", {})],
        [(("owner", 0), None), (("owner", 1), None)],
    )
    pair(
        "revised",
        "Miri signed it.",
        [("signature", "Miri", "Miri signed it.", {})],
        [(("signature", 0), None), (("signature", 1), None)],
        {"accepted:1": "Ruth signed it."},
    )
    pair(
        "missing passage",
        "Miri signed it.",
        [("signature", "Miri", "Miri signed it.", {})],
        [(("signature", 0), None), (("witness", 1), None)],
        {},
    )
    pair(
        "relocated stale",
        "I gave Leo the bell. He left.",
        [("bell", "Leo", "I gave Leo the bell.", {})],
        [(("bell", 0), None), (("bell", 1), None)],
        {"accepted:1": "He left. I gave Leo the bell."},
    )
    pair(
        "rebound",
        "He left. I gave Leo the bell.",
        [("bell", "Leo", "I gave Leo the bell.", {})],
        [(("bell", 1), "Leo"), (("transfer time", 1), None)],
    )
    pair(
        "negative moved",
        "I did not sew. I did cut.",
        [("sew", "no", "I did not sew.", {}), ("cut", "yes", "I did cut.", {})],
        [(("sew", 1), None), (("cut", 1), None)],
        {"accepted:1": "I did sew. I did not cut."},
    )
    pair(
        "attribution changed",
        "“Rest,” said Dia.",
        [("speaker", "Dia", "“Rest,” said Dia.", {})],
        [(("speaker", 1), None), (("listener", 1), None)],
        {"accepted:1": "“Rest,” said Ono."},
    )
    require(len(data) == 24, "Ledger coverage")
    return {
        "counts": {
            k: {
                "match": sum(r[k] == r["expected"] for r in data),
                "wrong_assertion": sum(r[k] != r["expected"] and r[k] is not None for r in data),
                "withheld": sum(r[k] is None for r in data),
            }
            for k in ("scoped", "last")
        },
        "answerable": sum(r["expected"] is not None for r in data),
        "records": data,
    }


def execute(verify=False):
    offline()
    p, c = work(), ledger_cases()
    freeze("authority/permissions.json", p, verify=verify)
    freeze("authority/continuity.json", c, verify=verify)
    return p["by_policy"], c["counts"]


if __name__ == "__main__":
    print(execute())
