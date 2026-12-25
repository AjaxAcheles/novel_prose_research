"""Research-only quality signals. v5 remains the mandatory story authority."""

import json
import math
import re
from collections import defaultdict
from functools import lru_cache
from statistics import mean, pstdev
from scripts.research_data import checked_file, verify_release, PIN
from scripts.research_split import LOCK, BASE, archive, read_json, TOKEN, verify
from scripts.prose_common import write_json
from scripts.research_cases import digest

VERSION = "rd-quality-1"
PROFILE = BASE / "human-baselines.json"
WEIGHTS = dict(wqrm=0.40, antislop=0.15, style=0.20, codex=0.25)
STOP = frozenset(
    "a an the this that of to as and but with in on from at her his their its my your our me us him them she he i you we they it".split()
)


@lru_cache(maxsize=1)
def lexicon():
    m = read_json(LOCK)["portfolio_acquisition"]
    for source in ("antislop", "slop-forensics"):
        verify(next(iter(m[source]["files"].values())))
    weights = {}
    with archive(m, "slop-forensics") as z:
        for n, suffix in enumerate(("", "_bigrams", "_trigrams"), 1):
            f = next(k for k in z.namelist() if k.endswith("/data/slop_list" + suffix + ".json"))
            for item in json.loads(z.read(f)):
                phrase = tuple(item[0].split())
                if len(phrase) == n:
                    weights[phrase] = float(n)
    # Suppress common human collocations. Never import upstream Python.
    with archive(m, "antislop") as z:
        h = json.loads(
            z.read(next(k for k in z.namelist() if k.endswith("/data/human_writing_profile.json")))
        )
        for name in ("top_bigrams", "top_trigrams"):
            for item in h["human-authored"][name]:
                phrase = tuple(item["ngram"].split())
                if phrase in weights:
                    weights[phrase] /= 1 + math.log1p(item["frequency"]) / 5
    return weights


def density(tokens):
    seq = [t for t in tokens if t not in STOP]
    table = lexicon()
    return (
        1000
        * sum(table.get(tuple(seq[i : i + n]), 0.0) for n in (1, 2, 3) for i in range(len(seq) - n + 1))
        / max(1, len(tokens))
    )


def features(text):
    seq = TOKEN.findall(text.casefold())
    lens = [n for s in re.split(r'[.!?…]+(?:[”"])?(?:\s+|$)|\n+', text) if (n := len(TOKEN.findall(s)))]
    pieces = [seq[i : i + 50] for i in range(0, max(len(seq) - 49, 1), 50)]
    size = max(1, len(seq))
    return dict(
        slop=density(seq),
        sentence=mean(lens or [0]),
        cadence=pstdev(lens or [0]),
        short=sum(n <= 7 for n in lens) / max(1, len(lens)),
        vocabulary=mean(len(set(p)) / max(1, len(p)) for p in pieces),
        dialogue=sum(len(TOKEN.findall(s)) for s in re.findall(r'[“"]([^”"\n]+)[”"]', text)) / size,
        register=sum(len(w) > 7 for w in seq) / size,
        punctuation=100 * len(re.findall(r"[,;:—]", text)) / size,
    )


def compile_profile():
    meta = verify_release()
    groups, books = defaultdict(list), {}
    for book in meta["inventory"]:
        if "active_sha256" not in book:
            continue
        text = checked_file("reference_pool/" + book["book_id"] + ".txt").read_text()
        samples = []
        for chunk in re.split("▓+", text):
            words = chunk.split()
            for i in range(0, len(words) - 249, 250):
                samples.append(features(" ".join(words[i : i + 250])))
        if not samples:
            raise ValueError("Insufficient profile material")
        books[book["book_id"]] = dict(samples=len(samples), **center(samples))
        for key in ("all", book["era"], book["genre"], book["genre"] + "/" + book["era"]):
            groups[key].extend(samples)
    floors = dict(
        slop=2.0,
        sentence=2.0,
        cadence=2.0,
        short=0.07,
        vocabulary=0.04,
        dialogue=0.10,
        register=0.03,
        punctuation=0.8,
    )
    scale = {k: max(pstdev(r[k] for r in groups["all"]), f) for k, f in floors.items()}
    return dict(
        version=VERSION,
        split=PIN,
        books=books,
        scale=scale,
        centers={k: center(rows) for k, rows in groups.items()},
    )


def center(rows):
    return {k: mean(r[k] for r in rows) for k in rows[0]}


@lru_cache(maxsize=1)
def profile():
    p = read_json(PROFILE)
    if p["split"] != PIN or p["version"] != VERSION or len(p["books"]) != 26 or digest(p) != PROFILE_PIN:
        raise ValueError("Changed quality baseline")
    return p


def style_distance(f, target, scales):
    return mean(min(4, abs(f[k] - target[k]) / sd) for k, sd in scales.items() if k != "slop")


def signals(draft, text, context="", genre="", era=""):
    p = profile()
    centers, scales = p["centers"], p["scale"]
    a, b = features(draft), features(text)
    ref = next(centers[k] for k in (genre + "/" + era, genre, era, "all") if k in centers)
    before = features(context) if len(context.split()) >= 50 else None

    def gap(target):
        return style_distance(a, target, scales) - style_distance(b, target, scales)

    def excess(f):
        return max(0, (f["slop"] - ref["slop"]) / scales["slop"])

    human = gap(ref)
    continuity = gap(before) if before else None
    return dict(
        antislop_delta=excess(a) - excess(b),
        draft_slop=a["slop"],
        candidate_slop=b["slop"],
        style_continuity_delta=human if before is None else 0.7 * continuity + 0.3 * human,
        context_delta=continuity,
        human_delta=human,
        human_slop=ref["slop"],
        length_ratio=len(text.split()) / max(1, len(draft.split())),
    )


def combine(signals, wqrm, codex, *, faithful, protected=False):
    out = dict(
        **signals,
        version=VERSION,
        wqrm_delta=wqrm,
        codex_delta=codex,
        quality_gain=None,
        eligible=False,
        win=False,
    )
    if not faithful or None in (wqrm, codex):
        return out | dict(reason="fidelity" if not faithful else "incomplete")
    raw = dict(
        wqrm=wqrm / 0.4,
        antislop=signals["antislop_delta"],
        style=signals["style_continuity_delta"] / 0.4,
        codex=codex / 0.7,
    )
    if not all(math.isfinite(v) for v in raw.values()):
        raise ValueError("Nonfinite signal")
    clipped = {k: max(-1, min(1, v)) for k, v in raw.items()}
    # Favoring a shorter rewrite or increasing stock phrasing must not be
    # sufficient for a positive literary cross-check.
    monitor = signals["length_ratio"] < 0.90 or raw["antislop"] < -0.25
    if monitor and clipped["codex"] > 0:
        clipped["codex"] *= 0.5
    score = sum(clipped[k] * v for k, v in WEIGHTS.items())
    blockers = [k for k, v in raw.items() if v <= -0.65]
    if protected or codex < -0.35:
        blockers.append("craft")
    if (signals.get("context_delta") or 0) <= -0.35:
        blockers.append("continuity")
    support = [k for k, v in clipped.items() if v >= 0.1]
    return out | dict(
        quality_gain=score,
        components=clipped,
        support=support,
        disagreement=bool(min(raw.values()) < 0 < max(raw.values())),
        monitor=monitor,
        blockers=blockers,
        eligible=not blockers,
        win=not blockers and score >= 0.18 and len(support) >= 2,
    )


def evaluate(row, scene):
    j = row["judge"]
    c = j["comparisons"].get("draft")
    w = row.get("wqrm_shadow", {})
    data = signals(
        scene["ai_draft"],
        row["result"]["rewritten_text"],
        scene.get("context_before") or "",
        scene.get("genre", ""),
        scene.get("era", ""),
    )
    return combine(
        data,
        w["delta"] if w.get("status") == "ok" else None,
        c["delta"] if c else None,
        faithful=j["gate"] == "passed",
        protected=c and c["protected_regression"],
    )


PROFILE_PIN = "2fa7d28cc6ab0840d277ad8539df0f2a0181c2522fe99a1b0ca5a78db89a1534"
if __name__ == "__main__":
    data = compile_profile()
    if PROFILE.exists() and read_json(PROFILE) != data:
        raise ValueError("Use a fresh profile namespace")
    if not PROFILE.exists():
        write_json(PROFILE, data)
    print(digest(data), len(data["books"]), sum(b["samples"] for b in data["books"].values()))
