"""Host scoring on complete grouped comparisons. No provider, user ballot or training access."""

from __future__ import annotations

from collections import Counter, defaultdict
from difflib import SequenceMatcher
from functools import lru_cache
from itertools import chain
from statistics import median

import numpy as np

from scripts.datasets.isolation import fingerprint
from scripts.datasets.local_research.readers import literature, preferences
from scripts.main4.common import require, sha
from scripts.main4_calibration import reading
from scripts.main4_readers import cache
from scripts.prose_common import words
from scripts.research_signals import features, profile, style_distance
from scripts.research_split import BASE, LOCK, asset, read_json, taste
from scripts.research_split import sha as file_hash

SEED = 310026
DRAWS = 2000


def sign(x, threshold=0):
    return None if x is None else 1 if x > threshold else -1 if x < -threshold else 0


@lru_cache(1024)
def text_scores(text):
    p = profile()
    f = features(text)
    return len(words(text)), -f["slop"], -style_distance(f, p["centers"]["all"], p["scale"])


def compare(a, b, reward, ratings):
    x, y = map(fingerprint, (a, b))

    def diff(values):
        return round(values[x] - values[y], 8) if x in values and y in values else None

    n, marker, style = [i - j for i, j in zip(text_scores(a), text_scores(b))]
    d = diff(ratings)
    return dict(
        longer=sign(n),
        shorter=sign(-n),
        marker=sign(marker),
        style=sign(style),
        wqrm=sign(diff(reward)),
        rating=sign(d),
        band=sign(d, 0.35),
        current=None,
    )


def observation(group, key, positive, negative, yes, consensus, scores, *, edit):
    x, y = words(positive), words(negative)
    require(x and y and positive != negative, "Invalid pair")
    ratio = len(x) / len(y)
    if not edit and not yes:
        ratio = 1 / ratio
    extent = 1 - SequenceMatcher(None, x, y, autojunk=False).ratio()
    return dict(
        group=group,
        key=key,
        yes=bool(yes),
        consensus=consensus,
        ratio=ratio,
        extent=extent,
        length="short" if ratio < 0.9 else "long" if ratio > 1.1 else "similar",
        magnitude="small" if extent < 0.1 else "medium" if extent < 0.3 else "large",
        scores=scores | ({"accept": 1, "keep": -1} if edit else {}),
    )


def tally(records, metric):
    """Confusion on all assigned rows. No imputation for partial decisions."""
    c = Counter()
    for r in records:
        choice = r["scores"][metric]
        truth = "yes" if r["yes"] else "no"
        c[truth] += 1
        c[truth + {1: "_accept", -1: "_keep", 0: "_tie", None: "_missing"}[choice]] += 1
    ok = c["yes_accept"] + c["no_keep"]
    false = c["no_accept"]
    wrong = false + c["yes_keep"]
    complete = len(records) - c["no_missing"] - c["yes_missing"]
    ties = c["no_tie"] + c["yes_tie"]
    return dict(
        assigned=len(records),
        complete=complete,
        correct=ok,
        opposite=wrong,
        decisive=ok + wrong,
        false_approvals=false,
        good_rejected=c["yes_keep"],
        good_not_approved=c["yes"] - c["yes_accept"],
        net_accepted=c["yes_accept"] - false,
        coverage=(ok + wrong) / len(records),
        strict=ok / len(records),
        among_decisions=ok / (ok + wrong) if ok + wrong else None,
        ties=ties,
        missing=len(records) - complete,
        half=(ok + 0.5 * ties) / complete if complete else None,
        matrix=dict(c),
    )


def intervals(records, names):
    """Paired cluster bootstrap for strict success / assigned. Clusters include overlapping prompts."""
    groups = sorted(set(r["group"] for r in records))
    if len(groups) < 2:
        return {}
    g = {k: i for i, k in enumerate(groups)}
    mat = np.zeros((len(g), len(names) + 1))
    for r in records:
        i = g[r["group"]]
        mat[i, 0] += 1
        for j, k in enumerate(names, 1):
            mat[i, j] += r["scores"][k] == (1 if r["yes"] else -1)
    rng = np.random.default_rng(SEED)
    # Reuse draws for paired contrasts. Block the calculation on large corpora.
    sums = np.vstack(
        [mat[rng.integers(len(g), size=(100, len(g)))].sum(axis=1) for _ in range(DRAWS // 100)]
    )
    rates = sums[:, 1:] / sums[:, 0, None]

    def ci(z):
        return np.quantile(z, [0.025, 0.975]).round(5).tolist()

    base = "accept" if "accept" in names else "longer"
    return {
        k: dict(
            strict=ci(rates[:, j]),
            relative_to=base,
            difference=ci(rates[:, j] - rates[:, names.index(base)]),
        )
        for j, k in enumerate(names)
        if any(r["scores"][k] is not None for r in records)
    }


def summary(rows, *, details=True):
    require(rows and len({r["key"] for r in rows}) == len(rows), "Missing or repeated judgments")
    names = list(rows[0]["scores"])
    result = dict(
        n=len(rows),
        groups=len({r["group"] for r in rows}),
        positives=sum(r["yes"] for r in rows),
        extent=median(r["extent"] for r in rows),
        median_ratio=median(r["ratio"] for r in rows),
        methods={k: tally(rows, k) for k in names},
    )
    if details:
        result["intervals"] = intervals(rows, names)
        result["slices"] = {}
        for key in ("length", "magnitude", "consensus"):
            result["slices"][key] = {
                str(v): summary([r for r in rows if r[key] == v], details=False)
                for v in sorted(set(r[key] for r in rows))
            }
    return result


def rd2():
    """Bind the second archive including failed sessions. Preserve the separate instrument."""
    from scripts import research_bias_audit as old

    out = old.DEST / "results.json"
    require(
        file_hash(out) == "4a94c0b55fa7d43c5417276d74df9ea6305e2df5f51797a50b757cadd854b308",
        "Historical audit drift",
    )
    results = read_json(out)
    ledger = read_json(old.DEST / "ledger.json")
    rows, jobs, _ = old.assignments()
    attempts = ledger["attempts"]
    require(len(attempts) == len(jobs) == 96, "Incomplete receipt ledger")
    values = defaultdict(list)
    for key, case, side, n, text, prompt in jobs:
        a = attempts[key]
        raw = old.DEST / "raw" / (key + ".json")
        require(
            a["prompt"] == sha(prompt) and file_hash(raw) == a["sha256"],
            "Historical receipt mismatch",
        )
        if a["state"] == "ok":
            v = old.weighted(text, n, read_json(raw)["answer"])
            require(v == a["value"], "Archived response mismatch")
            values[case].append((-1 if side else 1) * v)
    require(len(values) == 24 and len(rows) == 24, "Missing audit pairs")
    for r in results["rows"]:
        v = values[r["key"]]
        require(
            (round(sum(v) / 2, 6) if len(v) == 4 else None) == r.get("codex"), "Rating mismatch"
        )
    return {r["key"]: r for r in results["rows"]}, results["states"]


def pairs(index):
    m = read_json(LOCK)["portfolio_acquisition"]
    rows = list(chain(preferences(m, Counter()), literature(m, Counter())))
    return {
        k: index.rows(rows, "replay", task=k)
        for k in (
            "ranked",
            "professional",
            "response",
            "human_vs_human",
            "human_vs_llm_samecontent",
            "human_vs_llm_diffcontent",
        )
    }


def run(index):
    source = pairs(index)
    hist, ratings, bias, legacy, expense = cache.replay()
    w = cache.reward()
    secondary, charges = rd2()
    groups = defaultdict(list)
    strict = Counter()
    decisions = {}

    def add(role, e, r, i, j, positive, consensus="unknown", *, edit=True):
        x, y = r.texts[i], r.texts[j]
        s = compare(x, y, w, ratings)
        inv = compare(y, x, w, ratings)
        require(
            all((inv[k] == -v if v is not None else inv[k] is None) for k, v in s.items()),
            "Cached scores asymmetric",
        )
        row = observation(e.group, r.key, x, y, positive, consensus, s, edit=edit)
        groups[role].append(row)
        return row

    legacy_pairs = {
        tuple(row["sides"]): legacy[row["id"]]
        for row in hist
        if row["id"] in legacy and legacy[row["id"]]["role"] == "fresh"
    }

    def archived(label, x, y, obs):
        old = legacy_pairs.get((x, y))
        if old:
            both = old["scores"]
            yes = both == [1, 1]
            no = both == [0, 0]
            strict[label + "_old_disagreements"] += both[0] != both[1]
            s = obs["scores"] | {
                "old_agreed": (-1 if label == "wpb" and not obs["yes"] else 1)
                * (1 if yes else -1 if no else 0)
            }
            groups[label + "_old_" + old["arm"]].append(obs | dict(scores=s))

    for e, r in source["ranked"]:
        # Each ranking is a family. Do not pool the three edges.
        first = {}
        for role, i, j in [("ranked", 1, 0), ("writer_draft", 2, 0), ("writer_ai", 2, 1)]:
            votes = sum(v.index(i) < v.index(j) for v in r.truth["choices"])
            h = add(role, e, r, i, j, votes >= 2, "unanimous" if votes in (0, 3) else "split")
            first[role] = votes >= 2
            archived(role, r.texts[i], r.texts[j], h)
            if role == "ranked":
                a, b = r.texts[1], r.texts[0]
                packets = reading.pair("", a, b)
                for p, (x, y) in zip(packets, ((a, b), (b, a)), strict=True):
                    require(json_payload(p) == dict(A=x, B=y, preceding=""), "Label leak")
                decisions[r.key] = (r, h, e)
                groups["ranked_" + e.partition].append(h)
                if r.truth["fiction"]:
                    groups["fiction"].append(h)
                    if r.truth["exact"]:
                        groups["fiction_triple"].append(h)
                    if r.truth["byte_pair"]:
                        groups["fiction_bytes"].append(h)
                if r.truth["exact"]:
                    groups["triple"].append(h)
            if role == "writer_ai" and r.locator in secondary:
                d = secondary[r.locator]
                require(d["human_majority"] == h["yes"], "Direction changed")
                scores = h["scores"] | {
                    "rd2": sign(d.get("codex")),
                    "rd2_band": sign(d.get("codex"), 0.35),
                }
                groups["rd2"].append(h | dict(scores=scores))
                if "codex" in d:
                    groups["rd2_common"].append(h | dict(scores=scores))
        strict["both_majorities"] += first["ranked"] and first["writer_ai"]
    hist_by_key = {r["id"]: r for r in hist if r["source"] == "wpb"}
    for e, r in source["response"]:
        if r.truth["fiction"]:
            require(hist_by_key[r.locator]["genre"] == "fiction", "Incorrect matched row")
            prompts = index.project(r, "replay", "judge")
            require(
                prompts[0]["A"] == prompts[1]["B"]
                and prompts[0]["prompt"] == r.prompt
                and set(prompts[0]) == {"A", "B", "prompt"},
                "Response framing drift",
            )
            x = add("wpb", e, r, 0, 1, r.truth["choice"] == 0, edit=False)
            pub = hist_by_key[r.locator]["sides"]
            archived("wpb", *pub, x)
            if hist_by_key[r.locator]["stage"] == "primary":
                groups["wpb_locked"].append(x)
    for e, r in source["professional"]:
        if r.part == "test":
            h = add("proxy", e, r, 1, 0, True)
            archived("proxy", r.texts[1], r.texts[0], h)
    taste_source = {
        r["id"]: r["text1_source"].startswith("llm_")
        for r in taste(read_json(LOCK)["portfolio_acquisition"])
    }
    for role in ("human_vs_human", "human_vs_llm_samecontent", "human_vs_llm_diffcontent"):
        for e, r in source[role]:
            a, b = (r.truth.count(i) for i in (0, 1))
            if max(a, b) < 2:
                strict[role + "_uncertain"] += 1
                continue
            add(role, e, r, 0, 1, a > b, "unanimous" if max(a, b) == 3 else "split", edit=False)
            if role != "human_vs_human":
                strict[role + "_reader_prefers_generated"] += (a > b) == taste_source[r.locator]
    for k, n in (("ranked", 197), ("wpb", 316), ("wpb_locked", 100), ("rd2", 24), ("proxy", 215)):
        require(len(groups[k]) == n, k + " cohort drift")
    # Full published task denominators stay visible even for excluded consensus or lineage.
    strict["old_clean_identity_ties"] = sum(
        v["decision"] == "Tie" and v["role"] == "controls" for v in legacy.values()
    )
    strict["old_clean_identity"] = sum(v["role"] == "controls" for v in legacy.values())
    from scripts.datasets.build_calibration.wqrm_audit import examples, norm

    training = asset(
        read_json(LOCK)["portfolio_acquisition"],
        "lamp",
        "WritingRewards/training/Llama/data/lamp-PR/train_dataset.json",
    )
    seen = {norm(t) for pair in examples(training.read_text()) for t in pair}
    for r, h, e in decisions.values():
        matched = [norm(t) in seen for t in r.texts]
        strict["any_pr_overlap"] += any(matched)
        strict["draft_pr_overlap"] += matched[0]
        strict["ai_edit_pr_overlap"] += matched[1]
        if not any(matched):
            groups["ranked_no_pr_match"].append(h)
    # A partial old cache needs an actual same-row baseline on its support.
    groups["writer_draft_matched_legacy"] = [
        x for x in groups["writer_draft"] if x["scores"]["rating"] is not None
    ]
    out = dict(
        binding=index.digest,
        counts=strict,
        verified_reversed=len(decisions),
        evidence="archived signs, no current pairwise sessions",
        position=bias["results"],
        historical_attempts=dict(
            full=read_json(BASE.parents[1] / "calibration/full/REPORT.json")["attempts"],
            reused=140,
            position=bias["attempts"],
            rd2=charges,
            **expense,
        ),
        tasks={k: summary(v) for k, v in groups.items()},
        seed=SEED,
        bootstrap=DRAWS,
        live=0,
    )
    return out, decisions


def json_payload(packet):
    import json

    return json.loads(packet["prompt"].splitlines()[-1])
