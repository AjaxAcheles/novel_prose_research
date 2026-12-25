"""Train the rd-v2 lightweight editor on screened fit resources only.

Use the portfolio Python, with OPENBLAS_NUM_THREADS=1. No model downloads.
Evaluation-only preferences, exploration and confirmation are never loaded here.
"""

import argparse
import math
from collections import Counter
from statistics import mean

import numpy as np

from scripts import research_polish as edits
from scripts.prose_common import read_json, write_json
from scripts.research_cases import digest
from scripts.research_data import PIN, checked_file, pairs
from scripts.research_signals import STOP, lexicon
from scripts.research_split import BASE, sha

ROOT = BASE.parent / "rd-v2/track-a"


def hold(row):
    return int(row["component"][:8], 16) % 5 == 0


def fit(examples):
    """Class-balanced logistic regression with L2 penalty and Newton steps."""
    train = [r for r in examples if not r[2]]
    valid = [r for r in examples if r[2]]
    x = np.array([r[0] for r in train], dtype=float)
    y = np.array([r[1] for r in train], dtype=float)
    weights = np.where(y == 1, 0.5 / y.mean(), 0.5 / (1 - y.mean()))
    center = x.mean(0)
    scale = np.maximum(x.std(0), 0.001)
    x = np.column_stack([np.ones(len(x)), (x - center) / scale])
    beta = np.zeros(x.shape[1])
    penalty = np.diag([0.0] + [max(2.0, len(train) * 0.01)] * (len(beta) - 1))
    for _ in range(20):
        p = 1 / (1 + np.exp(-np.clip(x @ beta, -30, 30)))
        gradient = x.T @ (weights * (p - y)) + penalty @ beta
        step = np.linalg.solve(
            x.T @ ((weights * p * (1 - p))[:, None] * x) + penalty, gradient
        )
        beta -= step
        if np.linalg.norm(step) < 1e-7:
            break
    coef = beta[1:] / scale
    model = dict(coef=coef.tolist(), intercept=float(beta[0] - coef @ center))
    table = Counter()
    for features, label, _ in valid:
        pred = edits.probability(model, features) >= 0.5
        table[
            ("true_" if bool(label) == pred else "false_")
            + ("positive" if pred else "negative")
        ] += 1
    accuracy = (table["true_positive"] + table["true_negative"]) / len(valid)
    return model, dict(
        train=len(train),
        validation=len(valid),
        accuracy=accuracy,
        confusion=table,
        majority=max(mean(r[1] for r in valid), 1 - mean(r[1] for r in valid)),
    )


def ngrams(text):
    seq = edits.tokens(text)
    for n in (1, 2, 3):
        for group in zip(*(seq[i:] for i in range(n))):
            yield " ".join(group)


def mine(train):
    before, after = Counter(), Counter()
    for r in train:
        before.update(ngrams(r["before"]))
        after.update(ngrams(r["after"]))
    pool = Counter()
    reference = []
    inventory = read_json(checked_file("split.json"))["inventory"]
    for r in inventory:
        if "active_sha256" not in r:
            continue
        if r["split"] != "reference_pool":
            raise ValueError("Outside reference pool")
        text = checked_file("reference_pool/" + r["book_id"] + ".txt").read_text()
        import re

        examples = []
        for frag in re.split("▓+", text):
            pool.update(g for g in ngrams(frag) if g in before)
            samples = [frag[a:b] for a, b in edits.spans(frag)]
            examples.extend(s for s in samples[1:-1] if edits.editable(s))
        reference.extend(examples[:: max(1, len(examples) // 24)][:24])
    # Favor directionally edited language that is also unusual in the books.
    # Never export novel quotations, proper names, or arbitrary corpus n-grams.
    weights = {" ".join(g): v for g, v in lexicon().items()}
    allowed = set(weights) | {
        "a mix of",
        "a mixture of",
        "the complexities of",
        "a subtle",
        "in order to",
        "there was a",
        "as if",
        "a sense of",
        "for a moment",
        "a flicker of",
        "with a",
        "that",
        "felt",
        "realized",
        "seemed",
        "thought",
        "saw",
        "noticed",
    }
    mined = {}
    counts = {}
    for g in sorted(allowed):
        x, y, z = before[g], after[g], pool[g]
        if x >= 3 and x > y and z < 12 * x:
            mined[g] = round(
                math.log((x + 1) / (y + 1)) * min(3.0, math.log1p(12 * x / (z + 1))), 6
            )
            counts[g] = [x, y, z]
    return dict(mined=mined, weights=weights, stop=sorted(STOP)), counts, reference


def cache_scores():
    from scripts.wqrm_shadow import SHADOW

    dest = ROOT / "fit-scores.json"
    saved = read_json(dest) if dest.exists() else {}
    for r in pairs("fit"):
        if r["source"] == "paws" or r["id"] in saved:
            continue
        a, b = r["before"], r["after"]
        result = SHADOW.score(a, b)
        if result["status"] != "ok":
            raise ValueError(result)
        saved[r["id"]] = dict(binding=digest([a, b]), delta=result["delta"])
        if len(saved) % 100 == 0:
            write_json(dest, saved)
    write_json(dest, saved)


def build():
    scores = read_json(ROOT / "fit-scores.json")
    data = list(pairs("fit"))
    non = [r for r in data if r["source"] != "paws"]
    if len(data) != 49191 or len(non) != len(scores):
        raise ValueError("Wrong release")
    groups = [set(r["component"] for r in data if hold(r) == v) for v in (False, True)]
    if groups[0] & groups[1]:
        raise ValueError("Cross-fold training")
    train = [r for r in non if not hold(r)]
    model, counts, reference = mine(train)
    report = dict(
        mined=counts,
        reference_examples=len(reference),
        components=list(map(len, groups)),
        sources=Counter(r["source"] for r in data),
    )
    # Compare actual pre/post narration with reference examples. Remove unchanged
    # aligned sentences. Validation uses only complete withheld edit components.
    rows = []
    for r in non:
        sides = [
            {s[a:b] for a, b in edits.spans(s) if edits.editable(s[a:b])}
            for s in [r["before"], r["after"]]
        ]
        for i in (0, 1):
            for sent in sorted(sides[i] - sides[1 - i]):
                rows.append((edits.style(sent, model), 1 - i, hold(r)))
    rows.extend((edits.style(s, model), 0, False) for s in reference)
    model["weak"], report["weak"] = fit(rows)
    print("Weak", report["weak"], flush=True)
    sem = [
        (edits.pair_features(r["before"], r["after"]), int(r["config"]), hold(r))
        for r in data
        if r["source"] == "paws"
    ]
    model["semantic"], report["semantic"] = fit(sem)
    print("PAWS", report["semantic"], flush=True)
    # Proxy target only: improvement on local WQRM, no marker increase,
    # and no material anchor loss on screened small changes. Hard constraints
    # remain independent. Whole-document edits are not reliable single spans.
    examples = []
    for r in non:
        a, b = r["before"], r["after"]
        entry = scores[r["id"]]
        if entry["binding"] != digest([a, b]):
            raise ValueError("Changed fit inputs")
        if (
            a == b
            or not min(len(a.split()), len(b.split()))
            or max(len(a.split()), len(b.split())) > 110
        ):
            continue
        if not 0.65 <= len(b.split()) / len(a.split()) <= 1.35:
            continue
        sem = edits.probability(model["semantic"], edits.pair_features(a, b))
        for left, right, delta in ((a, b, entry["delta"]), (b, a, -entry["delta"])):
            clean = edits.style(left, model)[2] >= edits.style(right, model)[2]
            ok = (
                delta > 0
                and clean
                and sem >= 0.5
                and edits.anchors(left) == edits.anchors(right)
            )
            examples.append(
                (edits.change_features(left, right, model), int(ok), hold(r))
            )
    model["accept"], report["accept"] = fit(examples)
    print("Acceptance proxy", report["accept"], flush=True)
    model.update(version="rd-cpu-2", split=PIN)
    return model, report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-scores", action="store_true")
    if parser.parse_args().cache_scores:
        cache_scores()
    else:
        model, report = build()
        for name, obj in (("fit-report", report), ("model", model)):
            dest = ROOT / (name + ".json")
            if dest.exists() and read_json(dest) != obj:
                raise ValueError("Model already frozen")
            if not dest.exists():
                write_json(dest, obj)
            print(name, sha(dest))
