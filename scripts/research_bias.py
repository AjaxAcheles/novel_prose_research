"""Local-only evaluator audit. No results or texts are available to editor workers."""

from pathlib import Path
import json
from collections import Counter, defaultdict
from statistics import mean
from scripts.research_split import LOCK, BASE, DATA, read_json, verify, norm
from scripts.prose_common import write_json
from scripts.datasets.isolation import fingerprint

AUDIT = BASE / "audit-only"
TYPES = {"Human-edited": "postedit", "AI-edited": "AI-edited", "AI-generated": "preedit"}


def ranking(m):
    """Never join variants by the reused LAMP id or trust order across forms."""
    for i in range(1, 8):
        prefix = f"Writing_Alignment/preference_ranking/batch{i}/"
        files = m["lamp"]["files"]
        rows = read_json(verify(files[prefix + f"batch{i}.json"]))
        shares = defaultdict(list)
        for name in sorted(files):
            if not name.startswith(prefix) or not name.endswith("_rankings.json"):
                continue
            forms = read_json(verify(files[name.replace("_rankings", "")]))
            ranks = read_json(verify(files[name]))
            table = {r["instruction_id"]: r for r in ranks}
            if len(table) != len(ranks) or set(table) != {f["instruction_id"] for f in forms}:
                raise ValueError("Bad annotator join")
            for form in forms:
                mapping = form["mapping"]
                rank = table[form["instruction_id"]]
                order = [mapping[rank[f"rank_{n}"]] for n in (1, 2, 3)]
                if set(order) != set(TYPES):
                    raise ValueError("Incomplete human preferences")
                texts = {mapping[f"Response {n}"]: t for n, t in enumerate(form["responses"], 1)}
                key = tuple(texts[k] for k in TYPES)
                shares[key].append(order)
        for texts, votes in shares.items():
            variants = dict(zip(TYPES, texts))
            matches = [
                r
                for r in rows
                if norm(r["AI-edited"]) == norm(variants["AI-edited"])
                and norm(r["preedit"]) == norm(variants["AI-generated"])
            ]
            yield i, variants, votes, matches


def frozen():
    """Run only the archived reader. No writes to the historical report."""
    import subprocess
    import sys
    from scripts.prose_common import ROOT

    here = ROOT / "runs/calibration/v3-replay"
    # A separate interpreter prevents importing v4 before the archived v3 modules.
    cmd = """import scripts,json,os
from pathlib import Path
import scripts.datasets.build_calibration as package
here=Path.cwd()
scripts.__path__.insert(0,str(here/"scripts"))
package.__path__.insert(0,str(here/"historical"))
from scripts.datasets.build_calibration.offline_report import recover
print(json.dumps(recover()))"""
    import tempfile, shutil, hashlib

    with tempfile.TemporaryDirectory() as d:
        temp = Path(d)
        for folder in ("historical", "scripts", "runs"):
            shutil.copytree(here / folder, temp / folder, symlinks=False)
        # The replay copy drifted after v5. Use the actual baseline blob only
        # inside this disposable workspace. The original reader verifies every pin.
        blob = subprocess.check_output(["git", "show", "25f82a8:scripts/candidate_isolation.py"], cwd=ROOT)
        if (
            hashlib.sha256(blob).hexdigest()
            != "40ef889f2cb2c48ef6e034f5e24fa11bc24ab8b6682bc548b47c86088502ce4d"
        ):
            raise ValueError("Incorrect archived isolation code")
        (temp / "scripts/candidate_isolation.py").write_bytes(blob)
        rows, values = json.loads(subprocess.check_output([sys.executable, "-B", "-c", cmd], cwd=temp))
        if [[values[fingerprint(t)] for t in r["sides"]] for r in rows if r["source"] == "lamp"] != read_json(
            here / "eval-only/lamp.json"
        ):
            raise ValueError("Mismatch against archived LAMP ratings")
        return rows, values


def prepare():
    from scripts.wqrm_shadow import SHADOW

    m = read_json(LOCK)["portfolio_acquisition"]
    data = list(ranking(m))
    print(
        "rankings",
        Counter(len(v) for _, _, v, _ in data),
        Counter(len(matches) for *_, matches in data),
        flush=True,
    )
    texts = set()
    for i, variants, votes, matches in data:
        texts.update(variants.values())
    for i in range(1, 8):
        for row in read_json(
            verify(m["lamp"]["files"][f"Writing_Alignment/preference_ranking/batch{i}/batch{i}.json"])
        ):
            texts.update(row[k] for k in ("Human-Written", "AI-edited", "postedit", "preedit") if row.get(k))
    saved = read_json(DATA / "offline_v1/wqrm.json")["scores"]
    path = AUDIT / "rank-wqrm.json"
    cache = read_json(path) if path.exists() else {}
    for n, t in enumerate(sorted(texts)):
        key = fingerprint(t)
        if key in saved or key in cache or not t.strip():
            continue
        out = SHADOW.score(t, t)
        if out["status"] != "ok":
            raise ValueError(out)
        cache[key] = out["candidate_score"]
        if n % 25 == 0:
            write_json(path, cache)
    write_json(path, cache)
    print("WQRM", len(cache), len(texts))


if __name__ == "__main__":
    prepare()


def analyze():
    from scripts.research_signals import signals, combine, features, profile
    from scripts.prose_common import words

    rows, values = frozen()
    scores = read_json(DATA / "offline_v1/wqrm.json")["scores"] | read_json(AUDIT / "rank-wqrm.json")
    buckets = defaultdict(list)

    def compare(a, b):
        x, y = map(fingerprint, (a, b))
        codex = (
            round(values[x]["weighted"] - values[y]["weighted"], 6) if x in values and y in values else None
        )
        w = scores[x] - scores[y]
        metrics = signals(b, a)
        result = combine(metrics, w, codex, faithful=True)
        return dict(
            codex=codex,
            wqrm=w,
            slop=metrics["draft_slop"] - metrics["candidate_slop"],
            length=len(words(a)) / len(words(b)),
            style=metrics["human_delta"],
            combined=result["quality_gain"],
            disagreement=result.get("disagreement"),
        )

    for row in rows:
        a, b = row["sides"]
        o = compare(a, b)
        g = "LAMP" if row["source"] == "lamp" else "WPB-" + row["genre"]
        buckets[g].append(o)
        if row["source"] == "wpb":
            buckets["WPB-all"].append(o)

    def agreement(entries):
        def pair(metric):
            d = [r[metric] for r in entries if r[metric] is not None]
            return dict(
                n=len(d),
                positive=sum(v > 0 for v in d),
                negative=sum(v < 0 for v in d),
                ties=d.count(0),
                concordance=mean(1 if v > 0 else 0.5 if v == 0 else 0 for v in d) if d else None,
            )

        return dict(
            n=len(entries),
            disagreements=sum(r["disagreement"] is True for r in entries),
            **{k: pair(k) for k in ("codex", "wqrm", "slop", "style", "combined")},
        )

    def study(entries):
        bands = defaultdict(list)
        for r in entries:
            bands["shorter" if r["length"] < 0.9 else "longer" if r["length"] > 1.1 else "similar"].append(r)
            bands["cleaner" if r["slop"] > 0 else "more_markers" if r["slop"] < 0 else "same_markers"].append(
                r
            )
        return dict(overall=agreement(entries), bands={k: agreement(v) for k, v in bands.items()})

    m = read_json(LOCK)["portfolio_acquisition"]
    aligned = Counter()
    comparisons = defaultdict(list)
    preferences = Counter()
    for i, t, votes, linked in ranking(m):
        aligned["votes"] += len(votes)
        if len(votes) != 3:
            aligned["excluded_variant_votes"] += len(votes)
            continue
        aligned["triples"] += 1
        if len(linked) == 1:
            aligned["batch_pre_ai_match"] += 1
            aligned["batch_triple_match"] += int(norm(linked[0]["postedit"]) == norm(t["Human-edited"]))
        for first, second in (
            ("Human-edited", "AI-edited"),
            ("Human-edited", "AI-generated"),
            ("AI-edited", "AI-generated"),
        ):
            key = first + "_over_" + second
            order = sum(v.index(first) < v.index(second) for v in votes)
            preferences[key] += int(order >= 2)
            a, b = (first, second) if order >= 2 else (second, first)
            comparisons[key].append(compare(t[a], t[b]))
    variants = defaultdict(list)
    for i in range(1, 8):
        for row in read_json(
            verify(m["lamp"]["files"][f"Writing_Alignment/preference_ranking/batch{i}/batch{i}.json"])
        ):
            for key in ("Human-Written", "AI-edited", "preedit", "postedit"):
                t = row[key]
                if t and t.strip():
                    variants[key].append(
                        dict(
                            slop=features(t)["slop"],
                            wqrm=scores[fingerprint(t)],
                            codex=values.get(fingerprint(t), {}).get("weighted"),
                        )
                    )

    def averages(items):
        def avg(k):
            values = [v[k] for v in items if v[k] != None]
            return dict(n=len(values), mean=mean(values) if values else None)

        return {k: avg(k) for k in ("wqrm", "slop", "codex")}

    result = dict(
        offline=True,
        api_calls=0,
        cached_pairs=len(rows),
        unlabelled={k: averages(r) for k, r in variants.items()},
        ranked_coverage=aligned,
        human_majorities=preferences,
        human_rank_concordance={k: agreement(v) for k, v in comparisons.items()},
        cohorts={k: study(v) for k, v in buckets.items()},
        profile_density=profile()["centers"]["all"]["slop"],
    )
    write_json(AUDIT / "bias.json", result)
    print(aligned, preferences)
    for k in ("LAMP", "WPB-fiction", "WPB-all"):
        print(k, result["cohorts"][k]["overall"])
