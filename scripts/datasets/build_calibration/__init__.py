"""Frozen, purpose-specific Phase 1 projection. No general hosted grant."""
import json
import random
from collections import Counter, defaultdict
from itertools import zip_longest

from scripts.datasets.ingest import digest, locked, professional_asset
from scripts.datasets.isolation import fingerprint, tokens
from scripts.datasets.registry import ROOT, LOCK, require, canonical
from scripts.prose_common import words

RELEASE = "2945b234dc3a764eb38dc350f47544bb1cf3015889ac751fa6bc1359a12c1cf5"
LOCK_SHA = "9a4dbe27435c1872e53f67914dcdd4d6a54c251a89aa5ea5ff76483752fe71db"
EVAL_SHA = "fab23f406403ab05fec0403aaead541c3e268ae1ae4b6f569949ca52ffa59e0b"
MODEL = "codex_cli/gpt-6.2-sol"
FICTION = set("童话-寓言 日常故事 游戏小说 玄幻小说 情感故事 奇幻-魔幻故事 历史故事 武侠小说 仙侠小说 体育小说 科幻故事 军事小说 古装小说 悬疑-推理故事 小说-故事".split())
OTHER = {"角色扮演": "role", "剧本-脚本": "script", "诗歌": "poetry"}


def length_slice(source, a, b):
    require(a > 0 and b > 0, "empty passage")
    low, high = (90, 110) if source == "lamp" else (75, 130)
    return "shorter" if 100*a < low*b else "longer" if 100*a > high*b else "within"


def allowed(row, assets, purpose="judge", destination=MODEL):
    if (purpose, destination) != ("judge", MODEL) or row["partition"] != "eval" or row["parents"]:
        raise PermissionError("denied purpose, partition or lineage")
    source = row["source"]
    if source not in assets or row["asset"] not in assets[source]:
        raise PermissionError("unapproved source")
    if source == "lamp" and row.get("direction") != "professional_edit_proxy":
        raise PermissionError("expected official test")
    return tuple(row["sides"])


def load():
    # Pin COMPLETE, every output, the reviewed manifest and source files independently.
    folder = ROOT / RELEASE
    report = json.loads((folder / "COMPLETE.json").read_text())
    files = report.pop("files")
    require(fingerprint(canonical(report)) == RELEASE and digest(LOCK) == report["lock"] == LOCK_SHA
            and files["eval.jsonl"] == EVAL_SHA and set(files) == {"index.sqlite","eval.jsonl","quarantine.jsonl"}
            and all(digest(folder / name) == value for name,value in files.items()), "release drift")
    lamp = professional_asset()
    assets = {"lamp": {lamp["sha256"]}, "wpb": set()}
    raw = {}
    for asset in [lamp, *(a for a in locked() if a["source"] == "wpb")]:
        sha = asset["sha256"]
        path = ROOT / asset["path"] if asset == lamp else ROOT / "raw/wpb" / asset["revision"] / asset["path"]
        require(digest(path) == sha, "raw source drift")
        raw[sha] = json.loads(path.read_text())
        assets[asset["source"]].add(sha)
    result, excluded = [], Counter()
    seen = set()
    with (folder / "eval.jsonl").open() as stream:
        for row in map(json.loads, stream):
            if row["source"] == "lamp" and row["asset"] != lamp["sha256"]:
                excluded["wq_order_rows"] += 1
                continue
            a,b = allowed(row, assets)
            source = row["source"]
            upstream = raw[row["asset"]][int(row["upstream_id"])]
            tag = row["tag"]
            if source == "wpb":
                yes,no = upstream["chosen"],upstream["rejected"]
                require(a == yes["response"] and b == no["response"] and yes["score"] > no["score"], "WPB mismatch")
                genre = "fiction" if tag in FICTION else OTHER.get(tag, "outside_or_unmapped")
                models = [yes["model"], no["model"]]
                supplied = [yes["word_len"], no["word_len"]]
            else:
                require(upstream["data-split"] == "test" and a == upstream["postedit"]
                        and b == upstream["preedit"], "LAMP mismatch")
                genre = "fiction" if tag.casefold() in ("fantasy","literary fiction") else "nonfiction"
                models, supplied = [upstream["source"]], None
            counts = [len(words(x)) for x in (a,b)]
            pair = tuple(sorted(fingerprint(" ".join(tokens(t))) for t in (a,b)))
            if not min(counts) or pair[0] == pair[1] or pair in seen:
                excluded[source+"_empty_identity_or_duplicate"] += 1
                continue
            seen.add(pair)
            result.append(dict(source=source, id=row["id"], group=row["group"], sides=(a,b),
                               genre=genre, models=models, counts=counts, upstream=supplied,
                               whitespace=[len(x.split()) for x in (a,b)],
                               length=length_slice(source, *counts), asset=row["asset"],
                               edits=len(upstream.get("fine_grained_edits", []))))
    return result, excluded


def select(rows, seed=17, n=20):
    """Round robin across length bands, with one pair per connected group."""
    samples = []
    for source in ("lamp", "wpb"):
        strata = defaultdict(list)
        for r in rows:
            if r["source"] != source or r["genre"] != "fiction":
                continue
            if source == "wpb" and r["length"] != "within":
                continue
            key = r["length"] if source == "lamp" else ("short" if r["counts"][0] < r["counts"][1] else "other")
            strata[key].append(r)
        rng = random.Random(f"{seed}:{source}")
        groups, chosen = set(), []
        for key in sorted(strata):
            rng.shuffle(strata[key])
        for batch in zip_longest(*(strata[k] for k in sorted(strata))):
            for r in batch:
                if r and r["group"] not in groups and len(chosen) < n:
                    groups.add(r["group"])
                    chosen.append(r)
        samples.append(chosen)
    return [r for batch in zip_longest(*samples) for r in batch if r]
