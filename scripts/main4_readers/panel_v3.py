"""R3 owner-only LAMP proposal. No live dispatch command or automatic advancement."""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from collections import Counter
from itertools import combinations, permutations
from pathlib import Path
from statistics import mean

from scripts.datasets.local_research.readers import ranking_rows
from scripts.datasets.local_research.view import private, token
from scripts.main4 import alignment, forms
from scripts.main4.common import ROOT, encode, require, sha
from scripts.main4_e2a.common import write
from scripts.main4_readers import benchmark, cache, panel_v2, r2
from scripts.main4_readers import reading_v3 as reader
from scripts.main4_readers.compile import restore
from scripts.main4_w1 import wire
from scripts.research_split import BASE, LOCK, asset, norm, read_json, verify
from scripts.research_split import sha as filehash
from scripts.sealed_exclusion import Exclusion

VERSION = "R3-unanimous-1"
R2 = "6b50fe2a66ddc2b4cfaa50f206c613685b09bd3f807c56b5b47ad8c49194e3c7"
DEST = panel_v2.PRIVATE / "main4-r3-proposal-01"
REGISTER = ROOT / "runs/rewrite-research/main4-r3-01"
EDGES = {"human_ai": (2, 1), "human_draft": (2, 0), "ai_draft": (1, 0)}


def family(r):
    return {norm(t) for t in (*r.texts, r.prompt) if norm(t)}


def votes(r, arm):
    a, b = EDGES[arm]
    return sum(order.index(a) < order.index(b) for order in r.truth["choices"])


def full(r):
    return len({tuple(x) for x in r.truth["choices"]}) == 1


def inventory():
    """Recheck prior exposures, family, masks and all three texts before counting any edges."""
    first = r2.load(panel_v2.ORIGINAL / "study/host.json")
    second = r2.unpack(panel_v2.AREA / "host.json")
    require(
        token(first) == panel_v2.R1
        and token(second) == R2
        and first["index"] == second["index"]
        and second["prior"] == panel_v2.R1
        and len(first["keys"]) == 24
        and len(second["keys"]) == 20,
        "Panel drift",
    )
    for d in (panel_v2.HISTORY, panel_v2.AREA):
        stop = r2.load(d / "STOP")
        require(
            stop["remaining"] == 0
            and (d / "live/STOP").is_file()
            and stop["reconciliation"] == filehash(d / "reconciliation.json"),
            "Old study not closed",
        )
    blocked = {k["group"] for x in (first, second) for k in x["keys"]}
    require(len(blocked) == 44, "Missing reserved relatives")
    index = restore(panel_v2.ORIGINAL / "data", first["index"])
    m = read_json(LOCK)["portfolio_acquisition"]
    rows = list(ranking_rows(m, Counter()))
    examples = read_json(asset(m, "lamp", "Writing_Alignment/prompts/examples_to_use.json"))
    deny = {norm(x["paragraph"]) for items in examples.values() for x in items}
    past = {x["key"] for x in read_json(BASE.parent / "rd-v2/bias-audit/results.json")["rows"]}
    exposed = {index.entries[r.key].group for r in rows if r.locator in past}
    require(len(exposed) == 24, "Prior audit drift")
    reserved = blocked | exposed
    seen = set().union(*(family(r) for r in rows if index.entries[r.key].group in reserved))
    ix = Exclusion()
    pool = {}
    distribution = Counter()
    counts = Counter()
    for e, r in index.rows(rows, "develop", task="ranked"):
        counts["development"] += 1
        if e.group in reserved or family(r) & (deny | seen):
            continue
        counts["unreserved"] += 1
        if not r.truth["fiction"] or not r.truth["byte_pair"]:
            continue
        try:
            ix.check(list(r.texts))
        except ValueError:
            continue
        if any(
            re.search(
                r"(?i)\b(?:human[-_ ](?:written|edited|majority)|AI[-_ ](?:edited|generated)|rank_\d|instruction_id|postedit|preedit|ranking_batch)\b",
                t,
            )
            for t in r.texts
        ):
            continue
        require(
            e.group not in pool
            and len(r.truth["choices"]) == 3
            and all(sorted(x) == [0, 1, 2] for x in r.truth["choices"]),
            "Ambiguous group",
        )
        pool[e.group] = r
        counts["eligible"] += 1
        counts["full_order"] += full(r)
        counts["normalized_master"] += r.truth["exact"]
        for arm, (a, b) in EDGES.items():
            n = votes(r, arm)
            sizes = [len(benchmark.words(r.texts[j])) for j in (a, b)]
            direction = (
                "equal_length"
                if sizes[0] == sizes[1]
                else "shorter"
                if sizes[0] < sizes[1]
                else "longer"
            )
            category = "first" if n == 3 else "second" if n == 0 else "divided"
            distribution[f"{arm}/{category}/{direction}"] += 1
    counts["pairwise_unanimous_union"] = sum(
        any(votes(r, arm) in (0, 3) for arm in ("human_ai", "ai_draft")) for r in pool.values()
    )
    return index.digest, pool, dict(counts=counts, distribution=distribution)


def observation(r, arm):
    a, b = EDGES[arm]
    return benchmark.observation(
        "", "", r.texts[a], r.texts[b], votes(r, arm) == 3, "unanimous", {}, edit=True
    )


def select(pool):
    """Search over compatible triples jointly. Never use model or marker scores for selection."""
    edges = {
        arm: {g: observation(r, arm) for g, r in pool.items() if full(r)}
        for arm in ("human_ai", "ai_draft")
    }
    ai = edges["ai_draft"]
    wins = sorted(g for g, d in ai.items() if d["yes"] and d["ratio"] != 1)
    losses = sorted(g for g, d in ai.items() if not d["yes"] and d["ratio"] != 1)
    ceiling = {g for g, d in edges["human_ai"].items() if d["yes"] and d["ratio"] != 1}
    require(
        len(losses) == 3 and len(wins) >= 3 and len(ceiling) >= 6, "Changed unanimous inventory"
    )
    best = None
    for pos in permutations(wins, 3):
        pairs = list(zip(pos, losses, strict=True))
        if any((ai[x]["ratio"] < 1) != (ai[y]["ratio"] < 1) for x, y in pairs):
            continue
        gap = sum(abs(ai[x][k] - ai[y][k]) for x, y in pairs for k in ("ratio", "extent"))
        for hs in combinations(sorted(ceiling - set(losses) - set(pos)), 6):
            delta = abs(sum(edges["human_ai"][g]["ratio"] < 1 for g in hs) - 3)
            quality = (
                delta,
                gap,
                -sum(pool[g].truth["exact"] for g in hs),
                token([VERSION, hs, pairs]),
            )
            if best is None or quality < best[0]:
                best = quality, hs, pairs
    require(best is not None, "No disjoint unanimous match")
    _, hs, pairs = best
    # Each arm starts with each text type three times. Both orders always run.
    ceiling_order = sorted(hs, key=lambda g: token([VERSION, "ceiling", g]))
    paired = sorted(pairs, key=token)
    sequence = []
    for i, (x, y) in enumerate(paired):
        for j, g in enumerate((x, y) if int(token([x, y])[-1], 16) % 2 else (y, x)):
            h = ceiling_order[2 * i + j]
            flip = (i + int(ai[g]["yes"])) % 2
            block = [("human_ai", h, (2 * i + j) % 2), ("ai_draft", g, flip)]
            sequence.extend(block[::-1] if int(token([VERSION, g, h])[-1], 16) % 2 else block)
    require(len({g for _, g, _ in sequence}) == 12, "Reused group")
    stats = {
        k: dict(
            mean=mean(abs(ai[x][k] - ai[y][k]) for x, y in pairs),
            maximum=max(abs(ai[x][k] - ai[y][k]) for x, y in pairs),
        )
        for k in ("ratio", "extent")
    }
    return sequence, stats


def check_forms(selected):
    """Second join using the displayed strings, instruction and rank fields, not reused row IDs."""
    pairs = {frozenset(r.texts): g for g, r in selected.items()}
    require(len(pairs) == len(selected), "Sibling collision")
    counts = Counter()
    actual = {k: [] for k in selected}
    files = read_json(LOCK)["portfolio_acquisition"]["lamp"]["files"]
    for name, rec in files.items():
        if "preference_ranking/batch" not in name or not name.endswith("_rankings.json"):
            continue
        forms_by_id = {
            q["instruction_id"]: q for q in read_json(verify(files[name.replace("_rankings", "")]))
        }
        for rank in read_json(verify(rec)):
            f = forms_by_id[rank["instruction_id"]]
            g = pairs.get(frozenset(f["responses"]))
            if g is None:
                continue
            r = selected[g]
            tagged = {
                f["mapping"][f"Response {i}"]: text for i, text in enumerate(f["responses"], 1)
            }
            require(
                tuple(tagged[k] for k in ("AI-generated", "AI-edited", "Human-edited")) == r.texts
                and f["instruction"] == r.prompt,
                "Wrong displayed versions",
            )
            positions = {f"Response {j}": r.texts.index(t) for j, t in enumerate(f["responses"], 1)}
            actual[g].append([positions[rank[f"rank_{j}"]] for j in (1, 2, 3)])
            counts[g] += 1
    require(
        counts == Counter({k: 3 for k in selected})
        and all(sorted(actual[g]) == sorted(r.truth["choices"]) for g, r in selected.items()),
        "Missing or altered ranking",
    )


def build():
    binding, pool, report = inventory()
    sequence, gaps = select(pool)
    check_forms(pool)
    used = set()
    keys = []
    packets = []
    reference = Counter()
    shortcuts = cache.reward()
    coverage = []
    for arm, g, first in sequence:
        r = pool[g]
        require(not used.intersection(family(r)), "Sibling leak")
        used.update(family(r))
        a, b = EDGES[arm]
        x, y = r.texts[a], r.texts[b]
        winner = "first" if votes(r, arm) == 3 else "second"
        pair = reader.pair(x, y)
        refs = forms.projected(pair[0])["references"]
        diffs = len(alignment.atoms(*sorted((x, y), key=lambda t: (sha(t), t))))
        coverage.append(len(refs) / diffs)
        scores = benchmark.compare(x, y, shortcuts, {})
        keys.append(
            dict(
                arm=arm,
                group=g,
                first=first,
                winner=winner,
                record=r.key,
                scores={k: scores[k] for k in ("longer", "shorter", "marker", "style", "wqrm")},
            )
        )
        for k, v in (
            ("pairs", 1),
            ("shorter", len(benchmark.words(x)) < len(benchmark.words(y))),
            ("first_wins", winner == "first"),
            ("first_shown", not first),
            ("supported", bool(refs)),
            ("master_triple", r.truth["exact"]),
            ("changes", diffs),
            ("references", len(refs)),
        ):
            reference[f"{arm}/{k}"] += v
        packets.extend(pair[:: 1 - 2 * first])
    stats = report | dict(selected=reference, gaps=gaps, min_reference_fraction=min(coverage))
    host = dict(
        version=VERSION,
        reader=reader.VERSION,
        keys=keys,
        requests=[token(p) for p in packets],
        authorized=0,
        cap=24,
        roles=dict(literary=24, writer=0, repair=0, fidelity=0, research=0),
        model="gpt-6.2-sol",
        effort="medium",
        subscription_only=True,
        wall_seconds=1500,
        retries=0,
        promotion=False,
        max_invalid=2,
        max_loops=2,
        first_pair_review=True,
        index=binding,
        excluded=[panel_v2.R1, R2],
        summary=token(stats),
    )
    reader.validate(host, packets, token(host))
    return host, packets, stats


def prepare():
    """Pin executable code and the intended route locally. Never launch a client."""
    require(
        os.environ.get("HARNESS2_NO_DOTENV") == "1"
        and sys.dont_write_bytecode
        and __debug__
        and Path.cwd() == ROOT,
        "Offline research environment",
    )
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    require(
        not subprocess.check_output(
            ["git", "status", "--porcelain", "--", "scripts", "harness2", "sandbox"]
        ),
        "Uncommitted implementation",
    )
    for row in (REGISTER / "registration.sha256").read_text().splitlines():
        pin, path = row.split("  ", 1)
        require(filehash(ROOT / path) == pin, "Protocol drift")
    host, packets, stats = build()
    route = wire.signature()
    require(
        route["model"] == host["model"]
        and route["effort"] == host["effort"]
        and not route["start_options"]["allowProviderModelFallback"]
        and route["automatic_retries"] == 0
        and route["model_turns_per_job"] == 1,
        "Changed route",
    )
    host.update(
        commit=commit,
        registration=filehash(REGISTER / "registration.sha256"),
        route=token(route),
        capacity=r2.capacity(packets),
    )
    reader.validate(host, packets, token(host))
    return host, packets, stats


def freeze():
    private(DEST.parent)
    require(not os.path.lexists(DEST), "Preserve the prior plan")
    host, packets, stats = prepare()
    DEST.mkdir(mode=0o700)
    for i, p in enumerate(packets, 1):
        write(f"packets/{i:02d}/input.json", encode(p), base=DEST)
    r2.save(DEST / "host.json", host)
    r2.save(DEST / "summary.json", stats)
    write("NO_AUTHORITY", dict(binding=token(host), authorized=0), base=DEST)
    return token(host)


def verify_plan(binding):
    private(DEST)
    host, packets, stats = prepare()
    require(
        token(host) == binding
        and r2.unpack(DEST / "host.json") == host
        and r2.unpack(DEST / "summary.json") == stats
        and r2.load(DEST / "NO_AUTHORITY") == dict(binding=binding, authorized=0),
        "Proposal mismatch",
    )
    require(len(list((DEST / "packets").rglob("input.json"))) == 24, "Unexpected projections")
    for i, p in enumerate(packets, 1):
        path = DEST / f"packets/{i:02d}/input.json"
        require(r2.load(path) == p and filehash(path) == host["requests"][i - 1], "Packet drift")
    return dict(
        binding=binding, authorized=0, verified=len(packets), capacity=host["capacity"], **stats
    )


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["count", "freeze", "verify"])
    cli.add_argument("binding", nargs="?")
    args = cli.parse_args()
    if args.action == "count":
        print(encode(inventory()[2]))
    elif args.action == "freeze":
        print(encode(dict(binding=freeze(), authorized=0)))
    else:
        print(encode(verify_plan(args.binding)))
