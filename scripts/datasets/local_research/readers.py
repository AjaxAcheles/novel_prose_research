"""Opt-in adapters for local research. Only host-side code imports this module."""

from __future__ import annotations

import csv
import gzip
import io
import json
import re
from collections import Counter, defaultdict
from html import unescape
from pathlib import Path

from scripts.datasets.book_checks import work
from scripts.datasets.build_calibration import load
from scripts.datasets.isolation import fingerprint
from scripts.datasets.local_research.view import Sample, token
from scripts.main4.common import require
from scripts.research_bias import ranking
from scripts.research_cases import digest
from scripts.research_data import verify_release
from scripts.research_split import (
    BASE,
    DATA,
    LOCK,
    ROOT,
    archive,
    asset,
    catalog,
    lamp,
    norm,
    parquet,
    read_json,
    sha,
    taste,
    verify,
)

MANIFEST = "9a4dbe27435c1872e53f67914dcdd4d6a54c251a89aa5ea5ff76483752fe71db"
FICTION = {"literary fiction", "fantasy", "fantasy/horror"}
FILES = (
    "references/manifest.json",
    "runs/reference-expansion/v1/registry.json",
    "runs/reference-expansion/v2-staging/registry.json",
)


def inventory():
    require(sha(LOCK) == MANIFEST, "New inventory needs a new partition release")
    m = read_json(LOCK)["portfolio_acquisition"]
    require(set(m) == set(read_json(DATA / "provenance.json")), "Reconcile new acquisitions")
    known = set()
    for e in m.values():
        for name, f in e["files"].items():
            known.add(f["path"])
            if name == "keys.zip":  # No decryption or inspection of keys.
                require((DATA / f["path"]).stat().st_size == f["bytes"], "Unexpected archive size")
                continue
            verify(f)
            if "eval_path" in f:
                verify(f | dict(path=f["eval_path"]))
                known.add(f["eval_path"])
    files = {
        str(p.relative_to(DATA))
        for folder in ("intake", "raw", "models", "train", "eval")
        for p in (DATA / folder).rglob("*")
        if p.is_file()
    }
    copies = files - known
    for p in copies:
        q = Path(p)
        require(not (DATA / p).is_symlink(), "Linked object")
        if q.parts[0] == "intake":
            require(
                ".cache" in q.parts
                and (q.suffix in {".lock", ".metadata"} or q.name == ".gitignore"),
                "Unexpected extra download",
            )
        elif q.parts[0] == "raw":
            require(sha(DATA / p) == read_json(LOCK)["assets"][0]["sha256"], "Mirror drift")
        else:
            require(
                q.parts[0] in {"train", "eval"}
                and q.parts[1] in {"lamp", "tmas"}
                and q.suffix in {".json", ".jsonl"},
                "Unlisted release",
            )
    for part in ("train", "validation", "test"):
        lamp(m, part)
    require(len(m) == 28 and len(known - files) == 0, "Inventory drift")
    return m, Counter("/".join(p.split("/")[:2]) for p in copies)


def ranking_rows(m, counts):
    """Join exact forms, checking the original instruction rather than guessing from an ID."""
    prompts = defaultdict(set)
    official = defaultdict(list)
    for r in read_json(asset(m, "lamp", "Writing_Alignment/LAMP/LAMP-train-val-test.json")):
        official[norm(r["preedit"])].append(r)
    for n in m["lamp"]["files"]:
        if (
            "preference_ranking/batch" not in n
            or not n.endswith(".json")
            or n.endswith("_rankings.json")
        ):
            continue
        if re.search(r"/batch\d+\.json$", n):
            continue
        i = int(re.search(r"/batch(\d+)/", n)[1])
        for f in read_json(asset(m, "lamp", n)):
            mapping = f["mapping"]
            texts = {mapping[f"Response {j}"]: t for j, t in enumerate(f["responses"], 1)}
            prompts[digest([i, texts])].add(f["instruction"])
    for i, t, v, matches in ranking(m):
        key = digest([i, t])
        require(len(prompts[key]) == 1, "Inconsistent form instruction")
        question = next(iter(prompts[key]))
        d, a, h = [t[x] for x in ("AI-generated", "AI-edited", "Human-edited")]
        complete = len(v) == 3
        counts["ranking_votes"] += len(v)
        counts["ranking_complete" if complete else "ranking_partial"] += 1
        exact = [r for r in matches if norm(r["postedit"]) == norm(h)]
        same = [r for r in matches if norm(r["instruction"]) == norm(question)]
        raw = [r for r in same if r["preedit"] == d and r["AI-edited"] == a]
        # Strict eligibility is a task-specific join. No genre inferred from a sibling.
        official_rows = [r for r in official[norm(d)] if norm(r["instruction"]) == norm(question)]
        if complete:
            for tag, rows in (
                ("batch_pair", matches),
                ("batch_triple", exact),
                ("pair_prompt", same),
                ("byte_pair_prompt", raw),
                ("official_draft_prompt", official_rows),
            ):
                counts[tag] += len(rows) == 1
        genre = same[0]["type"].casefold() if len(same) == 1 else "unknown"
        fiction = genre in FICTION and all(r["type"].casefold() in FICTION for r in official_rows)
        truth = dict(
            choices=[
                [["AI-generated", "AI-edited", "Human-edited"].index(j) for j in order]
                for order in v
            ],
            fiction=fiction,
            exact=len(exact) == 1,
            byte_pair=len(raw) == 1,
        )
        yield Sample(
            "lamp",
            "ranked" if complete else "partial",
            "forms",
            key,
            (d, a, h),
            truth,
            question,
            exposure="diagnostic",
        )


def preferences(m, counts):
    yield from ranking_rows(m, counts)
    # Master rows supply lineage only. Their fourth text never enters a rank or choice.
    for i in range(1, 8):
        for j, r in enumerate(
            read_json(
                asset(m, "lamp", f"Writing_Alignment/preference_ranking/batch{i}/batch{i}.json")
            )
        ):
            yield Sample(
                "lamp",
                "lineage",
                "masters",
                f"{i}-{j}",
                tuple(
                    x
                    for field in ("preedit", "postedit", "AI-edited", "Human-Written")
                    if (x := r.get(field)) and x.strip()
                ),
                prompt=r["instruction"],
                exposure="diagnostic",
            )
    published = read_json(asset(m, "lamp", "Writing_Alignment/LAMP/LAMP-train-val-test.json"))
    for i, r in sorted(enumerate(published), key=lambda x: x[1]["data-split"] != "test"):
        yield Sample(
            "lamp",
            "professional",
            r["data-split"],
            str(i),
            (r["preedit"], r["postedit"]),
            dict(proxy=True, fiction=r["type"].casefold() in FICTION),
            r["instruction"],
            exposure="diagnostic",
        )
    for i, r in enumerate(
        read_json(asset(m, "lamp", "WritingRewards/WQ-benchmark-data/wq_lamp-test.json"))
    ):
        yield Sample(
            "lamp",
            "wq-derived",
            "test",
            str(i),
            (r["paragraph1"], r["paragraph2"]),
            exposure="diagnostic",
        )
    # Reconstruct all upstream WPB prompts. Only retained rows receive preference coverage.
    rows, _ = load()
    safe = {r["id"]: r for r in rows if r["source"] == "wpb"}
    for n, f in m["wpb"]["files"].items():
        for i, r in enumerate(read_json(asset(m, "wpb", n))):
            k = token([f["sha256"], str(i)])
            a, b = (r[x]["response"] for x in ("chosen", "rejected"))
            prior = safe.get(k)
            if prior:
                require(tuple(prior["sides"]) == (a, b), "WPB release mismatch")
            # Random canonical side independent of human preference. The judge never gets k.
            bit = int(k[-1], 16) % 2
            texts = (a, b) if not bit else (b, a)
            links = ("wpb:" + str(r["prompt_id"]),)
            if prior:
                links += ("old:" + prior["group"],)
            yield Sample(
                "wpb",
                "response",
                "english",
                k,
                texts,
                dict(choice=bit, fiction=bool(prior and prior["genre"] == "fiction")),
                r["prompt"],
                links,
                "diagnostic" if prior else "blocked",
            )


def csv_rows(z, suffix):
    path = next(n for n in z.namelist() if n.endswith(suffix))
    with z.open(path) as stream:
        yield from csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8-sig"))


def literature(m, counts):
    votes = defaultdict(list)
    tasks = {r["id"]: r for r in taste(m)}
    with archive(m, "literarytaste") as z:
        for r in csv_rows(z, "/annotated_instances.csv"):
            # Ignore the respondent fields, survey and free text.
            selections = [
                i
                for i, k in enumerate(("Text A", "Text B", "I am not sure"))
                if r["preference:::" + k]
            ]
            if not selections:
                counts["survey_only"] += 1
                continue
            require(len(selections) == 1, "Multiple votes per row")
            row = tasks[r["instance_id"]]
            require(r["displayed_text"] == row["text"], "Reader saw different variants")
            votes[r["instance_id"]].append(selections[0])
    trains = set()
    for r in tasks.values():

        def plain(x):
            return norm(unescape(re.sub(r"<[^>]*>", " ", x)))

        left, right = r["text"].split("Text B", 1)
        require(
            "Text A" in left
            and plain(r["text1"]) in plain(left)
            and plain(r["text2"]) in plain(right),
            "Unverified presentation order",
        )
        v = votes.pop(r["id"])
        require(len(v) == 3, "Incomplete judgments")
        counts["taste_unsure"] += v.count(2)
        counts["taste_decisive"] += max(v.count(0), v.count(1)) >= 2
        links = []
        for k in ("text1", "text2"):
            source = r[k + "_source"].removeprefix("llm_")
            code = r[k + "_id"].removeprefix("llm_")
            links.append(source + ":" + code.rsplit("_", 1)[0])
            for pg in re.findall(r"PG(\d+)_", code):
                links.append("pg:" + pg)
            for name in re.findall(r"(example_\d+)_train", code):
                links.append("train:" + name)
                trains.add(name)
            if r[k + "_original"].strip():
                links.append("content:" + fingerprint(norm(r[k + "_original"])))
        yield Sample(
            "literarytaste",
            r["type"],
            "published",
            r["id"],
            (r["text1"], r["text2"]),
            v,
            links=tuple(links),
            exposure="diagnostic",
        )
    require(not votes, "Unmatched judgments")
    avoid = set(read_json(DATA / "tmas-quarantine.json"))
    for part in ("train", "validation", "test"):
        with verify(m["tmas"]["checks"][part]).open() as f:
            for r in map(json.loads, f):
                name = r["example_id"]
                counts["tmas_train_linked"] += part == "train" and name in trains
                yield Sample(
                    "tmas",
                    "continuation",
                    part,
                    name,
                    (r["targets"],),
                    prompt=r["inputs"],
                    links=(part + ":" + name,),
                    exposure="blocked" if part + "/" + name in avoid else "used",
                )
    for i, r in enumerate(parquet(asset(m, "litbench", "data/train-00000-of-00001.parquet"))):
        bit = int(token(("story-pair", i))[-1], 16) % 2
        pair = (r["chosen_story"], r["rejected_story"])
        yield Sample(
            "litbench",
            "story-pair",
            "released-test",
            str(i),
            pair[::-1] if bit else pair,
            bit,
            r["prompt"],
            tuple("comment:" + r[k + "_comment_id"] for k in ("chosen", "rejected")),
            "indexed",
        )


def past(m, counts):
    verify_release()
    proof = BASE.parent / "rd-v2/track-a"
    spent = {x["component"] for x in read_json(proof / "confirmation/rows.json")}
    require((proof / "exposed.lock").is_file() and len(spent) == 181, "Spent confirmation changed")
    for role in ("fit", "explore", "confirm"):
        rows = read_json(BASE / f"split/{role}.json")
        seen = set()
        for r in rows:
            seen.add(r["component"])
            yield Sample(
                r["source"],
                "prior",
                role,
                r["id"],
                (r["before"], r["after"]),
                links=("old:" + str(r["component"]),),
                exposure="used",
            )
        if role == "confirm":
            require(spent <= seen, "Missing spent groups")
            counts["spent_confirm"] = len(spent)
    for i in read_json(BASE / "split/books.json"):
        yield Sample(
            "clipper-chapters",
            "reservation",
            "rd1",
            i["gutenberg_id"],
            (i["sha256"],),
            links=("pg:" + i["gutenberg_id"],),
            exposure="reserved",
        )


def book_links(i, title, author):
    return ("pg:" + str(i), "edition:" + token(work(title, author)))


def books(m, counts):
    # Metadata only. No open of any reference or benchmark passage.
    require(len(catalog()[2]) == 103, "Changed reference collection")
    for name in FILES:
        for b in read_json(ROOT / name)["books"]:
            if not b.get("clean_sha256"):
                counts["missing_local_books"] += 1
                continue
            links = ["edition:" + token(work(b["title"], b["author"]))]
            links.extend(
                "pg:" + i
                for i in re.findall(
                    r"gutenberg\.org/(?:ebooks|cache/epub|files)/(\d+)", json.dumps(b)
                )
            )
            yield Sample(
                "reference-register",
                "lineage",
                name,
                b["book_id"],
                (b["clean_sha256"],),
                links=tuple(links),
                exposure="blocked" if "test" in b["split"] else "used",
            )
    for s in ("litbank", "clipper-chapters"):
        excluded = set(read_json(DATA / (s + "-excluded.json")))
        with archive(m, s) as z:
            if s == "litbank":
                rows = [
                    (i, t, a)
                    for i, a, t in re.findall(
                        r"^\|(\d+)\|[^|]*\|([^|]*)\|([^|]*)\|",
                        z.read(z.namelist()[0] + "README.md").decode(),
                        re.M,
                    )
                ]
            else:
                rows = [
                    (r["book_name"], r["title"], r["author"])
                    for r in csv_rows(z, "/data/books/gutenberg.csv")
                ]
            for i, t, a in rows:
                yield Sample(
                    s,
                    "catalogue",
                    "published",
                    i,
                    (token((s, i)),),
                    links=book_links(i, t, a),
                    exposure="used" if i in excluded else "indexed",
                )
    for n in m["litbank-mirror"]["files"]:
        if not n.endswith(".parquet"):
            continue
        for i, r in enumerate(
            parquet(asset(m, "litbank-mirror", n), ["doc_name", "meta_info", "original_text"])
        ):
            meta = r["meta_info"]
            yield Sample(
                "litbank-mirror",
                "annotated-work",
                n.split("/")[0],
                f"{n}:{i}",
                (r["original_text"],),
                links=book_links(meta["gutenberg_id"], meta["title"], meta["author"]),
                exposure="indexed",
            )
    columns = ["book_name", "book_title", "book_author", "true_claim", "false_claim", "claim_type"]
    for n in m["clipper"]["files"]:
        if n.endswith(".parquet"):
            for i, r in enumerate(parquet(asset(m, "clipper", n), columns)):
                bit = int(token((n, i))[-1], 16) % 2
                pair = (r["true_claim"], r["false_claim"])
                if not all(t and t.strip() for t in pair):
                    counts["empty_claims"] += 1
                    continue
                yield Sample(
                    "clipper",
                    "claim",
                    Path(n).name.split("-")[0],
                    f"{n}:{i}",
                    pair[::-1] if bit else pair,
                    bit,
                    links=book_links(r["book_name"], r["book_title"], r["book_author"]),
                    exposure="indexed",
                )


def auxiliary(m, counts):
    """One record per scientific unit. Neither mirror rows nor automatic judgments are readers."""
    for part in ("train", "test"):
        # This mirror wraps edits in instructions. Locate full lines exactly. Unlinked
        # wrappers are unusable as independent evidence regardless of their filename.
        reference = {
            norm(t): t
            for r in read_json(asset(m, "lamp", "Writing_Alignment/LAMP/LAMP-train-val-test.json"))
            for t in (r["preedit"], r["postedit"])
        }
        for i, line in enumerate(
            asset(m, "lamp-mirror", part + "_dataset.json").read_text().splitlines()
        ):
            matches = tuple(
                dict.fromkeys(
                    reference[x]
                    for msg in json.loads(line)["messages"]
                    for s in msg["content"].splitlines()
                    if (x := norm(s)) in reference
                )
            )
            if not matches:
                counts["mirror_unverified"] += 1
                continue
            yield Sample("lamp-mirror", "lineage", part, str(i), matches, exposure="diagnostic")
    story = read_json(asset(m, "storysumm", "storysumm.json"))
    annotated = read_json(asset(m, "storysumm", "storysumm_w_subj.json"))
    for i, r in story.items():
        require(
            all(r[k] == annotated[i][k] for k in ("story", "summary", "label", "story-id")),
            "StorySumm drift",
        )
        yield Sample(
            "storysumm",
            "summary",
            r["split"],
            i,
            (r["story"], " ".join(r["summary"])),
            (r["label"], r["errors"], annotated[i]["subjective"]),
            links=("story:" + str(r["story-id"]),),
            exposure="indexed",
        )
    with archive(m, "squality") as z:
        for n in z.namelist():
            if "/v1-2/txt/" in n and n.endswith(".jsonl"):
                for i, r in enumerate(map(json.loads, z.open(n))):
                    qa = r["questions"][0]
                    require(str(qa["question_number"]) == "1", "Unexpected reference question")
                    yield Sample(
                        "squality",
                        "reference-summary",
                        Path(n).stem,
                        str(i),
                        (r["document"],),
                        qa["responses"],
                        "",
                        ("passage:" + str(r["metadata"]["passage_id"]),),
                        "indexed",
                    )
    for name in ("iterater-sent", "iterater-doc"):
        for n in m[name]["files"]:
            if n.endswith(".json"):
                for i, r in enumerate(map(json.loads, asset(m, name, n).open())):
                    suffix = "sent" if name == "iterater-sent" else "revision"
                    texts = (r["before_" + suffix], r["after_" + suffix])
                    if not all(x and x.strip() for x in texts):
                        counts["empty_iterater"] += 1
                        continue
                    yield Sample(
                        name,
                        "sentence-edit" if name == "iterater-sent" else "document-edit",
                        Path(n).stem,
                        str(i),
                        texts,
                        r.get("labels", r.get("edit_actions")),
                        links=("document:" + r["doc_id"],),
                        exposure="indexed",
                    )
    for n in m["helpsteer3"]["files"]:
        if n.endswith("gz"):
            with gzip.open(asset(m, "helpsteer3", n)) as f:
                for i, r in enumerate(map(json.loads, f)):
                    keys = (
                        ["edited_response"]
                        if "edited_response" in r
                        else ["good_edited_response", "bad_edited_response"]
                    )
                    texts = tuple(r[k] for k in ["original_response", *keys])
                    if not all(isinstance(t, str) and t.strip() for t in texts):
                        counts["empty_helpsteer"] += 1
                        continue
                    context = "\n".join(x["content"] for x in r["context"] if x["content"])
                    if len(texts) == 3:
                        bit = int(token([n, i])[-1], 16) % 2
                        texts = (texts[0], texts[1 + bit], texts[2 - bit])
                    yield Sample(
                        "helpsteer3",
                        "general-edit" if len(texts) == 2 else "edit-quality",
                        n.split(".")[0],
                        str(i),
                        texts,
                        bit if len(texts) == 3 else None,
                        context,
                        exposure="indexed",
                    )
    for n in m["paws"]["files"]:
        if n.endswith("parquet"):
            for i, r in enumerate(parquet(asset(m, "paws", n))):
                yield Sample(
                    "paws",
                    "paraphrase",
                    Path(n).name.split("-")[0],
                    str(i),
                    (r["sentence1"], r["sentence2"]),
                    r["label"],
                    exposure="indexed",
                )
    for n in m["plagia"]["files"]:
        if n.endswith("parquet"):
            for r in parquet(asset(m, "plagia", n)):
                query = "original_text_id" in r
                link = r["original_text_id"] if query else r["_id"]
                if not r["text"] or not r["text"].strip():
                    counts["empty_plagia"] += 1
                    continue
                yield Sample(
                    "plagia",
                    "copy-query" if query else "copy-source",
                    Path(n).stem,
                    r["_id"],
                    (r["text"],),
                    r.get("label"),
                    links=("reuse:" + str(link),) if link else (),
                    exposure="used" if not link else "indexed",
                )
    for i, r in enumerate(
        parquet(
            asset(m, "scp", "data/train-00000-of-00001.parquet"),
            ["tale_id", "content", "author", "hubs"],
        )
    ):
        if not r["content"] or not r["content"].strip():
            counts["empty_scp"] += 1
            continue
        links = ("tale:" + str(r["tale_id"]),) + (
            ("scp-author:" + r["author"],) if r["author"] else ()
        )
        yield Sample(
            "scp", "unlabelled", "train", str(i), (r["content"],), links=links, exposure="used"
        )
    with archive(m, "slopbench") as z:
        p = next(n for n in z.namelist() if n.endswith("/outputs.jsonl"))
        for i, r in enumerate(map(json.loads, z.open(p))):
            if not r["text"] or not r["text"].strip():
                counts["empty_slopbench"] += 1
                continue
            yield Sample(
                "slopbench",
                "stock-probe",
                "generated",
                str(i),
                (r["text"],),
                prompt=r["user_prompt"],
                links=("scenario:" + r["scenario_id"],),
                exposure="indexed",
            )
    prompts = {r["id"]: r["prompt"] for r in parquet(asset(m, "constory", "prompts.parquet"))}
    counts["constory_prompts"] = len(prompts)
    for i, r in enumerate(parquet(asset(m, "constory", "stories.parquet"))):
        require(prompts[r["id"]] == r["prompt"], "Prompt reuse conflict")
        text = r["generated_story"]
        if not text or not text.strip():
            counts["empty_constory"] += 1
            continue
        yield Sample(
            "constory",
            "consistency-probe",
            "generated",
            str(i),
            (text,),
            prompt=r["prompt"],
            links=("constory:" + str(r["id"]),),
            exposure="indexed",
        )


def release():
    """Compile only from the complete pinned directory. Keep all host data local."""
    from scripts.datasets.local_research.view import GRANT, VERSION, Index

    m, extra = inventory()
    counts = Counter()
    sample = []

    def rows():
        for adapter in (preferences, literature, past, books, auxiliary):
            seen = set()
            for r in adapter(m, counts):
                if adapter in (preferences, literature) or (
                    r.task not in seen and r.task != "prior"
                ):
                    sample.append(r)
                    seen.add(r.task)
                yield r

    index = Index(rows())
    require(counts["spent_confirm"] == 181 and counts["tmas_train_linked"] == 123, "Lost exposures")
    sources = {}
    for s, e in m.items():
        by = Counter()
        tasks = Counter()
        for (src, task, part), n in index.counts.items():
            if src == s:
                by[part] += n
                tasks[task] += n
        sources[s] = dict(
            revision=e.get("revision"),
            files=len(e["files"]),
            bytes=sum(f["bytes"] for f in e["files"].values()),
            by=by,
            tasks=tasks,
        )

    def named(x):
        return {"/".join(k): v for k, v in x.items()}

    return (
        index,
        sample,
        dict(
            version=VERSION,
            grant=GRANT,
            inventory=MANIFEST,
            sources=sources,
            extras=extra,
            groups=index.groups,
            counts=counts,
            overlaps=named(index.overlaps),
            evidence=named(index.counts),
            upstream=named(index.parts),
            binding=index.digest,
        ),
    )
