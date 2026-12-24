"""Source-specific checks on local acquisition files."""
import csv
import io
import json
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from collections import Counter, defaultdict

from .acquire_portfolio import save, verify
from .fetch import budget
from .registry import require
from .isolation import fingerprint
from .overlap import audit


def lamp(root, entry, export=False):
    files = entry["files"]
    released = files["Writing_Alignment/LAMP/LAMP-train-val-test.json"]
    wq = files["WritingRewards/WQ-benchmark-data/wq_lamp-test.json"]
    data, pairs = [json.loads((root / f["path"]).read_text()) for f in (released, wq)]
    legacy_path = root / files["Writing_Alignment/LAMP/LAMP.json"]["path"]
    verify(legacy_path, None, "9f9cfc19056f86d6842243bb9f20687c705dfa575106cf366ee9ab9bd9b4c7dc")
    repaired, changes = re.subn(r"}(\s*\n\s*){", r"},\1{", legacy_path.read_text())
    legacy = json.loads(repaired)
    require(changes == 1 and len(legacy) == 1057 and
            sum(len(row["fine_grained_edits"]) for row in legacy) == 8035, "legacy inventory")
    counts = Counter(row["data-split"] for row in data)
    require(counts == {"train": 1000, "validation": 67, "test": 215}, "unexpected LAMP split")
    texts = defaultdict(set)
    ids = defaultdict(set)
    spans = Counter()
    genres = defaultdict(Counter)
    for row in data:
        split = row["data-split"]
        require(isinstance(row["fine_grained_edits"], list), "invalid edit list")
        spans[split] += len(row["fine_grained_edits"])
        genres[split][row["type"]] += 1
        ids[row["id"]].add(split)
        for key in ("preedit", "postedit"):
            if isinstance(row.get(key), str):
                texts[" ".join(row[key].split())].add(split)
    official_pairs = {tuple(sorted(" ".join(row[key].split()) for key in ("preedit", "postedit"))):
                      row["data-split"] for row in data}
    wq_pairs = {tuple(sorted(" ".join(pair[key].split()) for key in ("paragraph1", "paragraph2")))
                for pair in pairs}
    exact_pairs = Counter(official_pairs.get(pair, "unmatched") for pair in wq_pairs)
    text_hits = Counter()
    id_hits = Counter()
    for pair in pairs:
        hits = set()
        for key in ("paragraph1", "paragraph2"):
            hits.update(texts[" ".join(pair[key].split())])
        text_hits.update([",".join(sorted(hits)) or "unmatched"])
        id_hits.update([",".join(sorted(ids[pair["id"]] | ids[pair["original_id"]])) or "unmatched"])
    rows = [{"sides": [row["preedit"], row["postedit"]], "prompt": row["instruction"],
             "group": str(index), "partition": row["data-split"]} for index, row in enumerate(data)]
    overlap = audit(rows)
    exports = {}
    if export:
        from .isolation import tokens
        wq_text = {" ".join(tokens(pair[key])) for pair in pairs for key in ("paragraph1", "paragraph2")}
        excluded = set()
        train_candidates = []
        evaluation = defaultdict(list)
        for row, status in zip(data, rows):
            key = row["data-split"]
            if status["partition"] == "quarantine":
                excluded.add(str(row["id"]))
            elif key == "train":
                if any(" ".join(tokens(row[k])) in wq_text for k in ("preedit", "postedit")):
                    excluded.add(str(row["id"]))
                else:
                    train_candidates.append(row)
            else:
                evaluation[key].append(row)
        for split, values in {"train": train_candidates, **evaluation}.items():
            partition = "train" if split == "train" else "eval"
            dest = root / partition / "lamp" / entry["revision"] / (split + ".json")
            dest.parent.mkdir(parents=True, exist_ok=True)
            budget(root, released["bytes"])
            save(dest, values)
            size, digest = verify(dest, None, None)
            exports[split] = {"path": str(dest.relative_to(root)), "bytes": size,
                              "rows": len(values), "sha256": digest}
        exports["excluded_ids"] = len(excluded)
    return {"legacy": {"rows": len(legacy), "spans": 8035, "repair": "one missing comma before line 50 in memory only",
                       "fields": list(legacy[0])}, "exports": exports, "local_overlap": overlap, "splits": counts, "span_counts": spans, "genres": genres, "wq_exact_text_rows": text_hits,
            "wq_exact_id_rows": id_hits, "wq_exact_unordered_pairs": exact_pairs, "cross_split_texts": sum(len(v) > 1 for v in texts.values())}


def tmas(root, entry):
    files = entry["files"]
    verify(root / files["README.md"]["path"], None,
           "8943e8ecf08217d123424a3dfa8ca9ef484f1a58a24020383f1477681723c8e4")
    readme = (root / files["README.md"]["path"]).read_text()
    candidates = [text for text in re.findall(r"```python\s*\n(.*?)```", readme, re.S)
                  if "serialization.load_pem_private_key" in text]
    require(len(candidates) == 1, "published reader not found")
    reader = candidates[0]
    # Run only the reviewed publisher example from the pinned release.
    require(entry["revision"] == "e4910ea1d2bae82efcaf8ba9fde50ab3a419320e", "reader revision changed")
    report = {}
    with tempfile.TemporaryDirectory(dir=root) as work:
        folder = root.joinpath(work)
        (folder / "reader.py").write_text(reader)
        with zipfile.ZipFile(root / files["keys.zip"]["path"]) as keys:
            for name in ("skey.key", "private_key.pem"):
                info = keys.getinfo("keys/" + name)
                require(info.file_size <= 10_000, "invalid publisher key size")
                (folder / name).write_bytes(keys.read(info))
        prior_ids = set()
        prior_prompts = set()
        prior_targets = set()
        audit_rows = []
        for split, count in {"train": 123, "validation": 52, "test": 55}.items():
            filename = f"tell-me-a-story-{split}_encrypted.jsonl"
            raw = root / files[filename]["path"]
            budget(root, raw.stat().st_size * 3)
            shutil.copyfile(raw, folder / filename)
            subprocess.run([sys.executable, "-I", "reader.py", filename, "skey.key", "private_key.pem"],
                           cwd=folder, check=True, timeout=60)
            path = folder / filename.replace("_encrypted", "")
            rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
            require(len(rows) == count, "unexpected TMAS split count")
            ids, prompts, targets = set(), set(), set()
            for row in rows:
                require(set(row) == {"example_id", "inputs", "targets"} and
                        all(isinstance(v, str) and v.strip() for v in row.values()), "invalid TMAS row")
                require(row["example_id"] not in ids, "duplicate TMAS id")
                ids.add(row["example_id"])
                prompts.add(fingerprint(" ".join(row["inputs"].split())))
                targets.add(fingerprint(" ".join(row["targets"].split())))
                audit_rows.append({"sides": [row["targets"]], "prompt": row["inputs"],
                                   "group": split + "/" + row["example_id"], "partition": split})
            require(not (prompts & prior_prompts or targets & prior_targets),
                    "duplicate TMAS prompt or target across splits")
            reused_ids = len(ids & prior_ids)
            prior_ids.update(ids)
            prior_prompts.update(prompts)
            prior_targets.update(targets)
            partition = "train" if split == "train" else "eval"
            target = root / partition / "tmas" / entry["revision"] / f"{split}.jsonl"
            target.parent.mkdir(parents=True, exist_ok=True)
            size, digest = verify(path, None, None)
            if target.exists():
                verify(target, size, digest)
            else:
                path.replace(target)
            report[split] = {"path": str(target.relative_to(root)), "rows": count,
                             "bytes": size, "sha256": digest, "ids_reused_from_earlier_splits": reused_ids,
                             "schema": {"example_id": "str", "inputs": "str", "targets": "str"}}
    report["local_overlap"] = audit(audit_rows)
    rejected = [r["group"] for r in audit_rows if r["partition"] == "quarantine"]
    save(root / "tmas-quarantine.json", rejected)
    report["quarantined_groups"] = Counter(k.split("/")[0] for k in rejected)
    return report


def storysumm(root, entry):
    files = entry["files"]
    plain, subjective, human = [json.loads((root / files[name]["path"]).read_text()) for name in
                               ("storysumm.json", "storysumm_w_subj.json", "human_summaries.json")]
    shared = plain.keys() & subjective.keys()
    mismatches = sum(any(plain[k].get(field) != subjective[k].get(field) for field in ("split", "story-id", "story", "summary"))
                     for k in shared)
    human_ids = set(human)
    annotated_ids = {str(r["story-id"]) for r in plain.values()}
    rows = [{"sides": [row["story"], row["summary"] if isinstance(row["summary"], str) else " ".join(row["summary"])], "group": str(row["story-id"]),
             "partition": "eval"} for row in plain.values()]
    overlap = audit(rows)
    return {"local_overlap": overlap, "rows": len(plain), "splits": Counter(r["split"] for r in plain.values()),
            "subjective_rows": len(subjective), "unmatched_keys": len(plain.keys() ^ subjective.keys()),
            "join_mismatches": mismatches, "human_story_ids": len(human_ids),
            "human_unmatched_ids": len(human_ids - annotated_ids)}


def local_gutenberg():
    from .overlap import PROJECT
    ids = set()
    for path in ("references/manifest.json", "runs/reference-expansion/v1/registry.json",
                 "runs/reference-expansion/v2-staging/registry.json"):
        books = json.loads((PROJECT / path).read_text())["books"]
        for book in books:
            ids.update(re.findall(r"gutenberg\.org/(?:ebooks|cache/epub|files)/(\d+)", json.dumps(book)))
    return ids


def book_archives(root, name, entry):
    archive = next(root / x["path"] for x in entry["files"].values() if x["path"].endswith(".zip"))
    ids = local_gutenberg()
    with zipfile.ZipFile(archive) as files:
        if name == "litbank":
            book_ids = {m.group(1) for path in files.namelist()
                        if (m := re.search(r"/original/(\d+)_[^/]+\.txt$", path))}
            layers = {layer: sum(f"/{layer}/" in path and not path.endswith("/") for path in files.namelist())
                      for layer in ("entities", "coref", "quotations")}
            return {"books": len(book_ids), "gutenberg_matches": len(book_ids & ids), "layer_files": layers}
        if name == "clipper-chapters":
            csv_path = next(x for x in files.namelist() if x.endswith("/data/books/gutenberg.csv"))
            with files.open(csv_path) as stream:
                rows = list(csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8-sig")))
            return {"rows": len(rows), "gutenberg_matches": sum(row["book_name"] in ids for row in rows),
                    "columns": list(rows[0]),
                    "chapter_files": sum(bool(re.search(r"/data/books/\d+/\d+\.txt$", path))
                                         for path in files.namelist())}
        parts = {}
        for part in ("train", "dev", "test"):
            member = next(x for x in files.namelist() if x.endswith(f"/v1-2/txt/{part}.jsonl"))
            with files.open(member) as stream:
                rows = [json.loads(line) for line in stream if line.strip()]
            parts[part] = {"rows": len(rows), "schema": {k: type(v).__name__ for k, v in rows[0].items()},
                           "gutenberg_matches": sum(str(row.get("metadata", {}).get("passage_id")) in ids for row in rows)}
        return parts


def helpsteer(root, entry):
    import gzip

    non_prose = re.compile(r"(?m)^\s*(?:```|~~~|[-*+]\s|\d+[.)]\s|\|)|\$\$|\\\[|\\begin\{")
    splits = {}
    for name, file in entry["files"].items():
        if not name.endswith(".jsonl.gz"):
            continue
        is_quality = name.startswith("edit_quality/")
        fields = ("original_response", "good_edited_response", "bad_edited_response") if is_quality else (
            "original_response", "edited_response")
        counts = Counter()
        with gzip.open(root / file["path"], "rt", encoding="utf8") as stream:
            for line in stream:
                row = json.loads(line)
                counts["rows"] += 1
                require(all(isinstance(row.get(key), str) for key in fields), "invalid response field")
                if (row["language"], row["domain"]) != ("english", "general"):
                    continue
                counts["english_general"] += 1
                if all(row[key].strip() and not non_prose.search(row[key]) for key in fields):
                    counts["passes_format_screen"] += 1
        splits[name] = {**counts, "response_fields": fields,
                        "preferred_field": "good_edited_response" if is_quality else None}
    return splits


def scp(root, entry):
    import pyarrow.parquet as pq

    file = next(row for name, row in entry["files"].items() if name.endswith(".parquet"))
    table = pq.ParquetFile(root / file["path"])
    nonempty = Counter()
    for batch in table.iter_batches(columns=["author", "content"], batch_size=64):
        for key in ("author", "content"):
            nonempty[key] += sum(isinstance(value, str) and bool(value.strip()) for value in batch[key].to_pylist())
    return {"rows": table.metadata.num_rows, "nonempty_author": nonempty["author"],
            "nonempty_content": nonempty["content"], "standalone_narrative_review": "pending"}


def plagia(root, entry):
    import pyarrow.parquet as pq

    def english_book(row):
        return row["language"] == "en" and row["domain"] == "PleIAs English-PD"

    files = entry["files"]
    corpus = pq.read_table(root / files["PlagiaCorpus_corpus.parquet"]["path"],
                           columns=["_id", "text", "language", "domain"])
    originals = {x["_id"]: x["text"] for x in corpus.to_pylist() if english_book(x)}
    report = {}
    audit_rows = []
    for split in ("train", "test"):
        path = root / files[f"PlagiaCorpus_queries_{split}.parquet"]["path"]
        counts = Counter()
        for batch in pq.ParquetFile(path).iter_batches(
                columns=["_id", "original_text_id", "text", "language", "domain", "reuse_class"], batch_size=256):
            for row in batch.to_pylist():
                if not english_book(row) or row["reuse_class"] not in ("Class 3", "Class 4"):
                    continue
                counts["english_book_rewrites"] += 1
                original = originals.get(row["original_text_id"])
                if not original:
                    counts["missing_original"] += 1
                    continue
                ratio = len(row["text"].split()) / max(1, len(original.split()))
                if 0.8 <= ratio <= 1.2:
                    counts["length_matched"] += 1
                    audit_rows.append({"sides": [original, row["text"]], "group": row["original_text_id"],
                                       "partition": "eval"})
        report[split] = counts
    return {"splits": report, "local_overlap": audit(audit_rows)}


def constory(root, entry):
    import pyarrow.parquet as pq

    counts = {}
    prefixes = ("characterization_", "factual_detail_", "narrative_style_",
                "timeline_plot_", "world_building_")
    csv.field_size_limit(16 * 1024 * 1024)
    for name, file in entry["files"].items():
        if "sha256" not in file:
            continue
        path = root / file["path"]
        if path.suffix == ".parquet":
            table = pq.ParquetFile(path)
            if "language" in table.schema_arrow.names:
                languages = Counter()
                for batch in table.iter_batches(columns=["language"], batch_size=256):
                    languages.update(batch["language"].to_pylist())
                counts[name] = {"language_counts": languages}
            continue
        if path.suffix != ".csv":
            continue
        rows = Counter()
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            fields = [key for key in reader.fieldnames if key.startswith(prefixes)]
            for row in reader:
                rows["all"] += 1
                if row.get("language") != "en":
                    continue
                rows["english"] += 1
                for key in fields:
                    try:
                        value = json.loads(row[key])
                    except (TypeError, ValueError):
                        rows["invalid_annotation_cells"] += 1
                    else:
                        if isinstance(value, list):
                            rows["parsed_annotation_arrays"] += 1
                        else:
                            rows["non_array_annotation_cells"] += 1
            counts[name] = {"annotation_fields": fields, **rows}
    return counts
