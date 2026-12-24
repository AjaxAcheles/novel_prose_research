"""Acquire pinned assets for local inspection. These assets have no loader grants."""
import argparse
import csv
import gzip
import hashlib
import json
import os
import sqlite3
import shutil
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

from .fetch import budget
from .ingest import private_store, sync
from .registry import ROOT, FILE_LIMIT, TOTAL_LIMIT, RESERVE, require

HF = [
    ("wqrm", "Salesforce/WQRM", "model"),
    ("constory", "jayden8888/ConStory-Bench", "constory"),
    ("constory-picrew", "Picrew/ConStory-Bench", "constory"),
    ("clipper", "chtmp223/CLIPPER", "parquet"),
    ("plagia", "riotu-lab/PlagiaCorpus", "parquet"),
    ("litbench", "SAA-Lab/LitBench-Test-Release", "data"),
    ("scp", "AMead10/scp-tales-dataset", "data"),
    ("iterater-sent", "wanyu/IteraTeR_human_sent", "data"),
    ("iterater-doc", "wanyu/IteraTeR_human_doc", "data"),
    ("lamp-mirror", "ConicCat/SlopToPolish", "data"),
    ("lamp-wq-mirror", "PJMixers-Dev/salesforce-writing-quality-reward-models-datasets", "data"),
    ("litbank-mirror", "coref-data/litbank_raw", "data"),
    ("paws", "google-research-datasets/paws", "paws"),
    ("helpsteer3", "nvidia/HelpSteer3", "helpsteer"),
]
GH = [
    ("lamp", "salesforce/creativity_eval", "lamp"),
    ("tmas", "google-deepmind/tell_me_a_story", "tmas"),
    ("storysumm", "melaniesubbiah/storysumm", "storysumm"),
    ("litbank", "dbamman/litbank", "archive"),
    ("paws-license", "google-research-datasets/paws", "license"),
    ("antislop", "sam-paech/auto-antislop", "archive"),
    ("squality", "nyu-mll/SQuALITY", "archive"),
    ("clipper-chapters", "chtmp223/CLIPPER", "archive"),
    ("literarytaste", "mj-storytelling/LiteraryTaste", "archive"),
    ("slop", "cshaib/slop", "archive"),
    ("slopbench", "hgaddipati1118/slop-index", "archive"),
    ("slop-forensics", "sam-paech/slop-forensics", "slop-forensics"),
    ("antislop-vllm", "sam-paech/antislop-vllm", "antislop-vllm"),
]
NOTICE = ("license", "copying", "readme", "notice")


def request(url, headers=None):
    from .fetch import Redirect, check_url
    check_url(url)
    return urllib.request.build_opener(Redirect).open(urllib.request.Request(url, headers={
        "User-Agent": "Harness2-portfolio/1.0", **(headers or {})
    }), timeout=35)


def metadata(url):
    with request(url) as response:
        return json.load(response)


def selected(path, kind):
    name = path.rsplit("/", 1)[-1].lower()
    if name.startswith(NOTICE):
        return True
    if kind == "model":
        return (name == "heads.pth" or name.endswith((".json", ".safetensors", ".txt", ".py", ".model"))) and "/" not in path
    if kind == "constory":
        return name in ("prompts.parquet", "stories.parquet") or (
            path.startswith("evaluations/") and name.endswith(".csv"))
    if kind == "parquet":
        return name.endswith(".parquet")
    if kind == "paws":
        return path.startswith("labeled_final/")
    if kind == "helpsteer":
        return path.startswith(("edit/", "edit_quality/")) and name.endswith(".jsonl.gz")
    if kind == "lamp":
        return bool("lamp" in path.lower() and name.endswith((".json", ".jsonl", ".csv"))
                    or path.startswith("Writing_Alignment/LAMP/") and name.endswith((".json", ".jsonl", ".csv")))
    if kind == "tmas":
        return name == "keys.zip"
    if kind == "storysumm":
        return name in ("storysumm.json", "storysumm_w_subj.json", "human_summaries.json")
    if kind == "license":
        return False
    return name.endswith((".parquet", ".json", ".jsonl", ".jsonl.gz", ".csv", ".tsv", ".py"))


def get(root, dest, url, size, expected=None):
    require(size is None or 0 <= size <= FILE_LIMIT, "per-file cap")
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_name(dest.name + ".partial")
    if not dest.exists():
        offset = partial.stat().st_size if partial.exists() and expected else 0
        if size is not None:
            budget(root, max(0, size - offset))
        if not partial.exists() or size != offset:
            headers = {"Range": f"bytes={offset}-"} if offset else {}
            with request(url, headers) as response:
                append = response.status == 206
                if append:
                    require(response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"),
                            "invalid resume range")
                remaining = int(response.headers.get("Content-Length", "0"))
                start = offset if append else 0
                require(start + remaining <= FILE_LIMIT, "per-file cap")
                if remaining:
                    budget(root, remaining if append else max(0, remaining-offset))
                allowance = (size or FILE_LIMIT) - start
                used = budget(root, 0) - (0 if append else offset)
                with partial.open("ab" if append else "wb") as out:
                    while chunk := response.read(1024 * 1024):
                        require(len(chunk) <= allowance, "body exceeds byte limit")
                        used += len(chunk)
                        require(used <= TOTAL_LIMIT, "working set limit")
                        require(shutil.disk_usage(root).free >= RESERVE + len(chunk), "disk reserve")
                        out.write(chunk)
                        allowance -= len(chunk)
                    out.flush()
                    os.fsync(out.fileno())
        verify(partial, size, expected)
        partial.rename(dest)
        sync(dest.parent)
    return verify(dest, size, expected)


def verify(path, size, expected):
    measured = path.stat().st_size
    require(measured <= FILE_LIMIT and (size is None or measured == size), "size mismatch")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    require(expected is None or digest == expected, "upstream SHA-256 mismatch")
    return measured, digest


def shape(value):
    if isinstance(value, dict):
        return {str(k): type(v).__name__ for k, v in value.items()}
    return type(value).__name__


def inspect(path):
    name = path.name
    if name.endswith("_encrypted.jsonl"):
        return {"format": "publisher encrypted payload"}
    if name.endswith(".parquet"):
        import pyarrow.parquet as pq
        table = pq.ParquetFile(path)
        return {"rows": table.metadata.num_rows,
                "schema": str(table.schema_arrow), "row_groups": table.num_row_groups}
    if name.endswith((".jsonl", ".jsonl.gz", ".json", ".csv", ".tsv")):
        csv.field_size_limit(16 * 1024 * 1024)
        opener = gzip.open if name.endswith(".gz") else open
        with opener(path, "rt", encoding="utf-8-sig") as stream:
            if name.endswith(".json"):
                try:
                    value = json.load(stream)
                except json.JSONDecodeError as exc:
                    if exc.msg != "Extra data":
                        raise
                    stream.seek(0)
                    result = {}
                    count = 0
                    for line in stream:
                        if line.strip():
                            item = json.loads(line)
                            count += 1
                            if count <= 3:
                                result.update(shape(item))
                    return {"rows": count, "schema": result, "format": "jsonl"}
                rows = value if isinstance(value, list) else []
                return {"rows": len(rows) if isinstance(value, list) else None,
                        "schema": shape(rows[0] if rows else value)}
            rows = (map(json.loads, filter(str.strip, stream)) if ".jsonl" in name else
                    csv.DictReader(stream, delimiter="\t" if name.endswith(".tsv") else ","))
            count, fields = 0, {}
            for row in rows:
                count += 1
                if count <= 3 and isinstance(row, dict):
                    fields.update(shape(row))
            return {"rows": count, "schema": fields}
    if name.endswith(".zip"):
        with zipfile.ZipFile(path) as archive:
            return {"members": len(archive.infolist()),
                    "unpacked_bytes": sum(i.file_size for i in archive.infolist())}
    return {}


def discover(repo, kind, hf):
    if kind in {"slop-forensics", "antislop-vllm"}:
        parent = metadata("https://api.github.com/repos/sam-paech/auto-antislop/git/trees/"
                          "da2231574f1af09a8c2cb4329eb6f1f73f0bd9a8")
        rev = next(x["sha"] for x in parent["tree"] if x["path"] == kind and x["type"] == "commit")
        return rev, [(f"{kind}.zip", f"https://codeload.github.com/{repo}/zip/{rev}", None, None)]

    if hf:
        url = f"https://huggingface.co/api/{'models' if kind == 'model' else 'datasets'}/{repo}"
        obj = metadata(url + "?blobs=true")
        rev = obj["sha"]
        base = f"https://huggingface.co/{'' if kind == 'model' else 'datasets/'}{repo}/resolve/{rev}/"
        files = [(x["rfilename"], x.get("size"), x.get("lfs", {}).get("sha256"))
                 for x in obj["siblings"] if selected(x["rfilename"], kind)]
        return rev, [(p, base + urllib.parse.quote(p), n, h) for p, n, h in files]
    url = f"https://api.github.com/repos/{repo}/git/trees/HEAD?recursive=1"
    obj = metadata(url)
    require(not obj.get("truncated"), "truncated publisher tree")
    rev = obj["sha"]
    if kind == "archive":
        return rev, [(f"{repo.rsplit('/',1)[1]}.zip",
                      f"https://codeload.github.com/{repo}/zip/{rev}", None, None)]
    assets = [(x["path"], f"https://raw.githubusercontent.com/{repo}/{rev}/{urllib.parse.quote(x['path'])}",
                  x.get("size"), None) for x in obj["tree"]
                 if x["type"] == "blob" and selected(x["path"], kind)]
    if kind == "tmas":
        for split in ("train", "validation", "test"):
            name = f"tell-me-a-story-{split}_encrypted.jsonl"
            assets.append((name, "https://storage.googleapis.com/tell-me-a-story/" + name, None, None))
    return rev, assets


def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=True) + "\n")
    sync(tmp)
    tmp.replace(path)
    sync(path.parent)


def run(root, names):
    index_path = root / "acquisition.json"
    index = json.loads(index_path.read_text()) if index_path.exists() else {}
    with sqlite3.connect(root / "acquisition.sqlite") as db:
        db.execute("CREATE TABLE IF NOT EXISTS source(name TEXT PRIMARY KEY, metadata TEXT NOT NULL)")
        for hf, entries in ((False, GH), (True, HF)):
            for name, repo, kind in entries:
                if names and name not in names:
                    continue
                entry = index.setdefault(name, {})
                entry.setdefault("files", {})
                entry.update(repo=repo, user_authorized=True, usage_policy="diagnostic-only")
                try:
                    revision, assets = discover(repo, kind, hf)
                    if entry.get("revision") != revision:
                        entry["files"] = {}
                    entry.update(revision=revision, files=entry.get("files", {}))
                    entry.pop("issue", None)
                    if not assets:
                        entry["issue"] = "no matching public files"
                except (OSError, ValueError, KeyError) as exc:
                    entry["issue"] = str(exc)
                    if isinstance(exc, urllib.error.HTTPError):
                        entry["url"] = exc.url.split("?")[0]
                    assets = []
                for path, url, size, expected in assets:
                    relative = Path(path)
                    require(not relative.is_absolute() and ".." not in relative.parts, "publisher path")
                    dest = root / ("models" if kind == "model" else "intake") / name / revision / relative
                    record = {"url": url, "path": str(dest.relative_to(root))}
                    try:
                        record["bytes"], record["sha256"] = get(root, dest, url, size, expected)
                        record["sha256_verified_against_upstream"] = expected is not None
                        record.update(inspect(dest))
                        if relative.name.lower().startswith(("license", "copying", "notice")):
                            record["upstream_license"] = dest.read_text(encoding="utf8")
                    except (OSError, ValueError, ImportError, csv.Error, zipfile.BadZipFile) as exc:
                        record["issue"] = str(exc)
                        if isinstance(exc, urllib.error.HTTPError):
                            record["response_url"] = exc.url.split("?")[0]
                    entry["files"][path] = record
                    save(index_path, index)
                    print(name, path, record.get("bytes"), record.get("issue", "verified"), flush=True)
                db.execute("INSERT OR REPLACE INTO source VALUES (?,?)", (name, json.dumps(entry)))
                db.commit()
                save(index_path, index)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", nargs="*")
    args = parser.parse_args()
    os.umask(0o077)
    with private_store(ROOT):
        run(ROOT, set(args.sources))
