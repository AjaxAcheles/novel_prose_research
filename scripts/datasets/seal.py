"""Seal acquisition evidence privately. Only the separately normalized audit has grants."""
import csv
import io
import json
import os
import sqlite3
import zipfile
from pathlib import Path

from .acquire_portfolio import save, verify
from .book_checks import check
from .fetch import budget
from .ingest import private_store, sync
from .registry import ROOT, require


def validate_files(root, index):
    for entry in index.values():
        require(entry["files"] or entry.get("issue"), "unexplained empty inventory")
        for item in entry["files"].values():
            path = root / item["path"]
            require(path.resolve() == path and path.is_relative_to(root), "invalid path")
            require(item["bytes"] >= 0 and len(bytes.fromhex(item["sha256"])) == 32, "invalid lock")
            verify(path, item["bytes"], item["sha256"])
            if item.get("eval_path"):
                target = root / item["eval_path"]
                require(target.resolve() == target and target.is_relative_to(root / "eval"), "unsafe eval path")
                verify(target, item["bytes"], item["sha256"])


def seal(root):
    index = json.loads((root / "provenance.json").read_text())
    validate_files(root, index)
    for source in ("litbank", "clipper-chapters"):
        index[source]["overlap"].update(check(root, source, index[source]))
    index["clipper"]["overlap"] = dict(index["clipper-chapters"]["overlap"])
    index["paws"]["upstream_license"].update(index["paws-license"]["upstream_license"])
    for source, entry in index.items():
        if not entry["files"]:
            entry["url"] = entry["url"].split("?")[0] + "?blobs=true"
            continue
        if not entry.get("overlap") and entry.get("checks", {}).get("local_overlap"):
            entry["overlap"] = entry["checks"]["local_overlap"]
        if source in {"litbench", "literarytaste", "storysumm", "wpb"}:
            for name, record in entry["files"].items():
                if Path(name).suffix not in {".json", ".parquet", ".zip"}:
                    continue
                original = root / record["path"]
                target = root / "eval" / source / entry["revision"] / name
                target.parent.mkdir(parents=True, exist_ok=True)
                if not target.exists():
                    budget(root, record["bytes"])
                    os.link(original, target)
                    sync(target.parent)
                verify(target, record["bytes"], record["sha256"])
                record["eval_path"] = str(target.relative_to(root))
    for source in ("squality", "literarytaste"):
        entry = index[source]
        archive = root / next(iter(entry["files"].values()))["path"]
        with zipfile.ZipFile(archive) as z:
            checks = {}
            for name in z.namelist():
                if source == "squality" and "/v1-2/txt/" in name and name.endswith(".jsonl"):
                    rows = [json.loads(line) for line in z.read(name).splitlines() if line.strip()]
                    questions = [r["questions"][0] for r in rows]
                    require(all(str(q["question_number"]) == "1" and len(q["responses"]) >= 2
                                for q in questions), "unexpected SQuALITY Q1")
                    checks[name] = {"rows": len(rows), "references": sum(len(q["responses"]) for q in questions)}
                if source == "literarytaste" and name.endswith(".csv"):
                    with z.open(name) as stream:
                        reader = csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8-sig"))
                        checks[name] = {"fields": reader.fieldnames, "rows": sum(1 for _ in reader)}
            entry["checks"] = checks
    with sqlite3.connect(root / "acquisition.sqlite") as db:
        db.executemany("INSERT OR REPLACE INTO verified_source VALUES (?,?)",
                       [(k, json.dumps(v)) for k,v in index.items()])
        require(db.execute("PRAGMA integrity_check").fetchall() == [("ok",)], "invalid index")
    save(root / "provenance.json", index)
    print(len(index), sum(len(e["files"]) for e in index.values()), budget(root, 0))


if __name__ == "__main__":
    os.umask(0o077)
    with private_store(ROOT):
        seal(ROOT)
