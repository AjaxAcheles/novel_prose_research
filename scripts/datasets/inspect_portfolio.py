"""Build a provenance snapshot from verified local assets without loading model code."""
import csv
import json
import os
import re
import sqlite3
import subprocess
import zipfile

from . import acquire_portfolio as acquisition
from .ingest import private_store
from . import portfolio_checks
from .registry import LOCK, ROOT

EVAL = {"wpb", "storysumm", "constory", "constory-picrew", "litbench",
        "literarytaste", "lamp-wq-mirror", "plagia", "slop", "slopbench"}


def archive_inventory(path):
    with zipfile.ZipFile(path) as archive:
        files = {}
        for member in archive.infolist():
            if member.is_dir():
                continue
            basename = member.filename.rsplit("/", 1)[-1].lower()
            if basename.startswith(("license", "copying", "notice")) and member.file_size < 100_000:
                files[member.filename] = archive.read(member).decode("utf8")
        return files


def snapshot(root):
    index = json.loads((root / "acquisition.json").read_text())
    early_path = root / "early-verification.json"
    if early_path.exists():
        for name, entry in json.loads(early_path.read_text()).items():
            if name not in index:
                index[name] = entry
            elif entry.get("revision") == index[name].get("revision"):
                index[name]["files"] = {**entry["files"], **index[name]["files"]}
    head = json.loads((root / "wqrm-head-verification.json").read_text())
    index["wqrm"]["files"]["heads.pth"] = head
    smoke = json.loads((root / "wqrm-smoke.json").read_text())
    if smoke["revision"] == index["wqrm"]["revision"]:
        index["wqrm"]["checks"] = smoke
    prior = json.loads(LOCK.read_text())
    for asset in prior["assets"]:
        source = asset["source"]
        entry = index.setdefault(source, {"revision": asset["revision"], "files": {}})
        entry["files"].setdefault(asset["path"], {
            **asset, "path": "raw/" + source + "/" + asset["revision"] + "/" + asset["path"],
        })
    for source, entry in index.items():
        entry.setdefault("files", {})
        licenses = {}
        entry["user_authorized"] = True
        entry["usage_policy"] = "eval-only" if source in EVAL else "diagnostic-only"
        for name, record in entry["files"].items():
            if "sha256" not in record:
                continue
            path = root / record["path"]
            acquisition.verify(path, record["bytes"], record["sha256"])
            if record.get("issue") and "sha256" in record:
                try:
                    record.update(acquisition.inspect(path))
                    record.pop("issue", None)
                except (OSError, ValueError, ImportError, csv.Error) as exc:
                    record["issue"] = str(exc)
            if path.name.lower() == "readme.md":
                notices = [line for line in path.read_text().splitlines()
                           if re.search(r"(?i)^license:|licensed under|creative commons|creativecommons.org/", line)]
                if notices:
                    licenses[name] = "\n".join(notices)
            if source == "storysumm" and path.suffix == ".json":
                data = json.loads(path.read_text())
                record.update(rows=len(data), schema=acquisition.shape(next(iter(data.values()))))
            if path.suffix == ".zip":
                licenses.update(archive_inventory(path))
            if "upstream_license" in record:
                licenses[name] = record["upstream_license"]
            if source == "paws" and path.suffix == ".parquet":
                assert {"id", "sentence1", "sentence2", "label"} <= set(
                    line.split(":")[0] for line in record["schema"].splitlines())
                expected = {"train": 49401, "validation": 8000, "test": 8000}
                assert record["rows"] == expected[path.name.split("-")[0]]
        entry["upstream_license"] = licenses or None
        entry["overlap"] = None
    from .ingest import prepare
    rows, _ = prepare(root)
    for source in ("wpb", "lamp"):
        rejected = [r for r in rows if r["source"] == source and r["partition"] == "quarantine"]
        index[source]["overlap"] = {"local_book_and_benchmark_quarantined_rows": len(rejected),
                                     "groups": len({r["group"] for r in rejected})}
    checks = {"lamp": lambda root, entry: portfolio_checks.lamp(root, entry, export=True), "storysumm": portfolio_checks.storysumm, "tmas": portfolio_checks.tmas,
              "helpsteer3": portfolio_checks.helpsteer, "scp": portfolio_checks.scp,
              "plagia": portfolio_checks.plagia, "constory": portfolio_checks.constory}
    for source, check in checks.items():
        if source in index:
            try:
                index[source]["checks"] = check(root, index[source])
            except (OSError, ValueError, KeyError, StopIteration, subprocess.SubprocessError, acquisition.zipfile.BadZipFile) as exc:
                index[source]["check_issue"] = str(exc)
    for source in ("squality", "litbank", "clipper-chapters"):
        if source in index:
            try:
                index[source]["overlap"] = portfolio_checks.book_archives(root, source, index[source])
            except (OSError, ValueError, KeyError, StopIteration, subprocess.SubprocessError, acquisition.zipfile.BadZipFile) as exc:
                index[source]["check_issue"] = str(exc)
    acquisition.save(root / "provenance.json", index)
    with sqlite3.connect(root / "acquisition.sqlite") as db:
        db.execute("CREATE TABLE IF NOT EXISTS verified_source(name TEXT PRIMARY KEY, metadata TEXT NOT NULL)")
        db.executemany("INSERT OR REPLACE INTO verified_source VALUES (?,?)",
                       [(k, json.dumps(v)) for k, v in index.items()])
    return index


if __name__ == "__main__":
    os.umask(0o077)
    with private_store(ROOT):
        result = snapshot(ROOT)
    print({name: (len(entry["files"]), entry.get("check_issue")) for name, entry in result.items()})
