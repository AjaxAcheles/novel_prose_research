"""Phase 0 local store. Only stage can access the network."""
import argparse
import fcntl
import hashlib
import json
import os
import sqlite3
import tempfile
from contextlib import contextmanager
from pathlib import Path

from . import adapters, fetch, isolation, overlap
from .registry import CATALOG, LOCK, ROOT, inventory, require, canonical


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def locked():
    spec = json.loads(LOCK.read_text())
    assets = spec["assets"]
    expected = list(inventory())
    require(spec["schema_version"] == 1 and len(expected) == len(assets), "invalid lock")
    for asset, item in zip(assets, expected):
        require(all(asset[k] == v for k, v in item.items()), "asset drift")
        schema = adapters.LAMP if item["source"] == "lamp" else adapters.WPB
        require(asset["fields"] == {k: v.__name__ for k, v in schema.items()}, "schema mismatch")
        if item["source"] == "wpb":
            require(asset["answer_fields"] == {k: v.__name__ for k, v in adapters.ANSWER.items()},
                    "nested schema mismatch")
        require(len(bytes.fromhex(asset["sha256"])) == 32, "invalid digest")
    fetch.check_sizes(assets)
    return assets


@contextmanager
def private_store(root):
    require(root.is_absolute() and root.resolve() == root and root.is_dir(), "unsafe store path")
    require(not root.is_relative_to(overlap.PROJECT), "store inside workspace")
    info = root.stat()
    require(info.st_uid == os.getuid() and not info.st_mode & 0o077, "private store required")
    with os.fdopen(os.open(root / ".lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600), "r+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        fetch.budget(root, 0)
        yield


def professional_asset():
    source = json.loads(LOCK.read_text())["portfolio_acquisition"]["lamp"]
    name = "Writing_Alignment/LAMP/LAMP-train-val-test.json"
    revision = next(inventory())["revision"]
    item = source["files"][name]
    require(source["revision"] == revision and item["path"] == f"intake/lamp/{revision}/{name}"
            and item["rows"] == 1282 and not item.get("issue"), "professional source drift")
    fetch.check_sizes([item])
    return dict(item, source="lamp", revision=revision)


def prepare(root, stage=False):
    rows = []
    assets = locked()
    for item, asset in zip(inventory(), assets):
        path = root / "raw" / asset["source"] / asset["revision"] / asset["path"]
        if stage:
            fetch.acquire(root, item, asset["sha256"])
        fetch.validate(path, asset["bytes"], asset["sha256"])
        records = json.loads(path.read_text(encoding="utf8"))
        require(len(records) == asset["rows"], "count drift")
        rows.extend(adapters.normalize(asset, records))
    asset = professional_asset()
    path = root / asset["path"]
    fetch.validate(path, asset["bytes"], asset["sha256"])
    edits = list(adapters.professional_test(asset, json.loads(path.read_text())))
    rows.extend(edits)
    report = isolation.group(rows)
    report["official_test"] = len(edits)
    report.update(overlap.audit(rows))
    report.update(rows=len(rows), lock=digest(LOCK),
                  transform=isolation.fingerprint(canonical([
                      (p.name, digest(p)) for p in sorted(LOCK.parent.glob("*.py"))])))
    return rows, report


def write_release(folder, rows, report):
    db = sqlite3.connect(folder / "index.sqlite")
    try:
        db.executescript("""
            PRAGMA foreign_keys=ON;
            CREATE TABLE asset(id TEXT PRIMARY KEY, source TEXT, revision TEXT, bytes INTEGER);
            CREATE TABLE sample(id TEXT PRIMARY KEY, asset TEXT REFERENCES asset(id),
                upstream_id TEXT, partition TEXT, group_id TEXT, content_hash TEXT, row_offset INTEGER,
                UNIQUE(asset,upstream_id));
            CREATE INDEX sample_group ON sample(group_id,partition);
            CREATE TABLE lineage(child TEXT REFERENCES sample(id),parent TEXT REFERENCES sample(id),
                PRIMARY KEY(child,parent));
            CREATE TABLE permission(asset TEXT REFERENCES asset(id),purpose TEXT,destination TEXT,
                PRIMARY KEY(asset,purpose,destination));
        """)
        for asset in [*locked(), professional_asset()]:
            db.execute("INSERT INTO asset VALUES(?,?,?,?)",
                       tuple(asset[k] for k in ("sha256", "source", "revision", "bytes")))
            db.execute("INSERT INTO permission VALUES(?,?,?)", (asset["sha256"], "audit", "local"))
        for split in ("eval", "quarantine"):
            with (folder / (split + ".jsonl")).open("xb") as out:
                for row in rows:
                    if row["partition"] != split:
                        continue
                    line = canonical(row) + "\n"
                    db.execute("INSERT INTO sample VALUES(?,?,?,?,?,?,?)",
                               (row["id"], row["asset"], row["upstream_id"], split, row["group"],
                                isolation.fingerprint(line), out.tell()))
                    out.write(line.encode())
        require(db.execute("SELECT count(*) FROM sample").fetchone()[0] == len(rows), "missing rows")
        db.commit()
        require(db.execute("PRAGMA integrity_check").fetchall() == [("ok",)], "index failure")
    finally:
        db.close()
    summary = dict(report, files={p.name: digest(p) for p in folder.iterdir()})
    (folder / "COMPLETE.json").write_text(canonical(summary) + "\n")
    for p in [*folder.iterdir(), folder]:
        sync(p)
    return summary


def sync(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def build(root, verify=False, stage=False):
    with private_store(root):
        if root == ROOT:
            from .seal import validate_files
            validate_files(root, json.loads(LOCK.read_text())["portfolio_acquisition"])
        rows, report = prepare(root, stage)
        release = isolation.fingerprint(canonical(report))
        target = root / release
        if verify:
            require(target.is_dir(), "no matching release")
        # Reserve space for the JSONL copy, index, journal and metadata.
        fetch.budget(root, sum(len(canonical(row).encode()) + 1 for row in rows)
                     + 8192 * len(rows) + 2_000_000)
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            folder = Path(tmp) / "candidate"
            folder.mkdir()
            summary = write_release(folder, rows, report)
            fetch.budget(root, 0)
            if target.exists():
                require({p.name: digest(p) for p in target.iterdir()} ==
                        {p.name: digest(p) for p in folder.iterdir()}, "non-reproducible or damaged release")
            else:
                folder.rename(target)
                sync(root)
        return dict(summary, release=release, working_bytes=fetch.budget(root, 0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["inventory", "inspect", "stage", "normalize", "audit-overlap", "verify"])
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--dataset", choices=CATALOG)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    if args.action in ("inventory", "inspect") or args.dry_run:
        print(canonical(dict(catalog={k: v for k, v in CATALOG.items() if not args.dataset or args.dataset == k},
                             locked=[a for a in locked() if not args.dataset or a["source"] == args.dataset])))
        return
    require(args.all and not args.dataset, "release requires all locked assets")
    if args.action == "audit-overlap":
        with private_store(ROOT):
            print(canonical(prepare(ROOT)[1]))
        return
    verify = args.action == "verify"
    require(verify or (args.execute and not args.verify_only), "explicit --execute required")
    print(canonical(build(ROOT, verify, args.action == "stage")))


if __name__ == "__main__":
    main()
