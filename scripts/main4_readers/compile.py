"""Create an owner-only view. Reopen only against an independently pinned binding."""

from __future__ import annotations

import argparse
import gzip
import json
import os
from pathlib import Path

from scripts.datasets.local_research.readers import release
from scripts.datasets.local_research.view import GRANT, VERSION, Entry, Index, private, token
from scripts.main4.common import encode, require


def compile_local(folder):
    private(folder)
    index, sample, report = release()
    # Exercise real role projections. Audit membership stays host-only until an exclusive release.
    projected = {}
    for task, purpose, actor in [
        ("ranked", "develop", "editor"),
        ("ranked", "propose", "proposer"),
        ("ranked", "calibrate", "judge"),
        ("story-pair", "select", "judge"),
        ("professional", "fit", None),
    ]:
        eligible = index.rows(sample, purpose, task=task)
        if actor:
            for _, row in eligible:
                payload = index.project(row, purpose, actor)
                if actor == "judge":
                    require(
                        len(payload) == 2
                        and payload[0]["A"] == payload[1]["B"]
                        and payload[0]["B"] == payload[1]["A"]
                        and set(payload[0]) <= {"prompt", "A", "B"},
                        "Unexpected reader projection",
                    )
                else:
                    require(
                        set(payload)
                        == ({"ai_draft"} if actor == "editor" else {"lengths", "task"}),
                        "Unapproved role fields",
                    )
        projected[task + "/" + purpose] = len(eligible)
    require(index.groups["audit"] > 0, "Missing withheld audit")
    report.update(projected=projected, audit_released=0)
    with (folder / "index.jsonl.gz").open("xb") as f:
        with gzip.GzipFile(fileobj=f, mode="wb", mtime=0, compresslevel=2) as out:
            for k, e in sorted(index.entries.items()):
                out.write(
                    (
                        encode([k, e.binding, e.group, e.partition, e.duplicate, e.exposure]) + "\n"
                    ).encode()
                )
    with (folder / "inventory.json").open("x") as f:
        f.write(encode(report) + "\n")
    print(
        encode(
            dict(
                rows=len(index.entries),
                review=len(sample),
                groups=index.groups,
                binding=index.digest,
            )
        )
    )


def restore(folder, expected):
    private(folder)
    path = folder / "index.jsonl.gz"
    require(path.resolve() == path and not path.stat().st_mode & 0o077, "Restricted catalog only")
    index = Index.__new__(Index)
    index.entries = {}
    index.archive_root = folder
    with gzip.open(path) as inp:
        for key, binding, group, part, dup, exp in map(json.loads, inp):
            require(key not in index.entries, "Duplicate index key")
            index.entries[key] = Entry(binding, group, part, exp, dup)
    index.digest = token(
        [
            VERSION,
            GRANT,
            sorted(
                (k, e.binding, e.group, e.partition, e.duplicate, e.exposure)
                for k, e in index.entries.items()
            ),
        ]
    )
    require(expected == index.digest, "Unpinned or corrupt release")
    return index


if __name__ == "__main__":
    require(os.environ.get("HARNESS2_NO_DOTENV") == "1", "Disable dotenv")
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    compile_local(cli.parse_args().folder)
