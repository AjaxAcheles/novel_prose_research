"""Offline replay of a completed smoke. Use a read-only ledger and no transport."""
import json
import sqlite3
from contextlib import closing

from scripts.datasets.ingest import private_store
from scripts.datasets.isolation import fingerprint
from scripts.datasets.registry import ROOT, require, canonical
from scripts.prose_common import RUNS, json_reply
from . import load, select
from .__main__ import SEED, CAP, configuration
from .checkpoints import compare
from .report import summarize


class Replay:
    def __init__(self, db):
        self.db = db
        self.seen = set()

    def request(self, judge, prompt, label, validate):
        from . import MODEL
        key = fingerprint(canonical([MODEL, label, prompt]))
        require(key not in self.seen, "duplicate order")
        self.seen.add(key)
        records = self.db.execute("SELECT request,state,reply FROM attempts WHERE vote=? ORDER BY id",
                                  (key,)).fetchall()
        require(records and records[-1][1] == "valid" and
                all(state in ("invalid","quota") and reply is None for _,state,reply in records[:-1]),
                "missing vote or invalid attempt sequence")
        require(records[0][0] == fingerprint(prompt), "original payload drift")
        return validate(json_reply(records[-1][2]))


def main():
    with private_store(ROOT):
        rows,_ = load()
        sample = select(rows)
        config = configuration(sample)
        version = fingerprint(canonical(config))
        private = ROOT / "public_calibration"
        require((private/"version").read_text() == version, "changed configuration")
        with closing(sqlite3.connect(f"file:{private}/smoke.sqlite?mode=ro", uri=True)) as db:
            require(db.execute("PRAGMA integrity_check").fetchone() == ("ok",), "damaged ledger")
            counts = dict(db.execute("SELECT state,count(*) FROM attempts GROUP BY state"))
            require(counts.get("valid")==80 and sum(counts.values())<=CAP
                    and not set(counts)-{"invalid","valid","quota"}, "unexpected attempts")
            replay = Replay(db)
            results = {row["id"]:compare(row,replay,version,SEED) for row in sample}
            require(len(replay.seen)==80 and len(results)==40, "incomplete selection")
        require(results == json.loads((private/"results.json").read_text())["results"], "changed verdict")
        current = RUNS / "calibration/public_judge_calibration"
        archived = RUNS / "portfolio" / version / "REPORT"
        for ext in (".json",".md"):
            require(current.with_suffix(ext).read_bytes() == archived.with_suffix(ext).read_bytes(),
                    "versioned report drift")
        report = json.loads(current.with_suffix(".json").read_text())
        require(report["attempts"]==counts and report["config"]==config and report["complete"]
                and not report["promotion_authority"] and not report["full_calibration"], "report mismatch")
        for source in ("lamp","wpb"):
            subset = [r for r in sample if r["source"]==source]
            require(len(subset)==20 and summarize(subset,results)==report["sources"][source]["primary"],
                    "primary metrics drift")
        print("Verified 40 pairs, 80 validated votes and both aggregate reports.", counts)


if __name__ == "__main__":
    main()
