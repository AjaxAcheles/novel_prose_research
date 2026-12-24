"""One reservation per CLI invocation. A pending attempt blocks unattended restart."""
import json
import random
import sqlite3
import tempfile
import threading
from collections import Counter
from contextlib import closing
from datetime import datetime
from pathlib import Path

from harness2.native_cli import quota_delay
from scripts.candidate_isolation import codex_isolated
from scripts.evaluate_prose import pairwise
from scripts.prose_common import json_reply
from scripts.datasets.isolation import fingerprint
from scripts.datasets.registry import canonical, require
from . import MODEL


class Stop(Exception):
    pass


class InvalidVotes(Exception):
    pass


def codex(prompt):
    with tempfile.TemporaryDirectory(prefix="public-judge-") as tmp:
        candidate = Path(tmp) / "empty"
        candidate.mkdir()
        return codex_isolated(MODEL, prompt, candidate=candidate, sources={},
                              audit=Path(tmp)/"protocol.json", edit=False,
                              timeout=240, retry_quota=False)


class Ledger:
    def __init__(self, db, cap, transport=codex):
        self.db, self.cap, self.transport = db, cap, transport
        self.stop = threading.Event()
        with closing(sqlite3.connect(db)) as con:
            con.execute("""CREATE TABLE IF NOT EXISTS attempts (
                id INTEGER PRIMARY KEY, vote TEXT, request TEXT, state TEXT, reply TEXT,
                created TEXT DEFAULT CURRENT_TIMESTAMP)""")
            if con.execute("SELECT 1 FROM attempts WHERE state IN ('pending','unknown')").fetchone():
                raise Stop("unreconciled_attempt")

    def counts(self):
        with closing(sqlite3.connect(self.db)) as con:
            return dict(Counter(x[0] for x in con.execute("SELECT state FROM attempts")))

    def finish(self, key, state, reply=None):
        with closing(sqlite3.connect(self.db)) as con, con:
            con.execute("UPDATE attempts SET state=?,reply=? WHERE id=? AND state='pending'",
                        (state,reply,key))

    def request(self, judge, prompt, label, validate):
        # Label includes source, pair, order, seed, policy and version namespace.
        vote = fingerprint(canonical([MODEL, label, prompt]))
        with closing(sqlite3.connect(self.db)) as con:
            history = con.execute("SELECT request,state,reply FROM attempts WHERE vote=? ORDER BY id", (vote,)).fetchall()
        repair = "\nReturn only JSON conforming to the requested fields. Use exact quotes and paired evidence for each nonzero dimension."
        for request, state, reply in history:
            require(request == fingerprint(prompt), "request mismatch")
            if state == "valid":
                return validate(json_reply(reply))
            if state == "invalid":
                prompt += repair
        for _ in range(sum(s == "invalid" for _,s,_ in history), 3):
            with closing(sqlite3.connect(self.db)) as con, con:
                con.execute("BEGIN IMMEDIATE")
                if self.stop.is_set():
                    raise Stop("paused")
                if con.execute("SELECT count(*) FROM attempts").fetchone()[0] >= self.cap:
                    self.stop.set()
                    raise Stop("budget")
                key = con.execute("INSERT INTO attempts(vote,request,state) VALUES(?,?,'pending')",
                                  (vote, fingerprint(prompt))).lastrowid
            try:
                reply = self.transport(prompt)
            except Exception as exc:
                self.stop.set()
                delay = quota_delay(str(exc), now=datetime.now().astimezone(), fallback=60)
                state = "quota" if delay else "unknown"
                self.finish(key, state)
                raise Stop(state) from None
            try:
                result = validate(json_reply(reply))
            except (ValueError, TypeError, KeyError):
                self.finish(key, "invalid")
                prompt += repair
                continue
            self.finish(key, "valid", reply)
            return result
        raise InvalidVotes()


def compare(row, ledger, version, seed):
    label = fingerprint(canonical([version, seed, row["asset"], row["id"]]))
    verdict = pairwise({"metadata": {}}, *row["sides"], ledger, label,
                       rng=random.Random(label), calibration="", always_judge=True,
                       always_swap=True, request_json=ledger.request)
    votes = verdict["votes"]
    require(sorted(v["candidate_side"] for v in votes) == ["A", "B"], "lost reversal")
    return dict(raw=[v["raw_preference"] for v in votes],
                normalized=[v["candidate_score"] for v in votes],
                decision=verdict["decision"])
