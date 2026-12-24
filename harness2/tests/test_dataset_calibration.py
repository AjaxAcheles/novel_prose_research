import json
import tempfile
import unittest
from pathlib import Path

from scripts.datasets.build_calibration import MODEL, allowed, length_slice, select
from scripts.datasets.build_calibration.checkpoints import Ledger, Stop, compare, InvalidVotes
from scripts.datasets.build_calibration.report import summarize
from scripts.prose_reward import DIMENSIONS


def vote(side="A"):
    return json.dumps(dict(preference=side, margin=.7, dimensions=dict.fromkeys(DIMENSIONS,0), evidence=[]))


class Calibration(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db = Path(tmp.name)/"db"
        self.row = dict(id="opaque", asset="asset", sides=["A cat ran.", "A dog walked."],
                        source="lamp", partition="eval", parents=[], direction="professional_edit_proxy",
                        group="one", genre="fiction", length="within")

    def test_lengths(self):
        for n,result in [(74,"shorter"),(75,"within"),(130,"within"),(131,"longer")]:
            self.assertEqual(length_slice("wpb",n,100),result)
        for n in [90,110]:
            self.assertEqual(length_slice("lamp",n,100),"within")

    def test_lineage(self):
        assets = {"lamp":{"asset"}}
        self.assertEqual(allowed(self.row, assets),tuple(self.row["sides"]))
        for change in [dict(parents=["x"]),dict(asset="wq"),dict(partition="quarantine"),dict(direction=None)]:
            with self.assertRaises(PermissionError):
                allowed(dict(self.row,**change),assets)
        with self.assertRaises(PermissionError):
            allowed(self.row,assets,destination="writer")

    def test_selection(self):
        rows=[self.row,dict(self.row,id="other"),dict(self.row,source="wpb",counts=[200,100],length="longer")]
        self.assertEqual(len(select(rows)),1)

    def test_biased_blind(self):
        def biased(prompt):
            for field in ("opaque", "asset", "professional_edit_proxy", "lamp", "chosen"):
                self.assertNotIn(field,prompt)
            return vote()
        result = compare(self.row,Ledger(self.db,2,biased),"test",17)
        summary = summarize([self.row],{"opaque":result})
        self.assertEqual((summary["disagreement"],summary["same_side"],summary["accuracy"]),(1,1,0))
        self.assertEqual(summary["vote_agreement"],.5)

    def test_interrupt_and_resume(self):
        with self.assertRaises(Stop):
            compare(self.row,Ledger(self.db,1,lambda p:vote()),"test",17)
        calls = []
        def second(p):
            calls.append(p)
            return vote("B")
        ledger = Ledger(self.db,2,second)
        for _ in range(2):
            compare(self.row,ledger,"test",17)
        self.assertEqual(len(calls),1)
        with self.assertRaises(Stop):
            compare(self.row,ledger,"changed",17)

    def test_invalid_quote(self):
        v=json.loads(vote())
        v["dimensions"]["voice"]=1
        v["evidence"]=[dict(dimension="voice",A="fake",B="invented",effect="x")]
        ledger = Ledger(self.db,3,lambda p:json.dumps(v))
        with self.assertRaises(InvalidVotes):
            compare(self.row,ledger,"test",17)
        self.assertEqual(ledger.counts(),{"invalid":3})

    def test_repair_replay(self):
        replies=iter(["{",vote(),vote()])
        ledger=Ledger(self.db,3,lambda p:next(replies))
        for _ in range(2):
            compare(self.row,ledger,"test",17)
        self.assertEqual(ledger.counts(),{"valid":2,"invalid":1})

    def test_unknown(self):
        def fail(p):
            raise TimeoutError()
        with self.assertRaises(Stop):
            compare(self.row,Ledger(self.db,2,fail),"test",17)
        with self.assertRaises(Stop):
            Ledger(self.db,2,fail)

    def test_quota(self):
        def fail(p):
            raise RuntimeError("usage limit reached")
        ledger=Ledger(self.db,4,fail)
        with self.assertRaisesRegex(Stop,"quota"):
            compare(self.row,ledger,"test",17)
        self.assertEqual(ledger.counts(),{"quota":1})
        self.assertEqual(summarize([self.row],{})["missing"],1)

    def test_interrupted_in_flight(self):
        def crash(p):
            raise KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt):
            compare(self.row,Ledger(self.db,2,crash),"test",17)
        with self.assertRaisesRegex(Stop,"unreconciled"):
            Ledger(self.db,2,crash)

    def test_revalidate_cache(self):
        import sqlite3
        from contextlib import closing
        ledger=Ledger(self.db,2,lambda p:vote())
        compare(self.row,ledger,"test",17)
        with closing(sqlite3.connect(self.db)) as con, con:
            con.execute("UPDATE attempts SET reply='{}' WHERE id=1")
        with self.assertRaises(KeyError):
            compare(self.row,ledger,"test",17)

    def test_atomic_limit(self):
        from concurrent.futures import ThreadPoolExecutor
        ledger=Ledger(self.db,5,lambda p:vote())
        def run(i):
            try:
                compare(dict(self.row,id=str(i)),ledger,"test",17)
            except Stop:
                pass
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(run,range(12)))
        self.assertEqual(ledger.counts(),{"valid":5})

    def test_report_has_no_labels_or_prose(self):
        from unittest.mock import patch
        from scripts.datasets.build_calibration.report import publish
        data=dict(self.row,counts=[3,3],upstream=None,whitespace=[3,3],models=["synthetic"],edits=1)
        folder=self.db.parent
        with patch("scripts.datasets.build_calibration.report.RUNS", folder):
            publish([data],{},[data],{}, {},{}, {})
        report=(folder/"calibration/public_judge_calibration.json").read_text()
        self.assertFalse(json.loads(report)["complete"])
        for forbidden in ["opaque", *data["sides"],"professional_edit_proxy"]:
            self.assertNotIn(forbidden,report)
