import tempfile
import unittest
from pathlib import Path
from scripts.datasets.build_calibration.full import Ledger, request
from scripts.datasets.build_calibration.full_report import decide, summary, breakdown
from scripts.datasets.isolation import fingerprint
from scripts.prose_reward import DIMENSIONS
import json


class Full(unittest.TestCase):
    row=dict(id='fixture', group='x', sides=('one','two'), source='wpb', counts=[75,100],
             models=['A','B'], prior=False, genre='fiction', whitespace=[75,100], upstream=[75,100])

    def test_boundary(self):
        def result(d):
            scores={(fingerprint(s),i):v for s,p in zip(self.row['sides'],[[410,410+d],[375,375]]) for i,v in enumerate(p)}
            return decide(self.row,scores)
        self.assertEqual(result(0)['decision'],'Tie')
        self.assertEqual(result(5)['decision'],'candidate')
        self.assertEqual(result(-140)['decision'],'Tie')
        self.assertEqual(result(-145)['decision'],'other')
        self.assertIsNone(decide(self.row,{}))

    def test_missing_and_groups(self):
        rows=[dict(self.row,id=str(i)) for i in range(4)]
        decisions={str(i):dict(decision=name,delta=0,repeat_disagreement=False,mean_repeat_gap=0)
                   for i,name in enumerate(['candidate','other','Tie'])}
        stats=breakdown(rows,decisions)
        r=stats["total"]
        self.assertEqual((r["missing"],r["ties"],r["complete"],r["groups"]),(1,1,3,1))
        self.assertEqual(r["ci95"],[1/3,1/3])
        self.assertEqual(stats["strata"]["same_model"]["eligible"],0)
        self.assertNotIn("accuracy",summary(rows,{}))

    def test_repeat_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            calls=[]
            def fake(prompt):
                calls.append(prompt)
                self.assertEqual(json.loads(prompt.split("\n\n",1)[1]),{"passage":"synthetic"})
                return json.dumps(dict(evidence='synthetic',effect='fiction',scores=dict.fromkeys(DIMENSIONS,4)))
            ledger=Ledger(Path(tmp)/'db',2,fake)
            for i in (0,1,1,0):
                self.assertEqual(request(ledger,"version",("tag",i),"synthetic"),400)
            self.assertEqual(len(calls),2)

    def test_recheck_keeps_initial_attempts(self):
        import sqlite3
        from contextlib import closing
        from scripts.datasets.build_calibration.full_recheck import exhausted
        from scripts.datasets.build_calibration.checkpoints import InvalidVotes
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'db'
            bad=Ledger(path,4,lambda text:'{}')
            with self.assertRaises(InvalidVotes):
                request(bad,"v",("p",1),"sample")
            with closing(sqlite3.connect(path)) as db:
                self.assertTrue(exhausted(db,"v",("p",1),"sample"))
                self.assertFalse(exhausted(db,"v",("p",0),"sample"))
                reply=json.dumps(dict(evidence="sample",effect="plain",scores=dict.fromkeys(DIMENSIONS,4)))
                good=Ledger(path,4,lambda text:reply)
                self.assertEqual(request(good,"v/recheck",("p",1),"sample"),400)
                self.assertEqual(good.counts(),{"valid":1,"invalid":3})
