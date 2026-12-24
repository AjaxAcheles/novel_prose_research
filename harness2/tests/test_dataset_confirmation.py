import unittest
import json
from scripts.datasets.build_calibration.confirm import noise, threshold, run_one, TASKS, series
from scripts.prose_reward import DIMENSIONS


class Confirmation(unittest.TestCase):
    def test_repeats(self):
        ratings=[100,120,150,180]
        self.assertEqual(noise(ratings,1),[20,50,80,30,60,30])
        self.assertEqual(noise(ratings,2),[55,25,5])
        self.assertEqual(threshold([ratings],1),80)
        self.assertEqual(threshold([[200]*4]*11+[ratings],1),0)
        self.assertEqual(series(dict(zip(TASKS,ratings))),ratings)

    def test_isolated_repeat_keys_and_real_separator(self):
        class Mock:
            def __init__(self):
                self.labels=set()
                self.pairs=[]
            def request(self,judge,prompt,label,validate):
                self.labels.add(label)
                data=json.loads(prompt.split("\n\n",1)[1])
                if "passage" in data:
                    return validate(dict(evidence=data["passage"], effect="concrete",
                                         scores=dict.fromkeys(DIMENSIONS,5)))
                self.pairs.append((data["A"],data["B"]))
                return validate(dict(evidence=[],dimensions=dict.fromkeys(DIMENSIONS,0),
                                     margin=.5,preference="A"))
        fake=Mock()
        row=dict(id="fixture",sides=("left","right"))
        scores={t:run_one(row,t,fake,"v1") for t in TASKS}
        self.assertEqual(len(fake.labels),6)
        self.assertEqual(series(scores),[500]*4)
        self.assertEqual(scores["pair"]["decision"],"Tie")
        self.assertEqual(sorted(fake.pairs),[("left","right"),("right","left")])

    def test_exact_threshold(self):
        from scripts.datasets.build_calibration.confirmation_report import gap,verdict,wilson
        self.assertEqual(gap([300,400,500,305],2),47.5)
        for x in (-47.5,47.5):
            self.assertEqual(verdict(x,47.5),"Tie")
        self.assertEqual(verdict(50,47.5),"candidate")
        self.assertEqual(verdict(-50,47.5),"other")
        self.assertAlmostEqual(wilson(12,24)[0],.3143,places=3)

    def test_leave_one_out(self):
        from scripts.datasets.build_calibration.confirmation_report import limits_summary
        from scripts.datasets.build_calibration.confirm import freeze
        data={i:dict(zip(TASKS,[500,500,500,500,
                  dict(decision="Tie",scores=[.5,.5],raw=["Tie","Tie"])])) for i in range(12)}
        data[0]["00"]=600
        summary=limits_summary(data,freeze(data))
        self.assertEqual(summary["1"]["contrasts"],72)
        self.assertEqual(summary["2"]["contrasts"],36)
        self.assertEqual(summary["2"]["leave_one_out"]["false_improvements"],1)
        self.assertEqual(summary["pair"]["false_differences"],0)
