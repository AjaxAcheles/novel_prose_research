import json
import unittest
from scripts.datasets.build_calibration.bias import trial, variant, single, unpack, jobs, cases, ARMS
from scripts.prose_reward import DIMENSIONS


class Fake:
    def __init__(self, mode):
        self.mode = mode
        self.seen = []

    def request(self, judge, prompt, label, validate):
        data = json.loads(prompt[prompt.index("{"):])
        self.seen.append(data)
        if "passage" in data:
            return validate(dict(evidence=data["passage"],effect="test",
                                 scores=dict.fromkeys(DIMENSIONS, 7 if data["passage"]=="good" else 1)))
        preference = next(k for k in data if k in ("A","B")) if self.mode=="first" else next(k for k in ("A","B") if data[k]=="good")
        return validate(dict(evidence=[],dimensions=dict.fromkeys(DIMENSIONS,0),margin=.5,preference=preference))


class BiasTest(unittest.TestCase):
    row = dict(id="private_marker",sides=("good","bad"))

    def test_objective_choice(self):
        for arm in ARMS:
            fake = Fake("text")
            self.assertEqual(trial(self.row,arm,fake,"test")["decision"],"candidate")
            self.assertEqual(len(fake.seen),2)
            self.assertNotIn("private_marker",str(fake.seen))
            if arm=="solo":
                self.assertTrue(all(set(x)=={"passage"} for x in fake.seen))
            else:
                self.assertEqual(fake.seen[0]["A"],fake.seen[1]["B"])
                self.assertEqual(fake.seen[0]["B"],fake.seen[1]["A"])

    def test_first_position(self):
        for arm in set(ARMS)-{"solo"}:
            result = trial(self.row,arm,Fake("first"),"test")
            self.assertEqual(result["raw"],"BB" if arm=="reverse_keys" else "AA")
            self.assertEqual(result["decision"],"Tie")

    def test_separator(self):
        p = r'prompt\n\n{"A": "one", "B": "two"}'
        self.assertEqual(variant(p,"newline"),p.replace(r"\n\n","\n\n"))
        self.assertEqual(unpack(variant(p,"reverse_keys"))[1],unpack(p)[1])

    def test_solo_invalid(self):
        _,validate=single("good")
        with self.assertRaises(ValueError):
            validate(dict(evidence="fake",effect="test",scores=dict.fromkeys(DIMENSIONS,5)))

    def test_assignment(self):
        rows=[dict(id=str(i),group=str(i),source="wpb" if i%2 else "lamp",genre="fiction",
                   length="within",counts=[90,90],sides=("word "*90,"other "*90)) for i in range(100)]
        items=list(cases(rows))
        self.assertEqual(len(jobs(items)),48)
        self.assertEqual(sum(a["sides"][0]==a["sides"][1] for a in items),2)

    def test_match_labels_against_display(self):
        from scripts.datasets.build_calibration.bias_report import matched
        def result(x,y):
            return matched({"id":{"production":{"raw":x},"reverse_keys":{"raw":y}}})
        self.assertEqual(result("AA","BB")["same_displayed_text"],2)
        self.assertEqual(result("AA","AA")["same_letter"],2)
        self.assertEqual(result("AB","AB")["same_displayed_text"],2)
        self.assertEqual(result("TT","TT")["involving_tie"],2)

    def test_ties_versus_conflicts(self):
        from scripts.datasets.build_calibration.bias_report import summary
        values=[dict(decision="Tie",raw="TT",scores=[.5,.5]),
                dict(decision="Tie",raw="AA",scores=[1,0])]
        result=summary(values,"production")
        self.assertEqual(result["ties"],2)
        self.assertEqual(result["disagreement"],1)
        self.assertEqual(result["tie_votes"],2)
        self.assertEqual(result["first_displayed"],2)

    def test_control_identity_is_forced(self):
        row = dict(self.row,sides=("good","good"))
        fake=Fake("first")
        trial(row,"production",fake,"test")
        self.assertEqual(len(fake.seen),2)
        self.assertEqual(fake.seen[0],fake.seen[1])

    def test_evidence_first_requires_order(self):
        class Wrong:
            def request(self,judge,prompt,label,validate):
                return validate(dict(preference="A",margin=.6,dimensions=dict.fromkeys(DIMENSIONS,0),evidence=[]))
        with self.assertRaisesRegex(ValueError,"wrong order"):
            trial(self.row,"evidence",Wrong(),"test")
