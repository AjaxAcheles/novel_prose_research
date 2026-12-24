import unittest
from unittest.mock import Mock, patch
from pathlib import Path
import tempfile
from scripts.datasets.build_calibration.offline_report import analyze
from scripts.datasets.build_tmas_benchmark import window, writers
from scripts.datasets.build_tmas_benchmark.drafting import render, inspect_draft, pilot_gate
from scripts.datasets.build_tmas_benchmark.review import check_assessment, passes, check_outline
from scripts.writer_providers import ChargeReported, RouteBlocked


class Pilot(unittest.TestCase):
    def setUp(self):
        self.scene=dict(gold="gold " * 700, before="The sun rose.",after=None,
                        requested="strong",split="train",source="train/unique-id")
        self.info=dict(outline=["He walked."]*6, proper_nouns=["Ed"], genre="drama",pov="first",
                       tense="past",tone="dry",character_notes="Ed")

    def test_auc_and_boundaries(self):
        x=analyze([(1.35,1),(2,2)])
        self.assertEqual(x["auc"],.625)
        self.assertEqual(x["paired"],.75)
        self.assertEqual(x["thresholds"]["0.35"]["ties"],2)
        self.assertIsNone(x["thresholds"]["0.35"]["conditional"])

    def test_offsets(self):
        story="\n".join(["Élan "*99+"left."]*13)
        scene,_=window(dict(inputs="irrelevant",targets=story))
        self.assertEqual(scene["counts"],[300,700,200])
        a,b=scene["offsets"][1]
        self.assertEqual(story[a:b],scene["gold"])
        short,_=window(dict(inputs="irrelevant",targets="\n".join(story.splitlines()[:9])))
        self.assertIsNone(short["after"])

    def test_privacy(self):
        request=render(self.scene,self.info,{})
        for forbidden in ("unique-id","gold","strong","train"):
            self.assertNotIn(forbidden,request)
        for split in ("test","validation"):
            with self.assertRaises(ValueError):
                render(dict(self.scene,split=split),self.info,{})
        with self.assertRaises(ValueError):
            check_outline(dict(self.info,rationale="private"),self.scene["gold"])
        with self.assertRaises(ValueError):
            check_outline(dict(self.info,tone="gold "*8),self.scene["gold"])

    def test_three_attempts_and_overlap(self):
        mock=Mock()
        mock.call.side_effect=[("short",dict(seconds=1)),("gold "*700,dict(seconds=2)),
                              ("Norvella1Alias "*700,dict(seconds=3))]
        answer,history=writers.generate(mock,writers.MODELS[0],0,self.scene,self.info)
        self.assertEqual(len(history),3)
        self.assertTrue(history[1]["flagged"])
        self.assertEqual(answer.split(),["Ed"]*700)
        self.assertTrue(inspect_draft(self.scene,"words "*525,{})[1]["valid_length"])
        self.assertFalse(inspect_draft(self.scene,"words "*911,{})[1]["valid_length"])

    def test_cost_stop(self):
        for value in ("invalid",.01,"NaN"):
            with self.assertRaises(ChargeReported):
                writers.costs({"usage":{"details":{"cost":value}}},set())
        with self.assertRaises(RouteBlocked):
            writers.costs(dict(provider="other"),set())

    def test_cached_dispatch_and_halt(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(writers,"WORK",Path(tmp)), \
                patch.object(writers,"verify",return_value={}), \
                patch.object(writers.api,"external_complete",return_value="ok") as post:
            w=writers.Writer()
            w.key="nvapi-fake"
            args=(writers.MODELS[0],"synthetic","fiction")
            w.call(*args)
            writers.Writer().call(*args)
            self.assertEqual(post.call_count,1)
            with self.assertRaises(ValueError):
                w.call(*args[:2],"changed")
            post.side_effect=ChargeReported()
            with self.assertRaises(ChargeReported):
                w.call(args[0],"0-0","scene")
            with self.assertRaises(ValueError):
                writers.Writer()

    def test_quality_gate(self):
        v=dict(tier="poor",beat_scores=[1]*6,omissions=[],defects=[],duplication=False,critical_errors=[])
        self.assertTrue(passes(check_assessment(v,6)))
        self.assertFalse(passes(dict(v,critical_errors=["wrong speaker"])))
        rows=[dict(passed=True,observed="poor") for _ in range(4)]+[dict(passed=False,observed="strong")]
        self.assertFalse(pilot_gate(rows))
        rows[2]["observed"]="mediocre"
        self.assertTrue(pilot_gate(rows))


class RevisedPilot(unittest.TestCase):
    def setUp(self):
        self.scene=dict(gold="gold "*700, before="a quiet village in a hollow between two rivers",
                        after="the green car drove slowly past the front gate",
                        requested="poor",split="train",source="train/unique-id")
        self.info=dict(outline=["She opened a little orange box under her bed."]*6,
                       proper_nouns=["Ann"],genre="drama",pov="first",tense="past",
                       tone="dry",character_notes="Ann")

    def test_chronological(self):
        from scripts.datasets.build_tmas_benchmark.chronological import render
        p=render(self.scene,self.info,{})
        order=[p.index(k) for k in (self.scene["before"],"START 1.","Beat 2.","END 6.",self.scene["after"])]
        self.assertEqual(order,sorted(order))
        self.assertNotIn("unique-id",p)
        self.assertNotIn("gold",p)
        self.assertIn("story ends",render(dict(self.scene,after=None),self.info,{}))
        with self.assertRaises(ValueError):
            render(dict(self.scene,split="test"),self.info,{})

    def test_reject_copy_and_stop_at_first_clean(self):
        from scripts.datasets.build_tmas_benchmark.chronological import generate
        client=Mock()
        client.call.side_effect=[((s+" ")*75,{"seconds":1}) for s in
            [self.scene["after"],self.info["outline"][0],"fresh text in this passage stays original throughout"]]
        text,h=generate(client,writers.MODELS[0],0,self.scene,self.info)
        self.assertEqual([r["copied"] for r in h],[True,True,False])
        self.assertTrue(text.startswith("fresh"))

    def test_copy_denominator_and_union(self):
        from scripts.datasets.build_tmas_benchmark.chronological import copying
        from scripts.build_benchmark import compare_draft
        s=dict(self.scene,after=self.scene["before"])
        text=s["before"]+" "+self.info["outline"][0]
        scores=copying(text,s,self.info)
        self.assertEqual(scores["before"],compare_draft(text,s["before"])["eight_gram_overlap"])
        self.assertAlmostEqual(scores["combined"],scores["before"]+scores["outline"])
        self.assertEqual(scores["after"],scores["before"])

    def test_synthetic_failure_classification(self):
        from io import BytesIO
        from urllib.error import HTTPError
        def classify(data):
            try:
                try:
                    raise HTTPError("https://example.org",404,"error",{},BytesIO(data))
                except HTTPError:
                    raise RouteBlocked("404") from None
            except RouteBlocked as e:
                return writers.synthetic_404(e)
        self.assertEqual(classify(b'{"detail":"Specified function in account secret is not found"}'),
                         "function not found for account")
        with self.assertRaises(ChargeReported):
            classify(b'{"cost":0.5}')


class FinalPilot(unittest.TestCase):
    def setUp(self):
        self.scene=dict(gold="hidden "*700, before="The door closed.",after="The visitors left.",
                        requested="poor",split="train",source="train/unique-id")
        self.info=dict(outline=["She opened the little box."]*6,proper_nouns=["May"],
                       genre="drama",pov="first",tense="past",tone="dry",character_notes="May")

    def test_plain_prompt(self):
        from scripts.datasets.build_tmas_benchmark.final_pilot import render, HEADING
        p=render(self.scene,self.info,{})
        self.assertLess(p.index("door closed"),p.index("opened the little"))
        self.assertLess(p.index("opened the little"),p.index("visitors left"))
        self.assertFalse(HEADING.search(p))
        for forbidden in ("START","END","Beat 1","hidden","unique-id"):
            self.assertNotIn(forbidden,p)
        with self.assertRaises(ValueError):
            render(dict(self.scene,split="test"),self.info,{})

    def test_detect_headings_and_end_duplicate_repair(self):
        from scripts.datasets.build_tmas_benchmark.final_pilot import generate, HEADING
        for bad in ("START 1. prose","Beat 2. prose","END 4","1. He left.","# That day","End of scene","**Scene:**"):
            self.assertTrue(HEADING.search(bad),bad)
        self.assertFalse(HEADING.search("Start with the lamp, she thought."))
        w=Mock()
        w.call.return_value=("Beat 1. "+"fresh "*700,dict(seconds=1))
        text,h=generate(w,"mock",0,self.scene,self.info)
        self.assertIsNone(text)
        self.assertTrue(h[0]["heading"])
        self.assertFalse(h[0]["copied"])
        self.assertTrue(h[1]["repeated"])
        self.assertEqual(w.call.call_count,2)

    def test_rank_ties(self):
        from scripts.datasets.build_calibration.wqrm_audit import midranks
        self.assertEqual(midranks([8,2,2,4]),[4,1.5,1.5,3])
