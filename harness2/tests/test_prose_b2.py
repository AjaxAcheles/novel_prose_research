"""B2 diagnostic safety and resume tests with no live calls."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import connected_b2 as b2


class Limits(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        override = patch.object(b2,"ROOT",self.root)
        override.start()
        self.addCleanup(override.stop)

    def test_attempts_bound_even_on_failure(self):
        judge = b2.Bounded(b2.MODEL,audit=self.root/"audit")
        judge.slot = "synthetic"
        with patch.object(b2,"LIMIT",1), patch.object(b2.iso,"codex_isolated",side_effect=TimeoutError) as cli:
            with self.assertRaises(TimeoutError):
                judge.call("test",None,"fixture-json-1")
            with self.assertRaisesRegex(RuntimeError,"call limit"):
                judge.call("test",None,"fixture-json-2")
            self.assertEqual(cli.call_count,1)

    def test_fidelity_first_and_resume(self):
        def respond(model,prompt,*,audit,**kwargs):
            if "baseline_scores" in prompt:
                if "lost" in prompt:
                    issue = dict(category="event",original="He ran.",rewrite="He lost.",
                                 claim="Changed event",beats=[1],certainty="confirmed")
                    issues = [issue]
                else:
                    issues = []
                result = dict(baseline_scores=[1],scores=[int("ran on" in prompt)],
                              baseline_issues=[],new_issues=issues)
            else:
                result = dict(evidence="He",dimension="voice",effect="Flat diction",
                              scores=dict.fromkeys(b2.ev.DIMENSIONS,4))
            answer = b2.json.dumps(result)
            b2.write_json(audit,dict(channel="codex_cli",model=model.split("/")[1],returncode=0,answer=answer))
            return answer

        cases = {k:(dict(ai_draft="He ran.",outline=["He ran."]),t,
                    dict(raw=dict(scene_edit=.05,scene_delta=.01),decisions={}))
                 for k,t in zip(b2.CASES,["He lost.","He walked.","He ran on."])}
        with patch.object(b2.iso,"codex_isolated",side_effect=respond) as cli, \
                patch.object(b2.iso,"probe_isolation"), patch.object(b2.ev,"preferences",return_value=""), \
                patch.dict(b2.os.environ,{}):
            b2.run(cases)
            b2.run(cases)
            self.assertEqual(cli.call_count,7)
        rows = b2.read_json(self.root/"summary.json")["rows"]
        self.assertEqual([r["gate"] for r in rows.values()],["fidelity","fidelity_uncertain","passed"])
        self.assertEqual(["literary" in r for r in rows.values()],[False,False,True])
