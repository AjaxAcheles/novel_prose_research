from unittest import TestCase, mock
from types import SimpleNamespace
from scripts import phase3_gate as gate, writer_providers as w, controlled_rewrite_pilot as pilot
from scripts.candidate_isolation import _codex_options


class GateTests(TestCase):
    def test_whitelist(self):
        text = "She realizes she left the book on the counter when she opened the window."
        adapter = SimpleNamespace(derived={"human_controls":["dev/control"]},
            tasks=lambda split:["dev/control","dev/weak","dev/strong"],
            scene=lambda task:dict(ai_draft=text,quality_tier="strong" if task=="dev/strong" else "poor"))
        requests = gate.approved_requests(adapter,adapter.tasks("dev")+["test/a"])
        self.assertEqual(list(requests),["dev/weak"])
        writer = gate.Gate(requests,requests.keys())
        prompt,count,_ = next(iter(requests["dev/weak"].values()))
        opts = dict(temperature=.9,target_words=count,response_format="plain")
        with mock.patch.object(w, "external_complete", return_value="ok") as call:
            for task,p,options in [("test/a",prompt,opts),("dev/control",prompt,opts),
                    ("dev/weak",prompt+" added",opts),("dev/weak",prompt,dict(opts,temperature=.4))]:
                with self.assertRaises(ValueError):
                    writer.complete(task,p,"",options,None,10)
            self.assertEqual(writer.complete("dev/weak",prompt,"",opts,None,10),"ok")
            call.assert_called_once()

    def test_composer_read_only(self):
        self.assertNotIn("research_evidence",str(_codex_options("default",edit=True)))
        self.assertIn('"/work/research_evidence"="read"',str(_codex_options("default",edit=True,composition=True)))

    def test_panel(self):
        rows=[dict(task=str(i),status="generated",gate="passed") for i in range(6)]
        self.assertTrue(pilot.valid_panel(rows))
        rows[0]["status"]="failed"
        self.assertFalse(pilot.valid_panel(rows))

    def test_charge(self):
        for cost in (.01,"0.001",-1,"bad"):
            with self.assertRaises(w.ChargeReported):
                w.check_cost({"usage":{"cost":cost}})
        w.check_cost({"usage":{"cost":0}})

    def test_stream_charge_halts_before_accepting_content(self):
        import os
        route = dict(model_id="mock", key_env="MOCK_WRITER", endpoint="https://example.invalid")
        with mock.patch.dict(os.environ, {"MOCK_WRITER":"fake"}), \
             mock.patch.object(w, "route_for", return_value=route), \
             mock.patch.object(w, "build_opener") as opener:
            response = opener.return_value.open.return_value.__enter__.return_value
            response.headers = {"Content-Type":"text/event-stream"}
            response.__iter__.return_value = [
                b'data: {"model":"mock","choices":[{"delta":{"content":"Story."},"finish_reason":"stop"}]}',
                b'data: {"usage":{"cost":0.001}}', b'data: [DONE]']
            with self.assertRaises(w.ChargeReported):
                w.external_complete("nvidia/mock","Draft",purpose="pilot",target_words=5)

    def test_bounded_rejects_authority_and_heldout(self):
        from scripts import evolution
        from pathlib import Path
        adapter = SimpleNamespace(phase3_gate=gate.Gate({},[]),executor_model=gate.MODEL)
        args = SimpleNamespace(workers=1,mini_dev_only=True)
        for state, held in [({"parent":{"id":"old"}},[]),({"champion":{"id":"old"}},[]),({},["test/secret"])]:
            with self.assertRaisesRegex(ValueError,"Invalid bounded"):
                evolution.run_round(adapter,args,[],held,Path("."),state,"parallel",log_rows=None,queue_review=None)

    def test_composer_quota_does_not_become_keep_base(self):
        import json, tempfile
        from pathlib import Path
        from scripts import evolution
        with tempfile.TemporaryDirectory() as folder, \
             mock.patch("scripts.prose_checkpoint.export_composition",side_effect=evolution.ProposerError("usage limit")):
            root = Path(folder)
            evolution.compose_once(None,root,None,[],[],"",{},[],[],[],{},30)
            self.assertEqual(json.loads((root/"compose-decision.json").read_text()),
                             {"decision":"unavailable","reason":"quota"})
