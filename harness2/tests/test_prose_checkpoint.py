from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
import json
import shutil
import tempfile

from scripts import evolution, prose_checkpoint, specialists
from scripts.prose_common import write_json


class CheckpointTests(TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.run = self.root / "run"
        self.run.mkdir()
        self.tasks = ["dev/weak-a", "dev/weak-b", "dev/hidden"]
        self.state = {}
        self.seed = prose_checkpoint.ensure_checkpoint(self.state,self.run,evolution.tree_files,
                                                         specialists._fingerprint,evolution.EDIT_POLICY)
        self.adapter = SimpleNamespace(
            spec=SimpleNamespace(runs_root=self.run),
            tasks=lambda split: self.tasks if split=="dev" else ["test/secret"],
            derived={"human_controls":["dev/hidden"]},
            proposer_model="codex_cli/test",
            scene=lambda task: {"quality_tier":"strong" if task=="dev/hidden" else "poor",
                                "human_control":task=="dev/hidden",
                                "human_gold":"SECRET FIDELITY TEXT never belongs inside any candidate source",
                                "ai_draft":"Example source scene"})
    def trial(self, key, rows, budget=1):
        candidate=self.run/key/"sandbox_candidate"
        candidate.parent.mkdir(parents=True,exist_ok=True)
        shutil.copytree(self.seed["candidate"],candidate)
        (candidate/"craft.py").write_text((candidate/"craft.py").read_text()+"\n# changed\n")
        spec={**self.seed["spec"],"planned_llm_calls":budget,
              "candidate_digest":specialists._fingerprint(evolution.tree_files(candidate))}
        return {"key":key,"candidate":candidate,"spec":spec,"rows":rows,"metrics":evolution.metrics(rows)}
    def rows(self, changed=False, control_loss=False):
        rows=[]
        for i,task in enumerate(self.tasks):
            tier="strong" if i==2 else "poor"
            ratio=.06 if changed and tier!="strong" else 0.0
            delta=-.1 if control_loss and tier=="strong" else 0.0
            rows.append({"task":task,"quality_tier":tier,"edit_ratio":ratio,
                         "judge":{"gate":"passed","quality_delta":delta,"composite":delta,"rubric":evolution.EDIT_POLICY,
                                  "comparisons":{"draft":{"delta":delta,"votes":[{}] if ratio else [],
                                                         "score":.5,"losses":[]}}},
                         "diversity":{"passed":True,"score":1.0,"voice_preservation":1.0},
                         "result":{"llm_calls":1,"local_cpu_seconds":0,"runtime_error":""}})
        return rows
    def advance(self, baseline, trials):
        return prose_checkpoint.advance(self.state,baseline,trials,self.tasks,self.run,
                                        evolution.tree_files,specialists._fingerprint)

    def test_seed_temperature_through_isolated_worker_and_ollama_payload(self):
        from scripts.candidate_isolation import probe_isolation
        from scripts import local_rewriter
        try:
            probe_isolation()
        except RuntimeError as exc:
            self.skipTest(str(exc))
        draft = "She notices that the door to the empty room is still open beside her."
        self.adapter.inputs = lambda task: {"ai_draft": draft}
        seed = Path(self.seed["candidate"])
        reply = {"message": {"content": "[P1] " + draft}, "done_reason": "stop"}
        with patch.object(local_rewriter, "_request", return_value=reply) as request:
            result = evolution._run_result(self.adapter, seed, self.seed["spec"], "dev/a",
                self.run / "result.json", 15, model="ollama/mock")
            self.assertFalse(result["runtime_error"], result)
            self.assertEqual(result["attribution"]["calls"][0]["temperature"], .9)
            self.assertEqual(request.call_args.args[1]["options"]["temperature"], .9)
            self.assertEqual(json.loads((self.run / "call-1.json").read_text())["generation_options"]["temperature"], .9)
            invalid = self.run / "invalid"
            shutil.copytree(seed, invalid)
            script = invalid / "pipeline.py"
            script.write_text(script.read_text().replace("temperature=0.9", "temperature=True"))
            with self.assertRaisesRegex(ValueError, "Invalid writer temperature"):
                evolution._simulated_request_check(invalid, [{"draft_excerpt":draft}], 1)
            request.assert_called_once()

    def test_temperature_in_external_dispatch_and_paired_replay(self):
        from scripts import writer_providers
        draft = "She notices that the door to the empty room is still open beside her."
        self.adapter.inputs = lambda task: dict(ai_draft=draft, context_before="", context_after="", metadata={})
        model = "nvidia/mock"
        calls = {}
        seed = Path(self.seed["candidate"])

        def worker(candidate, inputs, *, complete, **kwargs):
            complete("Draft", "", 1, source_span=[0, len(draft)], temperature=temperature)
            return {"llm_calls": 1}

        def dispatch(label, replay=False):
            return evolution._run_result(self.adapter, seed, self.seed["spec"], "dev/a",
                self.run / label / "result.json", 15, model=model, paired_calls=calls, replay_only=replay)

        with patch.object(evolution, "execute_candidate", side_effect=worker), \
             patch.object(writer_providers, "activation", return_value={"activation":{"scope":"scene"}}), \
             patch.object(writer_providers, "route_for"), \
             patch.object(writer_providers, "external_complete", return_value="Reply") as external:
            temperature = .9
            dispatch("trial")
            self.assertEqual(external.call_args.kwargs["temperature"], .9)
            self.assertEqual(external.call_args.kwargs["purpose"], "regular-dev")
            dispatch("paired", replay=True)
            temperature = .4
            with self.assertRaisesRegex(ValueError, "same writer request"):
                dispatch("different", replay=True)
            external.assert_called_once()

    def test_mismatched_sampling_cannot_advance(self):
        for mismatch in (dict(temperature=.4), dict(strategy="whole")):
            base, rows = self.rows(), self.rows(changed=True)
            for row in base + rows:
                row["result"]["sampling"] = dict(temperature=.9,strategy="recast")
            rows[0]["result"]["sampling"].update(mismatch)
            trial = self.trial("bad-"+next(iter(mismatch)), rows)
            self.assertEqual(self.advance(base,[trial])["decision"], "KEEP_BASE")

    def test_checkpoint_advances_then_rolls_back(self):
        trial=self.trial("better",self.rows(changed=True))
        self.assertEqual(self.advance(self.rows(),[trial])["decision"],"advance")
        self.assertEqual(self.state["previous_checkpoint"],self.seed)
        current=self.state["provisional_checkpoint"]
        self.assertEqual(prose_checkpoint.ensure_checkpoint(self.state,self.run,evolution.tree_files,
                         specialists._fingerprint,evolution.EDIT_POLICY),current)
        (trial["candidate"]/"craft.py").write_text("corrupt")
        restored=prose_checkpoint.ensure_checkpoint(self.state,self.run,evolution.tree_files,
                                                     specialists._fingerprint,evolution.EDIT_POLICY)
        self.assertEqual(restored,self.seed)
        self.assertNotIn("parent",self.state)
        self.assertNotIn("champion",self.state)
    def test_keep_base_for_tie_unjudged_control_loss_or_unmatched_budget(self):
        skipped=self.rows(changed=True);skipped[2]["judge"]["gate"]="skipped"
        for key,rows,budget in [("tie",self.rows(),1),("skip",skipped,1),
                                ("control-loss",self.rows(changed=True,control_loss=True),1),
                                ("different-budget",self.rows(changed=True),2)]:
            trial=self.trial(key,rows,budget)
            self.assertEqual(self.advance(self.rows(),[trial])["decision"],"KEEP_BASE")
            self.assertEqual(self.state["provisional_checkpoint"],self.seed)
    def test_composer_sees_complementary_source_without_hidden_data(self):
        round_root=self.run/"round-000001"
        round_root.mkdir()
        a=self.trial("a",self.rows())
        b=self.trial("b",self.rows())
        # Move the candidates into the actual round layout.
        for trial in (a,b):
            old=trial["candidate"].parent
            dest=round_root/trial["key"]
            old.rename(dest)
            trial["candidate"]=dest/"sandbox_candidate"
            write_json(dest/"proposal.json",trial["spec"])
            for row in trial["rows"]:
                write_json(dest/"evaluations"/(row["task"]+".json"),row)
            (dest/"pipeline.diff").write_text("+ hidden = 'CONTROL_SENTINEL'\n+ rewrite_scene = select_edits(data)\n")
        (a["candidate"]/"leaky.py").write_text("SECRET FIDELITY TEXT never belongs inside any candidate source")
        a["spec"]["candidate_digest"]=specialists._fingerprint(evolution.tree_files(a["candidate"]))
        snapshot={"provisional_seed":self.seed}
        calls=[]
        def composer(root,key,family,seed,*context,**kwargs):
            evidence=kwargs["composition"]
            manifest=json.loads((evidence/"evidence.json").read_text())
            self.assertEqual(len(manifest["reviewed_candidates"]),2)
            self.assertNotIn("dev/hidden",json.dumps(manifest))
            self.assertFalse(any(p.name=="leaky.py" for p in evidence.rglob("*.py")))
            self.assertEqual(kwargs["composition_budget"],1)
            calls.append(key)
            candidate=root/key/"sandbox_candidate"
            candidate.parent.mkdir()
            shutil.copytree(seed,candidate)
            (candidate/"craft.py").write_text((candidate/"craft.py").read_text()+"\n# composition\n")
            return candidate,{**self.seed["spec"],"candidate_digest":specialists._fingerprint(evolution.tree_files(candidate))}
        with patch.object(evolution,"propose",side_effect=composer), patch.object(evolution,"evaluate_tasks",return_value=self.rows(changed=True)):
            composed=evolution.compose_once(self.adapter,round_root,Path(self.seed["candidate"]),[],[],"",{},[],
                                             [a,b],self.tasks,snapshot,30)
        self.assertEqual(calls,["composition"])
        self.assertEqual(composed["key"],"composition")
        self.assertEqual(self.advance(self.rows(),[composed])["decision"],"advance")
    def test_composer_keep_base_checkpointed(self):
        round_root=self.run/"round-000002";round_root.mkdir()
        snapshot={"provisional_seed":self.seed}
        with patch.object(evolution,"propose",side_effect=evolution.ProposalRejected("KEEP_BASE")) as propose:
            for _ in range(2):
                self.assertIsNone(evolution.compose_once(self.adapter,round_root,Path(self.seed["candidate"]),
                       [],[],"",{},[],[],self.tasks,snapshot,30))
        propose.assert_called_once()

    def test_composed_tree_passes_shared_proposal_verifier(self):
        round_root=self.run/"round-verify"
        export=self.root/"export"
        export.mkdir()
        write_json(export/"evidence.json",{"observations":[]})
        def model(model,prompt,*,candidate,**kwargs):
            self.assertEqual(kwargs["research_evidence"],export)
            self.assertFalse(kwargs["retry_quota"])
            (candidate/"craft.py").write_text((candidate/"craft.py").read_text()+"\n# tested change\n")
            return json.dumps({"hypothesis":"Combine tested components","expected_mechanism":"Preserve source anchors",
                               "family":"full-scene","metadata_used":[],"planned_llm_calls":1})
        with patch.object(evolution,"codex_isolated",side_effect=model) as codex, \
             patch("scripts.stylometrics.reference_statistics",return_value={}), \
             patch.object(evolution,"_model_evidence",wraps=evolution._model_evidence) as learned, \
             patch.object(evolution,"_simulated_request_check",wraps=evolution._simulated_request_check) as simulate:
            candidate,spec=evolution.propose(round_root,"composition","prompt",Path(self.seed["candidate"]),
                [],[],"",{},[],"codex_cli/test",30,composition=export,composition_budget=1)
        codex.assert_called_once()
        learned.assert_called_once()
        simulate.assert_called_once()
        self.assertTrue(spec["composition"])
        self.assertEqual(spec["candidate_digest"],specialists._fingerprint(evolution.tree_files(candidate)))
        self.assertTrue((candidate.parent/"pipeline.diff").is_file())

    def test_parallel_then_sequential_retains_composition_without_promotion(self):
        from scripts import prose_experience
        from unittest.mock import Mock
        dev=[f"dev/weak-{i}" for i in range(19)]+["dev/hidden"]
        held=[f"test/held-{i}" for i in range(8)]
        mini=dev[:5]+["dev/hidden"]
        adapter=SimpleNamespace(
            spec=SimpleNamespace(runs_root=self.run),proposer_model="codex_cli/test",
            executor_model="ollama/test",judge_model="codex_cli/test",
            tasks=lambda split:dev if split=="dev" else held,
            derived={"human_controls":["dev/hidden"]},
            scene=lambda task:{"quality_tier":"strong" if task=="dev/hidden" else "poor",
                               "human_control":task=="dev/hidden","ai_draft":"An ordinary sentence.",
                               "metadata":{"book_id":"book","genre":"fiction","era":"modern"}},
        )
        args=SimpleNamespace(k=1,workers=1,seed=0,mini_dev_only=False,proposer_timeout=30)
        state={}
        seed_records=[]
        composition_calls=[]
        def propose(root,key,family,seed,*context,**kwargs):
            if kwargs.get("composition") is not None:
                composition_calls.append(root.name)
                if root.name=="round-000002":
                    raise evolution.ProposalRejected("KEEP_BASE")
                family="full-scene"
            else:
                seed_records.append((root.name,Path(seed).resolve()))
            candidate=root/key/"sandbox_candidate"
            candidate.parent.mkdir(parents=True,exist_ok=True)
            shutil.copytree(seed,candidate)
            (candidate/"craft.py").write_text((candidate/"craft.py").read_text()+"\n# " + key + "\n")
            spec={"family":family,"planned_llm_calls":1,"edit_policy":evolution.EDIT_POLICY,
                  "hypothesis":"Test partial evidence","expected_mechanism":"Source binding",
                  "candidate_digest":specialists._fingerprint(evolution.tree_files(candidate))}
            (candidate.parent/"pipeline.diff").write_text("+ rewrite_scene = select_edits(data)\n")
            write_json(candidate.parent/"proposal.json",spec)
            return candidate,spec
        def evaluate_tasks(adapter,root,key,candidate,spec,tasks,snapshot,champion,*,gold,timeout,screen_noop=False):
            self.assertFalse(gold)
            rows=[]
            for i,task in enumerate(tasks):
                strong=task=="dev/hidden"
                changed=(str(root.name)=="round-000001" and key=="composition" and i<2
                         or str(root.name)=="round-000002" and key=="checkpoint-baseline" and i<2)
                ratio=.05 if changed else 0.0
                row={"task":task,"candidate":key,"quality_tier":"strong" if strong else "poor",
                     "edit_ratio":ratio,"judge":{"gate":"passed","quality_delta":0.0,"composite":0.0,
                       "rubric":evolution.EDIT_POLICY,"comparisons":{"draft":{"delta":0.0,"score":.5,
                           "material_win":False,"votes":[{}] if changed else [],"losses":[]}}},
                     "diversity":{"passed":True,"score":1.0,"voice_preservation":1.0},
                     "result":{"llm_calls":1,"local_cpu_seconds":0,"runtime_error":""}}
                rows.append(row)
                write_json(root/key/"evaluations"/(task+".json"),row)
            return rows
        with patch.object(evolution,"stratified",return_value=mini), \
             patch.object(evolution,"reference_material",return_value=({},[])), \
             patch.object(evolution,"propose",side_effect=propose), \
             patch.object(evolution,"evaluate_tasks",side_effect=evaluate_tasks), \
             patch.object(evolution,"log_trial"), \
             patch("scripts.prose_calibration.promotion_allowed",return_value=False):
            state=evolution.run_round(adapter,args,dev,held,self.run/"round-000001",state,"parallel",
                                      log_rows=Mock(),queue_review=Mock())
            first=state["provisional_checkpoint"]
            self.assertEqual(first["id"],"composition")
            self.assertEqual(len(state["research_schedule"]["completed"]),5)
            state["round"]=1
            state=evolution.run_round(adapter,args,dev,held,self.run/"round-000002",state,"sequential",
                                      log_rows=Mock(),queue_review=Mock())
        self.assertEqual(composition_calls,["round-000001","round-000002"])
        self.assertEqual(seed_records[-1],("round-000002",Path(first["candidate"])))
        self.assertEqual(state["provisional_checkpoint"],first)
        self.assertEqual(len(state["research_schedule"]["completed"]),6)
        self.assertNotIn("parent",state)
        self.assertNotIn("champion",state)
        self.assertTrue(prose_experience._read_records(self.run))
