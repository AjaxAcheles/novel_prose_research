import concurrent.futures
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest import TestCase

from scripts import prose_experience as experience
from scripts.prose_common import write_json


class ExperienceTests(TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.store = self.root / "runs"
        self.round = self.store / "cx-old" / "round-000001"
        self.branch = self.round / "proposal-01"
        self.adapter = SimpleNamespace(
            spec=SimpleNamespace(runs_root=self.store),
            proposer_model="codex_cli/test",
            derived={"human_controls": ["dev/hidden-control"]},
            tasks=lambda split: ["dev/weak", "dev/hidden-control", "dev/strong"],
            scene=lambda task: {"quality_tier": "strong" if task=="dev/strong" else "poor"},
        )
        self.write_row("dev/weak", {
            "task": "dev/weak", "judge": {"gate":"constraints", "errors":["PRIVATE_JUDGE_RATIONALE"]},
            "result":{"runtime_error":"Too many tagged passages for a bounded rewrite",
                      "rewritten_text":"PRIVATE_WEAK_TEXT"}, "edit_ratio":0.0})
        self.write_row("dev/hidden-control", {
            "task":"dev/hidden-control", "judge":{"gate":"passed"}, "result":{"rewritten_text":"CONTROL_SENTINEL"}})
        self.write_row("dev/strong", {"task":"dev/strong","judge":{"gate":"passed"},"result":{}})
        self.write_row("test/held", {"task":"test/held","judge":{"gate":"passed"},"result":{"rewritten_text":"TEST_SENTINEL"}})
        write_json(self.branch / "proposal.json", {"family":"hybrid"})
        (self.branch / "pipeline.diff").write_text(
            '--- parent/test/held.py\n+++ candidate/hidden-control.py\n+ data = "CONTROL_SENTINEL"\n'
            '+ rewrite_scene = select_edits(data)\n+ # TEST_SENTINEL\n')
        write_json(self.round / "summary.json", {"dev":{"other":{"stage":"proposal-rejected","proposal_error":"CONTROL_SENTINEL"}}})

    def write_row(self, task, value):
        write_json(self.branch / "evaluations" / (task + ".json"),value)

    def test_backfill_idempotent_and_catalog_blind(self):
        original={str(p):p.read_bytes() for p in self.round.rglob("*") if p.is_file()}
        first=experience.backfill(self.adapter)
        files=(self.store/"experience.jsonl").read_bytes(),(self.store/"EXPERIENCE.md").read_bytes()
        second=experience.backfill(self.adapter)
        self.assertEqual(first,second)
        self.assertEqual(files,((self.store/"experience.jsonl").read_bytes(),(self.store/"EXPERIENCE.md").read_bytes()))
        self.assertEqual(original,{str(p):p.read_bytes() for p in self.round.rglob("*") if p.is_file()})
        exported=json.dumps(experience._public_evidence(first[0]["citations"]))
        rendered=(self.store/"EXPERIENCE.md").read_text()
        for forbidden in ("hidden-control","test/held","CONTROL_SENTINEL","TEST_SENTINEL",
                          "PRIVATE_JUDGE_RATIONALE","PRIVATE_WEAK_TEXT","dev/weak"):
            self.assertNotIn(forbidden,exported+rendered)
        self.assertIn("16 unique",rendered)
        self.assertTrue(experience.retrieve(self.store))
        self.assertEqual(len(first[0]["attributions"]),1)

    def test_all_failed_reflects_once_and_retry_preserves_evaluations(self):
        attempts=[]
        original=(self.branch/"evaluations/dev/weak.json").read_bytes()
        def flaky(prompt,export):
            evidence=json.loads((export/"evidence.json").read_text())
            self.assertEqual([p.name for p in export.iterdir()], ["evidence.json"])
            attempts.append(evidence)
            if len(attempts)==1:
                raise RuntimeError("transient")
            return json.dumps([{"component":"writer transport","verdict":"hurt",
                                "cue":"A structured request exceeds its limit",
                                "lesson":"Check passage count before dispatch.",
                                "confidence":"high","citations":[evidence[0]["id"]]}])
        self.assertEqual(experience.reflect_round(self.adapter,self.round,reflector=flaky)["status"],"pending")
        self.assertEqual(experience.reflect_round(self.adapter,self.round,reflector=flaky)["status"],"complete")
        experience.reflect_round(self.adapter,self.round,reflector=flaky)
        self.assertEqual(len(attempts),2)
        self.assertEqual((self.branch/"evaluations/dev/weak.json").read_bytes(),original)
        self.assertEqual(len(experience._read_records(self.store)),1)
        self.assertIn("16 unique",json.dumps(experience.retrieve(self.store)))

    def test_new_cited_lessons_displace_old_cues_and_freeze_per_family(self):
        ref = "a" * 20
        old = [experience._lesson(cue, "Older advice.", [ref], verdict, component=component)
               for cue, verdict, component in (
                   ("Structured writer requests contain many passages", "hurt", "writer transport"),
                   ("A writer echoes flat prose or changes story details", "helped", "reconstruction"),
                   ("Local writer pool switches models", "helped", "writer transport"))]
        experience._store_record(self.store, experience._record(self.root / "old",
            [{"id":ref, "family":"hybrid", "observation":{}}], old, kind="phase1"))
        snapshot = {}
        families = ["hybrid", "full-scene"]
        experience.freeze_experience(snapshot, self.store, families)
        frozen = json.loads(json.dumps(snapshot))
        self.assertEqual(len(frozen["experience"]), 3)

        def reflect(prompt, export):
            # Cite the row alone. Its candidate links it to a reviewed hybrid diff.
            row = json.loads((export / "evidence.json").read_text())[0]
            refs = [row["id"]]
            helped = experience._lesson("Guard partial output", "Recheck IDs.", refs, "helped",
                                         component="parser")
            hurt = experience._lesson("Overlapping spans", "Compare before splicing.", refs, "hurt",
                                       component="selection")
            return json.dumps([helped, hurt, dict(helped), dict(hurt, cue="Weak", confidence="low"),
                               dict(hurt, cue="Mixed", verdict="confounded")])

        self.write_row("dev/weak", {"task":"dev/weak", "judge":{"gate":"passed"}, "edit_ratio":0.05})
        experience.reflect_round(self.adapter, self.round, reflector=reflect)
        scene = experience._lesson("Check scene order", "Align beats.", [ref], "hurt", component="order")
        unsafe = dict(scene, cue="test/held", lesson="CONTROL_SENTINEL")
        experience._store_record(self.store, experience._record(self.root / "next",
            [{"id":ref, "family":"full-scene", "observation":{}}], [scene, unsafe]))
        selected = experience.retrieve(self.store, family="hybrid", limit=3)
        self.assertEqual([row["cue"] for row in selected[:2]], ["Guard partial output", "Overlapping spans"])
        self.assertEqual(experience.retrieve(self.store, limit=1)[0]["cue"], scene["cue"])
        self.assertEqual(experience.retrieve(self.store, family="full-scene")[0]["cue"], scene["cue"])
        self.assertEqual(len({row["hash"] for row in selected}), 3)
        for marker in ("test/held", "CONTROL_SENTINEL", "PRIVATE_", "hidden-control", "pointer", "dev/weak"):
            self.assertNotIn(marker, json.dumps(selected))
        experience.freeze_experience(snapshot, self.store, families)
        self.assertEqual(snapshot, frozen)
        legacy = {"experience": frozen["experience"]}
        experience.freeze_experience(legacy, self.store, families)
        self.assertEqual(legacy, {"experience": frozen["experience"]})
        fresh = {}
        experience.freeze_experience(fresh, self.store, families)
        self.assertEqual(fresh["experience_by_family"]["hybrid"], selected)

    def test_unknown_citation_and_concurrent_atomic_appends(self):
        citations=experience.build_dev_evidence(self.adapter,self.round)
        with self.assertRaises(ValueError):
            experience._valid_reflection('[{"citations":["fabricated"]}]',citations)
        def save(i):
            record=experience._record(self.root/str(i), [],[],kind="fixture")
            experience._store_record(self.store, record)
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(save,range(12)))
        self.assertEqual(len(experience._read_records(self.store)),12)
