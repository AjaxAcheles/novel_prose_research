"""Bounded live screen checks. No network or models."""

# ruff: noqa: E402 - load workspace before scripts
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from harness2.benchmarks.novel_prose import workspace

workspace()
from scripts.prose_common import read_json, write_json

from scripts import live_matched as live


class LiveScreen(TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.ledger = live.Ledger(self.root, "test", live.TOTAL, live.PER_ARM)
        self.draft = " ".join(
            f"She notices that the book on the desk is open to page {i}." for i in range(13)
        )
        self.targets, self.prompt, self.words = live.revision.request(self.draft, "A quiet room.")
        self.task = "dev/fixture"
        self.opts = {"target_words": self.words, "temperature": 0.9, "response_format": "plain"}

    def gate(self):
        requests = {
            self.task: {
                live.providers.fingerprint(["", self.prompt]): (self.prompt, self.words, "baseline")
            }
        }
        key = live.providers.fingerprint(["", live.payload("challenger", self.prompt)])
        return live.ScreenGate(
            requests, [self.task], "challenger", {self.task: key}, self.ledger, "test-secret"
        )

    def test_numeric_order_and_exact_contrast(self):
        a, b = [live.payload(arm, self.prompt) for arm in live.ARMS]
        self.assertEqual(len(self.targets), 13)
        self.assertEqual(b.replace(" " + live.research_decision.INSTRUCTIONS["recast"], ""), a)
        original = json.loads(self.prompt.split("\n\n")[1])
        self.assertEqual(original, json.loads(a.split("\n\n")[1]))
        self.assertEqual(list(json.loads(a.split("\n\n")[1])["targets"]), [f"P{i}" for i in range(1, 14)])
        with self.assertRaises(RuntimeError):
            live.payload("challenger", live.revision.request(self.draft, outline="secret")[1])
        with self.assertRaises(RuntimeError):
            live.payload("other", self.prompt)

    def test_no_control_or_changed_prompt(self):
        gate = self.gate()
        with patch.object(live, "verify", side_effect=AssertionError):
            for task, prompt, options in [
                ("dev/hidden", self.prompt, self.opts),
                (self.task, self.prompt + "x", self.opts),
                (self.task, self.prompt, self.opts | {"temperature": 0.4}),
            ]:
                with self.assertRaises(RuntimeError):
                    gate.complete(task, prompt, "", options, self.root / "proof.json", 1)

    def test_verified_route_scope_and_resume(self):
        route = {"offer_digest": "test", "model_id": live.MODEL.split("/", 1)[1], "zero_cost": True}

        def send(model, prompt, **kw):
            kw["before_send"]()
            self.assertEqual(model, live.MODEL)
            self.assertEqual(prompt, live.payload("challenger", self.prompt))
            self.assertEqual(kw["purpose"], "rewrite-dev")
            self.assertEqual(kw["temperature"], 0.9)
            proof = read_json(Path(os.environ["NOVEL_PROSE_VERIFIED_ROUTES"]))[model]
            self.assertEqual(proof["approved_payloads"], [live.providers.fingerprint(["", prompt])])
            write_json(
                kw["audit"],
                {
                    "model": route["model_id"],
                    "temperature": 0.9,
                    "finish_reason": "stop",
                    "purpose": "rewrite-dev",
                    "cost_status": "unknown",
                },
            )
            return "[P1] A cached sample."

        with (
            patch.object(live, "verify", return_value=route),
            patch.object(live.providers, "external_complete", side_effect=send) as writer,
        ):
            for _ in range(2):
                self.gate().complete(self.task, self.prompt, "", self.opts, self.root / "proof.json", 10)
            writer.assert_called_once()
        self.assertNotEqual(os.getenv("NVIDIA_API_KEY"), "test-secret")
        self.assertFalse(any(b"test-secret" in p.read_bytes() for p in self.root.glob("*.json")))

    def test_free_failure_and_nonzero_abort(self):
        with (
            patch.object(live, "verify", return_value={"zero_cost": False}),
            patch.object(live.providers, "external_complete") as writer,
        ):
            with self.assertRaises(RuntimeError):
                self.gate().complete(self.task, self.prompt, "", self.opts, self.root / "proof.json", 1)
            writer.assert_not_called()
        with self.assertRaises(live.providers.ChargeReported):
            live.providers.check_cost({"usage": {"cost": 0.1}}, nvidia=True)

    def test_judge_isolated_and_explicit_repairs(self):
        def fake(model, prompt, **kwargs):
            self.assertEqual(
                (model, kwargs["sources"], kwargs["edit"], kwargs["retry_quota"]),
                (live.story.JUDGE, {}, False, False),
            )
            write_json(
                kwargs["audit"],
                {"channel": "codex_cli", "model": model.split("/")[1], "answer": "{}", "returncode": 0},
            )
            return "{}"

        judge = live.ScreenJudge("base", self.ledger, self.root)
        with patch.object(live.candidate_isolation, "codex_isolated", side_effect=fake) as cli:
            for i in [1, 1, 2, 3]:
                judge.call("test", None, f"story-json-{i}")
            self.assertEqual(cli.call_count, 3)
            with self.assertRaises(ValueError):
                judge.call("other", None, "new-json-2")

    def test_offer_ignores_dynamic_page_but_requires_free_model(self):
        page = (b'id="build-prototype-heading">Prototype</h2><span class="x">'
                b'Start building with a free API endpoint.</span><span>Free Endpoint</span>'
                b'https://integrate.api.nvidia.com/v1 ' + live.MODEL.split("/", 1)[1].encode())
        proof = live.providers.lightning_offer
        self.assertEqual(proof(page), proof(page + b' nonce=varies'))
        for invalid in [page+b'-other', page+b' Paid API endpoint', page+b' $1 per token',
                        page.replace(b'Free Endpoint', b''), page.replace(b'/v1', b'/v10'),
                        page.replace(b'free API', b'trial API')]:
            with self.assertRaises(live.providers.RouteBlocked):
                proof(invalid)

    def test_preflight_retry_and_uncertain_delivery(self):
        from scripts.research_ledger import Pending

        def call(payload, send):
            return self.ledger.call("base", self.task, "rewrite", live.MODEL, live.SETTINGS,
                                    payload, 0, "writer", send, bool, preflight=True)

        def fail(dispatch):
            raise RuntimeError("blocked")

        with self.assertRaises(RuntimeError):
            call("same", fail)
        state = read_json(self.root / "reservations.json")
        self.assertFalse(state["attempts"])
        self.assertEqual(len(state["unsent"]), 1)
        with self.assertRaises(ValueError):
            call("changed", fail)
        with self.assertRaises(RuntimeError):
            call("same", lambda dispatch: (dispatch(), fail(dispatch)))
        with self.assertRaises(Pending):
            call("same", lambda dispatch: self.fail("duplicate"))

    def test_followup_changes_only_instruction(self):
        base = live.payload("base", self.prompt, live.FOLLOWUP)
        other = live.payload("challenger", self.prompt, live.FOLLOWUP)
        self.assertEqual(base, live.payload("challenger", self.prompt))
        self.assertEqual(other.replace(" " + live.PRESERVE, ""), base)
        self.assertEqual(other.count(live.PRESERVE), 1)
        with self.assertRaises(RuntimeError):
            live.payload("base", self.prompt, "unapproved")

    def test_uncertainty_is_not_credit_or_a_reduction(self):
        def arm(gate):
            verdict = {"gate": gate, "comparisons": {}, "quality_delta": None}
            if gate != "skipped":
                verdict["story_audit"] = {"gate": gate}
            return live.paired.score_rows([
                {"task": "dev/a", "quality_tier": "poor", "edit_ratio": .04,
                 "result": {"outcome": "rewrite", "llm_calls": 1, "diagnostics": {}},
                 "judge": verdict, "wqrm_shadow": {"status": "unavailable"}},
                {"quality_tier": "strong", "result": {"outcome": "local_abstention"}},
            ])

        a, b, c = map(arm, ["fidelity", "fidelity_uncertain", "skipped"])
        self.assertEqual(b["metrics"]["outcomes"], {"fidelity_uncertain": 1})
        self.assertEqual(c["metrics"]["outcomes"], {"skipped": 1})
        self.assertIsNone(b["metrics"]["quality"])
        self.assertEqual(b["metrics"]["useful"], 0)
        self.assertIsNone(b["rows"]["dev/a"]["win"])
        for right in [b, c]:
            result = live.paired.contrast({"base": a, "challenger": right}, {"prediction": "fidelity"})
            self.assertFalse(result["observed_reduction"])
        self.assertFalse(result["coverage_preserved"])
