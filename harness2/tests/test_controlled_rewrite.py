"""Regression checks for the bounded provider comparison and staged accounting."""
import json
import os
import tempfile
from pathlib import Path
from unittest import TestCase, mock

from harness2.benchmarks.novel_prose import workspace
workspace()
from scripts import research_schedule, writer_providers, verified_packages
from scripts.prose_reward import cohort_reward, RUBRIC_VERSION
from sandbox.rewrite_tools import beat_span, boundary_context


class ControlledRewriteTests(TestCase):
    def test_provider_temperature_survives_dispatch_and_audit(self):
        model = "nvidia/nvidia/nemotron-3.5-lightning-30b-a3b"
        route = {"model_id":model.split("/", 1)[1], "key_env":"MOCK_WRITER_KEY",
                 "endpoint":"https://example.invalid/story"}
        with tempfile.TemporaryDirectory() as directory, \
             mock.patch.dict(os.environ, {"MOCK_WRITER_KEY":"synthetic"}), \
             mock.patch.object(writer_providers, "route_for", return_value=route), \
             mock.patch.object(writer_providers, "build_opener") as opener:
            response = opener.return_value.open.return_value.__enter__.return_value
            response.headers = {"Content-Type":"text/event-stream"}
            response.__iter__.return_value = [b"data: " + json.dumps({
                "model":route["model_id"], "choices":[{"delta":{"content":"Story."}, "finish_reason":"stop"}]
            }).encode()]
            audit = Path(directory) / "audit.json"
            for kwargs, expected in (({"temperature":.9}, .9), ({"temperature":0}, 0), ({}, .4)):
                writer_providers.complete(model, "Draft", target_words=12, audit=audit, **kwargs)
                body = json.loads(opener.return_value.open.call_args.args[0].data)
                self.assertEqual(body["temperature"], expected)
                self.assertEqual(json.loads(audit.read_text())["temperature"], expected)
            for invalid in (True, "0.9", float("nan"), -1, 1.6):
                with self.assertRaisesRegex(ValueError, "Invalid writer temperature"):
                    writer_providers.complete(model, "Draft", temperature=invalid)
            self.assertEqual(opener.return_value.open.call_count, 3)

    def test_external_route_fails_closed(self):
        with mock.patch.dict(os.environ, {"NOVEL_PROSE_VERIFIED_ROUTES": ""}):
            with self.assertRaises(writer_providers.RouteBlocked):
                writer_providers.route_for("nvidia/example", "pilot", "hash")

    def test_training_terms_and_payload_are_checked(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "routes.json"
            route = dict(zero_cost=True, no_training=False, retention_verified=True,
                         terms="terms", retention="none", upstream="provider", revision="v1",
                         verified_at="2026-12-22", expires_at="2099-01-01T00:00:00+00:00",
                         purposes=["pilot"], approved_payloads=["allowed"],
                         endpoint="https://integrate.api.nvidia.com/v1/chat/completions")
            with mock.patch.dict(os.environ, {"NOVEL_PROSE_VERIFIED_ROUTES": str(path)}):
                path.write_text(json.dumps({"nvidia/example": route}))
                with self.assertRaises(writer_providers.RouteBlocked):
                    writer_providers.route_for("nvidia/example", "pilot", "allowed")
                route["no_training"] = True
                path.write_text(json.dumps({"nvidia/example": route}))
                with self.assertRaises(writer_providers.RouteBlocked):
                    writer_providers.route_for("nvidia/example", "pilot", "other")
                self.assertEqual(writer_providers.route_for("nvidia/example", "pilot", "allowed"), route)
                with self.assertRaises(writer_providers.RouteBlocked):
                    writer_providers.activation("nvidia/example")

    def test_skipped_control_cannot_supply_transfer(self):
        state = {}
        slots = research_schedule.reserve(state, 1)
        rows = [{"task": "dev/weak", "quality_tier": "poor",
                 "judge": {"gate": "passed", "quality_delta": -.1,
                           "comparisons": {"draft": {"delta": -.1}}, "rubric": RUBRIC_VERSION},
                 "result": {"llm_calls": 1}},
                {"task": "dev/control", "quality_tier": "strong",
                 "judge": {"gate": "skipped", "quality_delta": None, "rubric": RUBRIC_VERSION},
                 "result": {"llm_calls": 0}}]
        reward = cohort_reward(rows)
        self.assertEqual(reward["quality_by_tier"], {"poor": -.1})
        self.assertFalse(reward["quality_eligible"])
        research_schedule.record(state, slots, [{"stage": "mini-dev", "rows": rows,
                                  "metrics": {"diversity_passed": True}}], verified=True)
        record = state["research_schedule"]["completed"][0]
        self.assertFalse(record["safe"])
        self.assertEqual(len(record["scores"]), 1)
        self.assertIsNone(record["outcomes"][1]["quality_delta"])

    def test_beat_context_uses_in_scene_neighbors(self):
        draft = "First paragraph.\n\n" + ("middle " * 120) + "\n\nLast paragraph."
        start, end = beat_span(draft)
        before, after = boundary_context(draft, start, end, "External before", "External after")
        self.assertIn("First paragraph.", before)
        self.assertIn("External after", after)


    def test_verified_optional_package_is_opt_in(self):
        import hashlib
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            candidate = root / "candidate"
            (candidate / "artifacts").mkdir(parents=True)
            package = root / "parser"
            package.mkdir()
            data = b"fixture"
            (package / "fixture.txt").write_bytes(data)
            manifest = root / "catalog.json"
            manifest.write_text(json.dumps({"parser": {"version": "1", "license": "MIT",
                "files": {"fixture.txt": hashlib.sha256(data).hexdigest()}}}))
            with mock.patch.dict(os.environ, {"NOVEL_PROSE_VERIFIED_PACKAGES": str(manifest)}):
                verified_packages.stage_optional_packages(candidate)
                self.assertFalse((candidate / "artifacts/vendor").exists())
                (candidate / "artifacts/dependencies.json").write_text('["parser"]')
                verified_packages.stage_optional_packages(candidate)
                self.assertEqual((candidate / "artifacts/vendor/fixture.txt").read_bytes(), data)
                (package / "fixture.txt").write_bytes(b"changed")
                with self.assertRaises(ValueError):
                    verified_packages.stage_optional_packages(candidate)
