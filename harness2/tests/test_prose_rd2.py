"""rd-v2 host guardrails. No provider requests or real manuscript inputs."""

import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from scripts import research_systems as systems, writer_providers as providers, wqrm_shadow
from scripts.research_editor import BASE, EditorError


class HostLimits(unittest.TestCase):
    def test_ranker_deadline_includes_both_scores(self):
        bus = SimpleNamespace(write=lambda *args: "The bell fell.")
        recipe = BASE | dict(paradigm="whole_passage", calls=2, program="", recovery="best-of-two")
        start = time.monotonic()
        with patch.object(
            wqrm_shadow.SHADOW, "score", return_value={"status": "ok", "delta": 0}
        ) as score:
            systems.execute(bus, "task", dict(ai_draft="The old bell fell."), recipe)
        self.assertEqual(score.call_count, 2)
        a, b = [c.kwargs["deadline"] for c in score.call_args_list]
        self.assertEqual(a, b)
        self.assertLess(a - start, 59)

    def test_incomplete_ranking_never_uses_partial_evidence(self):
        recipe = BASE | dict(paradigm="whole_passage", calls=2, program="", recovery="best-of-two")
        with (
            patch.object(wqrm_shadow.SHADOW, "score", return_value={"status": "unavailable"}),
            self.assertRaises(EditorError) as raised,
        ):
            systems.execute(
                SimpleNamespace(write=lambda *a: "The bell fell."),
                "task",
                dict(ai_draft="The old bell fell."),
                recipe,
            )
        self.assertEqual(raised.exception.calls, 2)

    def test_expired_rank_does_not_start_or_poison_observer(self):
        shadow = wqrm_shadow.Shadow()
        with patch.object(shadow, "start") as start:
            r = shadow.score("text", "other text", deadline=time.monotonic() - 1)
            self.assertEqual(r["status"], "unavailable")
            start.assert_not_called()
            self.assertIsNone(shadow.disabled)

    def test_identity_mismatch_is_rejected_and_sanitized(self):
        route = dict(model_id="mock", endpoint="https://invalid.invalid", key_env="TEST_FIXTURE")
        for stream in (True, False):
            for actual in ("nvidia/nemotron-3.5-test-2b", "secret value", "nvidia/nvapi-secret"):
                data = {"model": actual, "choices": [{}]}
                response = MagicMock()
                response.headers = {
                    "Content-Type": "text/event-stream" if stream else "application/json"
                }
                response.__iter__.return_value = [b"data: " + json.dumps(data).encode()]
                response.read.return_value = json.dumps(data)
                with (
                    tempfile.TemporaryDirectory() as d,
                    patch.object(providers, "route_for", return_value=route),
                    patch.dict(os.environ, TEST_FIXTURE="synthetic"),
                    patch.object(providers, "build_opener") as op,
                ):
                    op.return_value.open.return_value.__enter__.return_value = response
                    path = Path(d) / "error.json"
                    with self.assertRaisesRegex(providers.RouteBlocked, "model changed"):
                        providers.external_complete(
                            "nvidia/mock", "fiction", purpose="pilot", target_words=4, audit=path
                        )
                    saved = json.loads(path.read_text())
                    self.assertEqual(
                        saved["returned_model"], actual if "nemotron" in actual else None
                    )
                    self.assertNotIn("secret", path.read_text())
                    self.assertNotIn("choices", saved)

    def test_cold_pipe_send_and_receive_are_bounded(self):
        import subprocess
        import sys

        for size in (1, 100000):
            shadow = wqrm_shadow.Shadow()
            shadow.process = subprocess.Popen(
                [sys.executable, "-c", "import time;time.sleep(10)"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
            )
            try:
                start = time.monotonic()
                outcome = shadow.score("a" * size, "b", deadline=start + 0.1)
                self.assertLess(time.monotonic() - start, 2)
                self.assertEqual(outcome["reason"], "deadline")
                self.assertIsNone(shadow.process)
                self.assertIsNone(shadow.disabled)
            finally:
                shadow.close()


class SealedConfiguration(unittest.TestCase):
    def test_no_env_file_access_on_isolated_import(self):
        import subprocess
        import sys

        # The audit hook must be installed before importing Harness².
        code = """
import sys, os
def guard(event, args):
    if event == 'open' and os.path.basename(str(args[0])) == '.env':
        raise AssertionError('dotenv attempted')
sys.addaudithook(guard)
import harness2.config
"""
        for flag in ("HARNESS2_NO_DOTENV", "--rewrite-research"):
            env = dict(os.environ, HARNESS2_NO_DOTENV="1" if flag == "HARNESS2_NO_DOTENV" else "")
            subprocess.run([sys.executable, "-B", "-c", code, flag], env=env, check=True)
