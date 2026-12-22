# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0

import io
import json
import subprocess
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from harness2 import config
from harness2.core.proposer import Proposer, ProposerError
from harness2.core.spec import resolve_channel_model
from harness2.native_cli import quota_delay, run_codex_rollout, with_quota_retry
from harness2.substrate.codex import CodexSubstrate


def result(*events, rc=0, stderr=""):
    return subprocess.CompletedProcess([], rc, "\n".join(map(json.dumps, events)), stderr)


class NativeChannelTests(unittest.TestCase):
    def test_configured_channel_routes_and_uses_allowlisted_credentials(self):
        host = {
            "HOME": "/home/cli-user", "PATH": "/bin", "XDG_CONFIG_HOME": "/config",
            "XDG_DATA_HOME": "/data", "XDG_RUNTIME_DIR": "/run/user/1",
            "DBUS_SESSION_BUS_ADDRESS": "unix:path=/run/user/1/bus",
        }
        secrets = {
            "OPENAI_API_KEY": "secret", "OPENAI_BASE_URL": "https://proxy.invalid",
            "GOOGLE_APPLICATION_CREDENTIALS": "/adc", "SOME_OTHER_TOKEN": "secret",
            "CODEX_HOME": "/custom-codex-home", "HTTPS_PROXY": "https://proxy.invalid",
        }
        cases = (
            ("agy_cli", "test-model", result({"status": "SUCCESS", "response": " OK\n"})),
            ("codex_cli", "default", result(
                {"type": "item.completed", "item": {"type": "agent_message", "text": "early"}},
                {"type": "item.completed", "item": {"type": "agent_message", "text": "OK"}},
                {"type": "turn.completed"},
            )),
        )
        for channel, model, reply in cases:
            with (
                self.subTest(channel=channel),
                patch.object(config, "IMPROVER_MODEL", f"{channel}/{model}"),
                patch.object(config, "SOLVER_MODEL_OC", ""),
                patch.object(config, "CODEX_USE_SUBSCRIPTION", True),
                patch.object(config, "VERTEX_PROJECT", ""),
                patch.dict("os.environ", host | secrets, clear=True),
                patch("harness2.core.proposer.subprocess.run", return_value=reply) as run,
            ):
                config.validate_models(substrate="cx")
                spec = resolve_channel_model(None, None)
                self.assertEqual((spec.kind, spec.model), (channel, model))
                self.assertEqual(Proposer(spec).call("Say OK", None, "native").text, "OK")
                argv = run.call_args.args[0]
                self.assertEqual(run.call_args.kwargs["env"], host)
                self.assertTrue(run.call_args.kwargs["cwd"].name.startswith("harness2-prop-"))
                if channel == "agy_cli":
                    self.assertEqual(argv[0], "agy")
                    self.assertEqual(argv[-2:], ["-p", "Say OK"])
                    self.assertIn("--sandbox", argv)
                    self.assertIn("--dangerously-skip-permissions", argv)
                    self.assertEqual(argv[argv.index("--model") + 1], model)
                else:
                    self.assertEqual(argv[:2], ["codex", "exec"])
                    self.assertIn("--ignore-user-config", argv)
                    self.assertNotIn("--model", argv)
                    self.assertEqual(run.call_args.kwargs["input"], "Say OK")

    def test_native_error_discards_partial_output(self):
        events = result(
            {"type": "item.completed", "item": {"type": "agent_message", "text": "partial"}},
            {"type": "turn.failed", "error": {"message": "Not logged in"}},
        )
        with patch("harness2.core.proposer.subprocess.run", return_value=events):
            proposer = Proposer(resolve_channel_model("codex_cli", "default"), attempts=1)
            with self.assertRaisesRegex(ProposerError, "Not logged in"):
                proposer.call("Say OK", None, "native")

    def test_codex_executor_preflight_uses_path_and_host_home(self):
        cx = CodexSubstrate()
        host = {"HOME": "/home/cli-user", "PATH": "/bin", "CODEX_HOME": "/custom"}
        with (
            patch.object(config, "CODEX_USE_SUBSCRIPTION", True),
            patch.dict("os.environ", host, clear=True),
            patch("harness2.substrate.codex.shutil.which", return_value="/bin/codex"),
        ):
            cx.preflight()
            argv = cx.exec_argv("Say OK", Path("/workspace"), "default")
            self.assertEqual(argv[:2], ["/bin/codex", "exec"])
            self.assertIn('forced_login_method="chatgpt"', argv)
            self.assertNotIn("--model", argv)
            self.assertEqual(cx.exec_env(host, codex_home=Path("/unused")), config.scrub_env(native_cli=True))


class QuotaTests(unittest.TestCase):
    def test_reset_formats_and_unrelated_errors(self):
        now = datetime(2026, 12, 12, 14, 0, tzinfo=timezone.utc)
        cases = (
            ("usage limit reached. try again at 2:05 PM", 302),
            ("5-hour quota exceeded; resets at 2026-12-12T14:05:00Z", 302),
            (f'rate_limit_exceeded, "reset_at": {int(now.timestamp()) + 300}', 302),
            ("HTTP 429: retry-after: 90 seconds", 92),
            ("Quota exhausted. Resets in 2h 5m 30s", 7532),
            ("RESOURCE_EXHAUSTED: quota exceeded", 60),
            ("Authentication failed", None),
        )
        for message, expected in cases:
            with self.subTest(message=message):
                self.assertEqual(quota_delay(message, now=now, fallback=60), expected)

    def test_retries_stdout_and_stderr_with_backoff(self):
        denied = result({"status": "ERROR", "response": "5-hour quota exhausted"})
        rate_limit = result(rc=1, stderr="HTTP 429 Too Many Requests")
        ok = result({"status": "SUCCESS", "response": "A note about usage limits"})
        replies = iter((denied, rate_limit, ok))
        with patch("harness2.native_cli.time.sleep") as sleep:
            self.assertIs(with_quota_retry(lambda: next(replies), cli="agy"), ok)
        self.assertEqual([call.args for call in sleep.call_args_list], [(60,), (120,)])

    def test_rollout_retry_restores_workspace(self):
        with tempfile.TemporaryDirectory() as directory:
            ws = Path(directory)
            work = ws / "output.txt"
            work.write_text("original")

            def run(*_args, **_kwargs):
                self.assertEqual(work.read_text(), "original")
                work.write_text("edited")
                return next(replies)

            replies = iter((result(rc=1, stderr="usage limit reached"), result({"type": "turn.completed"})))
            out, err = io.StringIO(), io.StringIO()
            with (
                patch("harness2.native_cli.subprocess.run", side_effect=run),
                patch("harness2.native_cli.time.sleep"),
            ):
                rc = run_codex_rollout(["codex"], cwd=ws, env={}, timeout=1, stdout=out, stderr=err)
            self.assertEqual(rc, 0)
            self.assertEqual(work.read_text(), "edited")
            self.assertIn("turn.completed", out.getvalue())
