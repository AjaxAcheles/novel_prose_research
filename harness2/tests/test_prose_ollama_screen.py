"""Synthetic transport and contract checks, with no inference or shared state."""

import json
import time
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts import local_rewriter as client, research_ollama as route, research_v3 as v3
from scripts.prose_common import read_json, write_json
from scripts.research_transport import Pause, Transport
from scripts.provisional_seed.revision import VERSION

TAG = "qwen3.5:9b"
MODEL = "ollama/" + TAG
PIN = {"version": route.VERSION, "tag": TAG, "digest": "7" * 64}
PROMPT = VERSION + "\nExample."
OK = dict(
    model=TAG, done=True, done_reason="stop", message={"role": "assistant", "content": "Rain fell."}
)


def cfg():
    return dict(
        version=v3.VERSION,
        campaign="rd-lamp-local-fixture",
        writers=[MODEL],
        offline=False,
        daily=10,
        caps=dict(writer=10, judge=60, research=2),
        ollama=PIN,
    )


class LocalScreen(unittest.TestCase):
    def test_loopback_and_tags(self):
        for url in ("https://example.invalid", "http://127.0.0.1:80", "http://localhost:11434"):
            with (
                patch.object(client, "OLLAMA_URL", url),
                self.assertRaises(client.WriterRequestError),
            ):
                client._request("/api/tags", timeout=1)
        with self.assertRaises(client.WriterRequestError):
            client._request("//example.invalid", timeout=1)
        with self.assertRaises(client.WriterRequestError):
            client._NoRedirect().redirect_request(
                None, None, 302, None, None, "https://example.invalid"
            )
        for tag in ("model:cloud", "http://127.0.0.1:11434", "qwen3.5:9b,other", "../../file"):
            with self.assertRaises(ValueError):
                route.contract(tag)

    def test_shared_external_cap_and_distinct_local_cap(self):
        with TemporaryDirectory() as d, patch.object(v3.evidence, "CAMPAIGNS", Path(d)):
            day = datetime.now(timezone.utc).date().isoformat() + ".json"
            external = Path(d) / "_daily" / day
            write_json(external, dict(limit=10, ids=list(range(10))))
            before = external.read_bytes()
            for name in ("nvidia/mock", "cline/mock:free"):
                ext = cfg() | dict(writers=[name])
                del ext["ollama"]
                with patch.dict("os.environ", {}, clear=True):
                    bus = Transport(Path(d) / "external", ext, time.time() + 60)
                with self.assertRaisesRegex(Pause, "daily"):
                    bus.reserve_day("next")
            local = Transport(Path(d) / "local", cfg(), time.time() + 60)
            for i in range(10):
                local.reserve_day(str(i))
            with self.assertRaisesRegex(Pause, "daily"):
                local.reserve_day("extra")
            self.assertEqual(len(read_json(Path(d) / "_daily_local" / day)["ids"]), 10)
            self.assertEqual(external.read_bytes(), before)

    def test_pinned_dispatch_and_cache(self):
        with (
            TemporaryDirectory() as d,
            patch.object(v3.evidence, "CAMPAIGNS", Path(d)),
            patch.object(route, "contract", return_value=PIN),
            patch.object(client, "_request") as send,
        ):
            root = Path(d) / "run"
            bus = Transport(root, cfg(), time.time() + 90)
            bus.round = 1

            def reply(url, payload=None, timeout=None):
                if url == "/api/tags":
                    return {"models": [dict(name=TAG, digest=PIN["digest"])]}
                self.assertEqual(url, "/api/chat")
                self.assertIs(payload["think"], False)
                self.assertEqual(payload["options"]["temperature"], 0.9)
                self.assertEqual(payload["messages"][0]["content"], PROMPT)
                self.assertTrue(0 < timeout <= 90)
                ledger = read_json(root / "attempts/reservations.json")
                self.assertEqual(list(ledger["attempts"].values())[0]["status"], "pending")
                self.assertTrue(list((Path(d) / "_daily_local").glob("*.json")))
                return OK

            send.side_effect = reply
            for _ in range(2):
                self.assertEqual(
                    bus.write(
                        "dev/fixture", dict(calls=1, writer=MODEL, temperature=0.9), PROMPT, 12, 0
                    ),
                    "Rain fell.",
                )
            self.assertEqual(send.call_count, 2)
            self.assertEqual(bus.usage(), {"writer": 1})
            self.assertFalse((Path(d) / "_daily").exists())
            self.assertEqual(bus.dispatch_counts()["verified_dispatches"], 1)

    def test_reject_mismatch_truncation_invalid_timeout(self):
        for bad, reason in [
            (OK | dict(model="private"), "model_mismatch"),
            (OK | dict(done_reason="length"), "truncated_response"),
            (OK | dict(message=[]), "invalid_message"),
            (OK | dict(message={"thinking": "private"}), "unexpected_reasoning"),
            (None, "provider_error"),
        ]:
            with (
                TemporaryDirectory() as d,
                patch.object(
                    client,
                    "_request",
                    return_value=bad,
                    side_effect=None
                    if bad
                    else client.WriterRequestError("timeout", "Local Ollama timeout"),
                ),
            ):
                path = Path(d) / "proof.json"
                with self.assertRaises(client.WriterTransportError):
                    client.complete(MODEL, PROMPT, audit=path, before_send=lambda: None)
                self.assertEqual(read_json(path)["failure_kind"], reason)
                self.assertNotIn("private", path.read_text())
        with (
            patch.object(route, "contract", return_value=PIN),
            patch.object(client, "model_digests", return_value={MODEL: "x"}),
        ):
            with self.assertRaises(ValueError):
                route.verify(PIN)

    def test_dry_run_no_dispatch(self):
        from harness2.cli.run_sweep import main

        args = (
            "--bench novel_prose --substrate cx --mode parallel --split dev --workers 1 "
            "--rewrite-research --continuous --rd-v2 --rounds 1 --screen-size 2 "
            "--first-lever portfolio --edit-source lamp --campaign-id rd-lamp-local-fixture "
            "--max-writer-calls 10 --max-judge-calls 60 --max-proposer-calls 2 --wall-seconds 7200 "
            "--local-daily-writer-calls 10 --local-ollama-model qwen3.5:9b --dry-run"
        ).split()
        with (
            patch.object(client, "_request", side_effect=AssertionError),
            patch.object(route, "contract", return_value=PIN),
            patch.object(v3.cpu, "verify_model"),
            redirect_stdout(StringIO()) as out,
        ):
            self.assertEqual(main(args), 0)
            r = json.loads(out.getvalue())
            self.assertEqual((r["available"], r["registered"], r["remaining"]), (38, 29, 0))
            self.assertEqual(r["config"]["ollama"], PIN)
            self.assertEqual(len(r["branches"]), 6)
            self.assertEqual(r["config"]["writers"], [MODEL])
            self.assertEqual(main(args + ["--free-writer", "nvidia/mock"]), 1)
            self.assertEqual(main(args + ["--daily-writer-calls", "10"]), 1)
