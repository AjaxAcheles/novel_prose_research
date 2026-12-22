"""Regression coverage for evidence-bearing semantic editing and local writer transport."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from harness2.benchmarks.novel_prose import workspace

workspace()
from sandbox.edit_policy import _QUOTE, _conflict, _quote_spans, select_edits, source_id
from scripts import local_rewriter
from scripts.candidate_isolation import _audit_alternatives, _verify_splices, execute_candidate


def edit(draft, source, replacement, **extra):
    start = draft.index(source)
    end = start + len(source)
    return dict(start=start, end=end, source_id=source_id(draft, start, end),
                text=replacement, weakness=.8, gain=.8, risk=.1, **extra)


def protocol(result):
    return {"text": result["rewritten_text"], "applied": result["applied"],
            "alternatives": result["alternatives"], "edit_stats": result["edit_stats"]}


class SemanticEditingTests(unittest.TestCase):
    def test_stray_quote_cannot_lock_later_paragraph(self):
        draft = '" she said, ending a broken quotation.\n\n' + "Narration. " * 190 + '\n\n"He answered."'
        self.assertLess(max(len(match.group()) for match in _QUOTE.finditer(draft)), 100)
        for left, right in _quote_spans(draft):
            self.assertLess(right - left, 100)
        self.assertTrue(_QUOTE.search("She'd heard it all before. 'Come along,' he said."))
        continued = '“It happened before.\n\n“I recall the morning.”'
        self.assertIn((0, len(continued)), _quote_spans(continued))

    def test_surface_clues_allow_contextual_reconstruction(self):
        for draft, rewrite, flag in [
            ("Marcus entered alone. Marcus watched the car.", "Marcus entered alone. He watched the car.", "story"),
            ("I could see the car.", "I saw the car.", "modality"),
            ("He didn't move.", "He stayed still.", "polarity"),
            ('“Wait,” she said softly.', '“Hang on,” she murmured.', "dialogue"),
        ]:
            with self.subTest(draft=draft):
                self.assertIsNone(_conflict(draft, rewrite))
                result = select_edits(draft, [edit(draft, draft, rewrite)])
                self.assertEqual(result["rewritten_text"], rewrite)
                self.assertIn(flag, result["applied"][0]["flags"])
                self.assertEqual(len(_verify_splices(draft, protocol(result), 1)), 1)

    def test_known_conflict_remains_blocked_and_alternative_retained(self):
        draft = "Mira waited silently at the door."
        result = select_edits(draft, [edit(draft, draft, "Jon waited silently at the door.", conflict="story")])
        self.assertEqual(result["rewritten_text"], draft)
        self.assertEqual(result["edit_stats"]["rejected"], {"story": 1})
        self.assertEqual(result["alternatives"][0]["text"], "Jon waited silently at the door.")

    def test_misalignment_overlap_and_whitespace_still_rejected(self):
        draft = "Rain hit the roof. She waited."
        wrong = edit(draft, "Rain hit the roof.", "Thunder shook the roof.") | {"source_id": "wrong"}
        identical = edit(draft, "She waited.", "She  waited.")
        first = edit(draft, "Rain hit the roof.", "Rain drummed overhead.")
        other = edit(draft, "Rain hit the roof.", "Rain hammered the roof.") | {"gain": .5}
        result = select_edits(draft, [wrong, identical, first, other])
        self.assertEqual(result["rewritten_text"], "Rain drummed overhead. She waited.")
        self.assertEqual(result["edit_stats"]["rejected"], {"alignment": 1, "cosmetic": 1, "overlap": 1})
        forged = protocol(result)
        forged["text"] = "An unrelated version"
        with self.assertRaisesRegex(ValueError, "reproduce"):
            _verify_splices(draft, forged, 1)

    def test_allow_merge_split_and_bounded_redundancy_removal(self):
        draft = "She waited at the station.\n\nShe was waiting. He arrived just as the train stopped."
        rewritten = "She waited at the station until he arrived, just as the train stopped."
        result = select_edits(draft, [edit(draft, draft, rewritten)])
        self.assertEqual(result["rewritten_text"], rewritten)
        self.assertEqual(len(_verify_splices(draft, protocol(result), 1)), 1)
        draft = "She waited at the station. She waited. He arrived just as the train stopped."
        result = select_edits(draft, [edit(draft, "She waited. ", "")])
        self.assertEqual(result["rewritten_text"], "She waited at the station. He arrived just as the train stopped.")

    def test_final_length_balances_reconstruction_and_compression(self):
        draft = "He went there. It was very very late."
        result = select_edits(draft, [
            edit(draft, "He went there.", "He walked all the way to that place."),
            edit(draft, "It was very very late.", "Late."),
        ])
        self.assertEqual(result["rewritten_text"], "He walked all the way to that place. Late.")
        self.assertEqual(len(_verify_splices(draft, protocol(result), 2)), 2)

    def test_candidate_ranking_does_not_hard_veto_an_isolated_alternative(self):
        draft = "Marcus saw the car."
        rewrite = "Marcus spotted the car."
        proposed = edit(draft, draft, rewrite) | {"gain": 0, "risk": .95}
        self.assertEqual(select_edits(draft, [proposed])["rewritten_text"], rewrite)
        self.assertEqual(select_edits(draft, [proposed], policy="legacy")["rewritten_text"], draft)

    def test_host_attribution_distinguishes_evidence_and_reported_origin(self):
        draft = "She waited for him to arrive. The rain hit the roof."
        accepted = edit(draft, "The rain hit the roof.", "Rain drummed on the roof.", origin="fallback")
        rejected = edit(draft, "The rain hit the roof.", "Rain fell onto the roof.", origin="writer")
        result = select_edits(draft, [accepted, rejected | {"gain": .4}])
        message = protocol(result)
        response = "[P1]Rain drummed on the roof.[/P1][P2]Rain fell onto the roof.[/P2]"
        record, _ = _audit_alternatives(draft, message, [response])
        self.assertEqual(len(record["alternatives"]), 2)
        a, b = record["alternatives"]
        self.assertEqual(a["status"], "accepted")
        self.assertEqual(a["reported_origin"], "fallback")
        self.assertEqual(a["provider_matches"], [1])
        self.assertEqual(b["status"], "rejected")
        self.assertEqual(b["provider_matches"], [1])
        self.assertEqual(b["reason"], "overlap")
        self.assertNotIn("Rain drummed", json.dumps(record))
        audit, _ = _audit_alternatives(draft, message, [response], diagnostic_text=True)
        self.assertEqual(audit["alternatives"][0]["replacement"], accepted["text"])
        message["alternatives"] = None
        missing, _ = _audit_alternatives(draft, message, [])
        self.assertFalse(missing["trace_available"])
        self.assertIsNone(missing["reported_count"])


class WriterTransportTests(unittest.TestCase):
    def test_model_digest_resolution_from_installed_tags(self):
        tags = {"models": [{"name": "first:tag", "digest": "9" * 64},
                           {"model": "second:tag", "digest": "sha256:" + "a" * 64}]}
        with patch.object(local_rewriter, "_request", return_value=tags) as api:
            self.assertEqual(local_rewriter.model_digests("ollama/first:tag,ollama/second:tag"),
                             {"ollama/first:tag": "9" * 64, "ollama/second:tag": "a" * 64})
            api.assert_called_once_with("/api/tags", timeout=10)

    def test_dynamic_budget_and_plain_whole_scene(self):
        with tempfile.TemporaryDirectory() as td, patch.object(local_rewriter, "_request") as request:
            request.return_value = {"message": {"content": "One paragraph.\n\nAnother paragraph."},
                                    "done_reason": "stop", "eval_count": 12}
            audit = Path(td) / "writer.json"
            rewritten = local_rewriter.complete("ollama/test", "Rewrite this scene. " + "word " * 1200,
                                                 audit=audit, num_predict=None, draft_words=1200,
                                                 target_words=1200, response_format="plain", seed=81)
            self.assertEqual(rewritten, "One paragraph.\n\nAnother paragraph.")
            payload = request.call_args.args[1]
            self.assertNotIn("format", payload)
            self.assertGreater(payload["options"]["num_predict"], 2000)
            self.assertEqual(payload["options"]["seed"], 81)
            self.assertIn(local_rewriter.PLAIN_END, payload["options"]["stop"])
            self.assertIn(local_rewriter.PLAIN_END, payload["messages"][-1]["content"])
            self.assertIn("approximately 1200 words", payload["messages"][-1]["content"])
            self.assertNotIn("Another paragraph", audit.read_text())
            self.assertEqual(json.loads(audit.read_text())["response_format"], "plain")

    def test_dynamic_budget_adds_headroom_within_context(self):
        context, output = local_rewriter.generation_limits("test", "word " * 300, "", target_words=200)
        self.assertEqual(context, 4096)
        self.assertGreater(output, 622)
        self.assertLessEqual(output + 756, context)

    def test_truncated_plain_prose_is_invalid_and_private_capture_opt_in(self):
        with tempfile.TemporaryDirectory() as td, patch.object(local_rewriter, "_request") as request:
            request.return_value = {"message": {"content": "An unfinished fragment"}, "done_reason": "length"}
            audit = Path(td) / "private.json"
            with self.assertRaisesRegex(ValueError, "truncated"):
                local_rewriter.complete("ollama/test", "Rewrite", audit=audit, capture_text=True)
            self.assertEqual(json.loads(audit.read_text())["raw_response"], "An unfinished fragment")
            self.assertEqual(json.loads(audit.read_text())["failure_kind"], "truncated_response")
            self.assertEqual(audit.stat().st_mode & 0o077, 0)
            with self.assertRaises(ValueError):
                local_rewriter.generation_limits("gemma4:test", "word " * 50_000, "", draft_words=1000)

    def test_context_preflight_records_error_before_provider_invocation(self):
        with tempfile.TemporaryDirectory() as td, patch.object(local_rewriter, "_request") as request:
            audit = Path(td) / "overflow.json"
            with self.assertRaises(local_rewriter.WriterTransportError) as error:
                local_rewriter.complete("ollama/gemma4:test", "word " * 10_000,
                                        audit=audit, response_format="plain",
                                        num_predict=None, target_words=1200)
            self.assertEqual(error.exception.kind, "context_overflow")
            self.assertFalse(error.exception.provider_invoked)
            request.assert_not_called()
            record = json.loads(audit.read_text())
            self.assertEqual(record["failure_kind"], "context_overflow")
            self.assertFalse(record["provider_invoked"])

    def test_terminal_marker_is_removed_and_not_retained_in_splice(self):
        with tempfile.TemporaryDirectory() as td, patch.object(local_rewriter, "_request") as request:
            request.return_value = {"message": {"content": "Complete scene.\n" + local_rewriter.PLAIN_END},
                                    "done_reason": "stop"}
            result = local_rewriter.complete("ollama/test", "Rewrite", audit=Path(td) / "audit",
                                             response_format="plain")
            self.assertEqual(result, "Complete scene.")

    def test_complete_multi_paragraph_tagged_output_and_digest(self):
        with tempfile.TemporaryDirectory() as td, patch.object(local_rewriter, "_request") as request:
            response = '{"P1":"A new beat.\\n\\nAnother paragraph."}'
            request.return_value = {"message": {"content": response}, "done_reason": "stop"}
            audit = Path(td) / "trace.json"
            text = local_rewriter.complete("ollama/test", "[P1]A passage[/P1]", audit=audit,
                                            response_format="structured", num_predict=None, draft_words=1200)
            self.assertEqual(text, "[P1]A new beat.\n\nAnother paragraph.[/P1]")
            record = json.loads(audit.read_text())
            self.assertEqual(record["valid_blocks"], 1)
            self.assertIn("response_sha256", record)
            self.assertIn("parsed_sha256", record)
            self.assertNotIn("A new beat", audit.read_text())

    def test_host_protocol_tracks_writer_and_fallback_keeps_raw_only_in_pilot(self):
        # This fixture simulates the worker protocol using authorized synthetic
        # text. It does not replace the separate namespace isolation tests.
        draft = "She waited at the door. Rain hit the roof."
        replacement = "She waited by the door. Rain drummed overhead."
        rejected = "She waited near the threshold. Rain struck the roof."
        edit_record = edit(draft, draft, replacement, origin="fallback")
        candidate_result = select_edits(draft, [edit_record, edit(draft, draft, rejected) | {"gain": .4}])
        message = protocol(candidate_result) | {"op": "result"}
        with tempfile.TemporaryDirectory() as td:
            script = Path(td) / "protocol.py"
            script.write_text(
                "import sys,json\n"
                "request=json.loads(sys.stdin.readline())\n"
                "print(json.dumps({'op':'model','prompt':'Rewrite','system':'Keep story', "
                "'response_format':'plain','target_words':10}),flush=True)\n"
                "reply=json.loads(sys.stdin.readline())\n"
                "assert reply['calls']==1\n"
                f"print(json.dumps({message!r}),flush=True)\n"
            )
            with patch("scripts.candidate_isolation._worker_command", return_value=[sys.executable, str(script)]):
                def complete(prompt, system, calls, **options):
                    self.assertEqual((prompt, system, calls), ("Rewrite", "Keep story", 1))
                    self.assertEqual(options, {"response_format": "plain", "target_words": 10})
                    return replacement
                result = execute_candidate(Path(td), {"ai_draft": draft}, budget=1, complete=complete,
                                           verify_splices=True)
                trace = result["attribution"]
                self.assertEqual(result["rewritten_text"], replacement, result["runtime_error"])
                self.assertEqual(trace["calls"][0]["status"], "returned")
                self.assertTrue(result["local_cpu_measured"])
                self.assertGreaterEqual(result["local_cpu_seconds"], 0)
                self.assertNotIn("response", trace["calls"][0])
                self.assertEqual(trace["alternatives"][0]["reported_origin"], "fallback")
                self.assertEqual(trace["alternatives"][0]["provider_matches"], [1])
                self.assertNotIn("replacement", trace["alternatives"][1])
                pilot = execute_candidate(Path(td), {"ai_draft": draft}, budget=1, complete=complete,
                                          verify_splices=True, diagnostic_text=True)
                self.assertEqual(pilot["attribution"]["calls"][0]["response"], replacement)
                self.assertEqual(pilot["attribution"]["alternatives"][1]["replacement"], rejected)


if __name__ == "__main__":
    unittest.main()
