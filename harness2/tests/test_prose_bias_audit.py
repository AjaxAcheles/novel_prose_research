"""Exercise the one-shot ledger with synthetic data only."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import research_bias_audit as audit


class AuditTests(unittest.TestCase):
    def test_invalid_schema_cannot_invoke_a_repair(self):
        with self.assertRaisesRegex(ValueError, "repairs forbidden"):
            audit.weighted("An empty road.", 0, "{}")
        self.assertRaises(ValueError, audit.blind, "AI-edited", 0)
        self.assertEqual(audit.blind("An empty road.", 0), audit.blind("An empty road.", 1))

    def test_budget_and_abort_thresholds(self):
        def reason(n):
            return audit.stop_reason({i:dict(state="ok" if i else "invalid") for i in range(n)})
        self.assertEqual(reason(9), "malformed rate")
        self.assertIsNone(reason(10))
        self.assertIsNone(reason(95))
        self.assertEqual(reason(96), "cap")
        for state in ("pending","quota","transport"):
            self.assertTrue(audit.stop_reason({1:dict(state=state)}))

    def test_no_retry_on_refusal(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(audit,"DEST",Path(tmp)), \
                patch.object(audit.candidate_isolation, "codex_isolated", side_effect=RuntimeError("quota")) as call:
            job = ("k","opaque",0,0,"passage","prompt")
            config = dict(requests={"k":"example"})
            self.assertTrue(audit.dispatch(job,config))
            self.assertRaises(ValueError,audit.dispatch,job,config)
            call.assert_called_once()
            self.assertIs(call.call_args.kwargs["retry_quota"],False)
            self.assertEqual(call.call_args.kwargs["sources"],{})
            self.assertEqual(json.loads((Path(tmp)/"ledger.json").read_text())["attempts"]["k"]["state"], "quota")

    def test_tie_band_and_missingness(self):
        rows = [dict(codex=.35,human_majority=True),dict(codex=-.5,human_majority=False),
                dict(human_majority=True)]
        r = audit.stats(rows)
        self.assertEqual((r["n"],r["agreement"],r["ai_preferred"],r["ties"]),(2,1,1,1))
