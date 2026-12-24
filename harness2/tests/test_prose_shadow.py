from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch, Mock

from scripts import wqrm_shadow as shadow


class ShadowTests(TestCase):
    def test_missing_environment_never_modifies_result_or_judge(self):
        with TemporaryDirectory() as tmp, patch.object(shadow, "SHADOW", shadow.Shadow(Path(tmp) / "missing")):
            result = {"rewritten_text": "After."}
            for gate in ("passed", "skipped", "constraints", "diversity"):
                row = {"result": result.copy(), "judge": {"gate": gate}}
                shadow.observe(row, {"ai_draft": "Before.", "human_control": True}, result)
                self.assertEqual(row["result"], result)
                self.assertEqual(row["judge"], {"gate": gate})
                self.assertEqual(row["wqrm_shadow"]["status"], "unavailable")
                self.assertEqual(row["support_wqrm_shadow"]["status"], "unavailable")

    def test_load_failure_stays_disabled(self):
        worker = shadow.Shadow()
        with patch.object(shadow.select, "select", return_value=([1], [], [])):
            worker.process = Mock()
            worker.process.stdout.readline.return_value = '{"error":"load_FileNotFoundError"}'
            first = worker.score("A", "B")
            self.assertEqual(first["reason"], "load_FileNotFoundError")
            self.assertEqual(worker.score("C", "D"), first)
            self.assertIsNone(worker.process)
