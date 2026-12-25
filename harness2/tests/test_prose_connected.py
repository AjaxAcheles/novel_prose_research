import tempfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from scripts import connected_passage_trial as b1
from scripts import connected_passage as craft


def draft():
    return "\n\n".join(f"The clock struck {i} times. " + "Rain beat against the windows. " * 12
                       for i in range(5)).strip().replace(" \n", "\n")


class ConnectedScreenTests(TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.draft = draft()
        self.span, self.prompt, self.n = b1.request(self.draft, "syntax")
        self.source = self.draft[slice(*self.span)]
        self.key = b1.providers.fingerprint(["", self.prompt])
        self.entry = ("dev/a", "syntax", self.prompt, self.n, self.span)
        self.args = ("dev/a", "syntax", self.prompt, "", 1)
        self.opts = dict(temperature=.9, target_words=self.n, response_format="plain",
                         source_span=list(self.span))

    def test_matched_multiline(self):
        span, other, n = b1.request(self.draft, "viewpoint")
        self.assertEqual((span,n), (self.span,self.n))
        self.assertNotEqual(self.prompt, other)
        self.assertIn("\n\n", self.source)
        self.assertTrue(150 <= n <= 250)
        self.assertEqual(craft.unpack(other[other.index("[P1]"):]), self.source)
        for bad in ("[P1]A", "[P1]A[/P1] B", "[P1]A[/P1][P1]B[/P1]", "[P2]A[/P2]"):
            self.assertIsNone(craft.unpack(bad))

    def test_exclude_quotes_and_identity_veto(self):
        with self.assertRaises(ValueError):
            b1.request(self.draft.replace("Rain", "“Rain”"), "syntax")
        with self.assertRaises(ValueError):
            b1.request(self.draft.replace("Rain", "He’d"), "syntax")

    def test_writer_allowlist_and_resume(self):
        def writer():
            return b1.Writer(self.root, {self.key:self.entry}, True)
        proof = dict(zero_cost=True, model_id=b1.MODEL.split("/",1)[1])
        with patch.dict(b1.os.environ, NVIDIA_API_KEY="fixture"), \
                patch.object(b1,"verify",return_value=proof), \
                patch.object(b1.providers,"route_for"), \
                patch.object(b1.providers,"external_complete",return_value="reply") as api:
            for wrong in (("test/a", *self.args[1:]), ("dev/control", *self.args[1:]),
                          ("dev/a","viewpoint", *self.args[2:])):
                with self.assertRaises(RuntimeError):
                    writer().complete(*wrong,**self.opts)
            with self.assertRaises(RuntimeError):
                writer().complete(*self.args,**dict(self.opts,temperature=.4))
            api.assert_not_called()
            for _ in range(2):
                self.assertEqual(writer().complete(*self.args,**self.opts), "reply")
            api.assert_called_once()
            self.assertEqual(api.call_args.kwargs["purpose"],"phase3-dev")

    def test_pending_budget_and_drift(self):
        b1.freeze(self.root/"1.json",{"signature":{}})
        with self.assertRaises(RuntimeError):
            b1.reserve(self.root,"1",{})
        with self.assertRaises(RuntimeError):
            b1.freeze(self.root/"1.json",{})
        for i in range(2,11):
            b1.freeze(self.root/f"{i}.json",{})
        with self.assertRaises(RuntimeError):
            b1.reserve(self.root,"11",{})

    def test_veto_replay(self):
        for before,after,cause in [
            ("Rain had fallen.", "Rain fell.", "length"),
            ("Mara walked with Ben.", "Mara walked with John.", "added_capitalized_token"),
            ("They took 3 lamps.", "They took 4 lamps.", "digits"),
            ("They took two lamps.", "They took three lamps.", "quantities"),
            ("They might walk.", "They will walk.", "lost_qualifier"),
            ("They might not walk.", "They might well walk.", "roles"),
            ("Rain fell softly.", "Rain fell steadily.", None)]:
            self.assertEqual(b1.veto(before,after),cause)

    def test_raw_and_retained_separation(self):
        result = {"rewritten_text":self.draft}
        row = b1.measure(self.draft,"syntax",result,"[P1]The rain stopped.[/P1]",
                         lambda x,y: {"status":"ok","delta":float(x!=y)})
        self.assertEqual(row["reason"], "length")
        stats = b1.aggregate([row])
        self.assertGreater(stats["raw"]["passage_edit"],stats["raw"]["scene_edit"])
        self.assertEqual(stats["retained"]["scene_edit"],0)
        self.assertEqual(stats["raw"]["scene_delta"],1)
        self.assertEqual(stats["retained"]["scene_delta"],0)

    def test_incomplete_protocol_stays_diagnostic(self):
        from scripts.connected_passage_report import diagnostic_text, capital_mismatch
        answer = "[P1]Rain fell.\n\nThen it stopped."
        self.assertIsNone(craft.unpack(answer))
        self.assertEqual(diagnostic_text(answer), ("missing_close", answer[4:]))
        self.assertEqual(diagnostic_text(answer + "[P1]Again."), ("unparsed", None))
        self.assertEqual(diagnostic_text("Here is a rewrite."), ("unparsed", None))
        self.assertEqual(capital_mismatch("Rain fell. Then it stopped.", "Rain fell. Next it stopped."),
                         {"unmatched": 1, "sentence_initial": 1})
