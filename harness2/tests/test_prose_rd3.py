"""Regression cases for the supervised local research path. No inference clients."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from scripts import research_editor as ed, research_systems as sysed, research_branches as branches
from scripts import research_evidence as evidence


def stub(gate,stats=None):
    return dict(judge=dict(gate=gate,comparisons={},reason="minimum_edit"),
                result=dict(llm_calls=1,outcome="unchanged",diagnostics=stats or {},raw_edit=0.,accepted=0),edit_ratio=0.)


class Telemetry(unittest.TestCase):
    def test_detector(self):
        self.assertTrue(sysed.degeneration("rain " * 12))
        self.assertTrue(sysed.degeneration("turning round and round " * 8))
        self.assertFalse(sysed.degeneration("She waited. She waited. She waited. And then she left."))
        self.assertFalse(sysed.degeneration("He went on, on and on, into the hills."))

    def test_normal_stop_repetition_is_not_abstention(self):
        text="one two three four five six seven eight nine ten eleven twelve "*5
        bus=SimpleNamespace(write=lambda *args:text)
        recipe=sysed.switch(ed.BASE|sysed.SUPPLEMENT,"paradigm","two_pass")
        result=sysed.execute(bus,"dev/example",{"ai_draft":"She went."},recipe)
        self.assertEqual((result["llm_calls"],result["outcome"]),(1,"degeneration"))
        self.assertEqual(result["attempts"][0]["attempted_chars"],len(text))
        self.assertEqual(result["diagnostics"]["attempted_words"],60)
        self.assertEqual(result["raw_edit"],0.)

    def test_all_failures_same_target(self):
        source="Mara might never visit Paris again."
        bus=SimpleNamespace(config={}, write=lambda *x:"[P1] They went to the valley beyond the hill with a horse and cart.")
        with patch.object(ed,"choose",side_effect=lambda _,items,*a:list(range(len(items)))):
            r=ed.execute_slots(bus,"dev/x",dict(ai_draft=source),ed.BASE|dict(recovery="anchors"),ranked=[(0,len(source))])
        d=r["diagnostics"]
        self.assertEqual(set(d["target_vetoes"][0]["reasons"]),{"length","anchors","protected_sequence"})
        self.assertEqual(d["rejected_targets"],1)
        self.assertEqual(sum(d["validator_vetoes"].values()),3)
        self.assertEqual(r["rewritten_text"],source)

    def test_hybrid_attribution(self):
        stats=dict(cpu_preclean_applied=1,writer_accepted_targets=0)
        row=stub("skipped",stats)
        row["result"]["accepted"]=1
        d=evidence.diagnostics({"a":row})
        self.assertEqual((d["cpu_preclean_applied"],d["writer_accepted_targets"]),(1,0))

    def test_untested_is_retryable_but_harm_blocked(self):
        state=branches.initial(ed.LIGHTNING)
        base=state["active"]["editor"]
        for gate,label in [("skipped","retired_untested"),("fidelity","retired_harm")]:
            hist=[dict(round=1,arm="challenger")]
            result=branches.advance(state,dict(base=base,challenger=base|dict(temperature=.6)),
                   dict(base={"x":stub("skipped")},challenger={"x":stub(gate)}),{},hist)
            new=result[0]
            self.assertEqual(len(new[label]),1)
            self.assertEqual(bool(new["retired"]),gate=="fidelity")
            self.assertEqual(new["history"][0]["retirement"],label)
