"""B3 invariants without writer or judge access."""
from unittest import TestCase
from unittest.mock import patch
from scripts import connected_b3 as b3


class Screen(TestCase):
    draft = ("Grey water rolled across the empty wharf. He might have paid three dollars. "
             "The old walls creaked in the gusts. The bright light hurt her eyes.\n\n"
             "She protested that he had promised. Rain tapped on the wooden sill.")

    def test_protected(self):
        d=self.draft
        spans=b3.plan(d,(0,len(d)),"protected")
        self.assertEqual(len(spans),3)
        result=b3.splice(d,spans,["Wind blew.","Light fell.","Water dripped."])
        self.assertIn("He might have paid three dollars.",result)
        self.assertIn("\n\nShe protested that he had promised.",result)

    def test_connected(self):
        d=self.draft
        (a,b),=b3.plan(d,(0,len(d)),"short")
        self.assertNotIn("\n",d[a:b])
        self.assertTrue(2<=d[a:b].count(".")<=4)

    def test_disallow_ambiguous_or_unfinished(self):
        for reply in ("P2: A.\nP1: B.","P1: A. P2: B.","P1: A.\nP1: B.",
                      "P1: A.\nP2: B","P1: A.\nP2: B.\nNote: Done."):
            self.assertIsNone(b3.unpack(reply,2))
        self.assertEqual(b3.unpack("P1: A.\n\nP2: B.",2),["A.","B."])

    def test_frozen_neighbors_and_partial_edits(self):
        d=self.draft
        w=(0,len(d))
        spans=b3.plan(d,w,"protected")
        context="The salt wind blew a great deal harder that day."
        case=("W","protected",d,w,spans,context)
        parts=["Wind blew.","Light fell.",context]
        decisions=[({"T+C":r,"strict":r},{}) for r in ("accepted","roles","accepted")]
        with patch.object(b3.replay,"decisions",side_effect=decisions):
            raw,kept,_,out=b3.select(case,parts,{})
        self.assertEqual(out,{"accepted":1,"roles":1,"copied_context":1})
        self.assertTrue(raw.endswith(context))
        self.assertEqual(kept,"Wind blew."+d[spans[0][1]:])
        self.assertEqual(b3.select(case,None,{})[1],d)

    def test_input_and_ledger(self):
        planned,cases=b3.panel()
        self.assertEqual(len(planned),10)
        for k,(t,arm,prompt,_,w) in planned.items():
            name,a,draft,original,spans,prior=cases[k]
            self.assertEqual(arm,a)
            self.assertTrue(t.startswith("dev/"))
            self.assertEqual(prompt,b3.make_prompt(prior,draft,w,spans,arm))
            self.assertEqual(w,original)
            self.assertEqual(b3.b1.providers.fingerprint(["",prompt]),k)
