import sys
from unittest import TestCase
from unittest.mock import patch

from sandbox import edit_policy
from scripts.linked_passages import make_request

with patch.dict(sys.modules, {"scripts.provisional_seed.edit_policy": edit_policy}):
    from scripts.provisional_seed.mechanics import protected_sentence_anchors, valid_replacements


class InflectionTests(TestCase):
    source = "The fact that the door had been locked again made him suspect that somebody had returned."
    revised = "Someone might have returned, he suspected, because the door was locked again."

    def test_past_causative(self):
        spans = [(0, len(self.source))]
        self.assertTrue(valid_replacements(self.source, "[P1] " + self.revised, spans))
        for a, b in [("he suspected", "she suspected"), ("suspected", "knew"),
                     ("suspected", "suspects"), ("might", "must"), ("might", "might not"),
                     ("locked", "opened"), ("because", "before"), ("returned", "left")]:
            self.assertFalse(protected_sentence_anchors(self.source, self.revised.replace(a,b)))

    def test_no_general_tense_or_actor_waiver(self):
        for a,b in [("They suspect her.", "They suspected her."),
                    ("He suspected Jane.", "He knew Jane."),
                    ("Alice suspected Beth.", "Beth suspected Alice."),
                    ("Mara gave Ben two coins.", "Ben gave Mara two coins."),
                    ("He possibly came.", "He came."),
                    ("He suspected two cats and three dogs.", "He suspected three cats and two dogs."),
                    ("He suspected 2 cats and 3 dogs.", "He suspected 3 cats and 2 dogs."),
                    ("He suspected her before dinner.", "He suspected her after dinner.")]:
            self.assertFalse(protected_sentence_anchors(a,b), (a,b))

    def test_disjoint_linked_passages(self):
        draft = "The distant road ran past a familiar row of trees and a small brown house. " * 20
        spans,prompt,count = make_request(draft)
        self.assertEqual(len(spans), 3)
        self.assertTrue(all(a[1] <= b[0] for a,b in zip(spans,spans[1:])))
        self.assertTrue(all(draft[a:b] in prompt for a,b in spans))
        self.assertEqual(count, sum(len(draft[a:b].split()) for a,b in spans))
