from unittest import TestCase
from scripts.check_external_baseline import sentence_targets, recover_sentence_blocks, recover_paragraphs


class ExternalBaselineRecoveryTests(TestCase):
    def test_unique_line_id_is_source_bound(self):
        source = ("The narrator notices that the old window has been open all morning and decides to close it before lunch. "
                  "The rain falls.")
        [(start, end)] = sentence_targets(source)
        alternative = "The narrator notices the old window has been open all morning and decides to close it before lunch."
        self.assertEqual(recover_sentence_blocks(source, "[P1]" + alternative),
                         source[:start] + alternative + source[end:])
        with self.assertRaises(ValueError):
            recover_sentence_blocks(source, "[P1]" + alternative + "\n[P1]" + alternative)

    def test_paragraph_recovery_preserves_number_and_dialogue(self):
        original = 'She counted 17 coins and said, "Enough."\n\nThe wind rose.'
        changed = 'She counted 18 coins and said, "Enough."\n\nThe wind rose.'
        self.assertEqual(recover_paragraphs(original, changed), original)

    def test_source_anchor_guard_rejects_new_name_and_lost_uncertainty(self):
        from scripts.check_external_baseline import protected_sentence_anchors
        self.assertFalse(protected_sentence_anchors(
            "She figures that because Jae left, Maria may borrow the car.",
            "Because Jae left, Maria may borrow the car, Rina figures."))
        self.assertFalse(protected_sentence_anchors(
            "I noticed the man in expensive-looking clothes.",
            "I noticed the man in expensive clothes."))
        self.assertTrue(protected_sentence_anchors(
            "She heard the old clock strike noon.",
            "At noon, she heard the old clock strike."))
