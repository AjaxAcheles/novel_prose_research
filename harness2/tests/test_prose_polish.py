import unittest
from unittest.mock import patch

from scripts import research_cpu_portfolio as cpu
from scripts import research_polish as ed


class Grammar(unittest.TestCase):
    def test_infinitive(self):
        a = "She made an attempt to stay still in order to hear the sound."
        t = ed.rewrite_lexical(a, {}, False)
        self.assertEqual(t, "She tried to stay still to hear the sound.")
        self.assertFalse(ed.sane(a, t))  # Two reductions together are too short.
        prefix = "At the end of the long and narrow passage, "
        a, t = prefix + a, prefix + t
        self.assertTrue(ed.sane(a, t))
        self.assertTrue(
            any(
                "tried to stay" in change
                for _, _, change, _ in ed.candidates(
                    "She made an attempt to stay still in order to hear the sound.", {"mined": {}}
                )
            )
        )
        self.assertFalse(ed.sane(a, t.replace("tried to", "tried")))

    def test_clause_boundaries_and_scope(self):
        a = (
            "She walked down the long hall past the line of empty offices, "
            "but he stood at the bottom of the narrow stairs."
        )
        self.assertIn(". But he stood", ed.cadence(a))
        for first in ("If she", "While she", "When she", "Only she", "Although she"):
            b = first + a[3:]
            self.assertEqual(ed.cadence(b), b)
        self.assertEqual(
            ed.cadence("He held the lamp, and his breath."), "He held the lamp, and his breath."
        )

    def test_absolute_agreement(self):
        for verb, noun, expected in (
            ("walked", "hands", "were"),
            ("stands", "voice", "is"),
            ("stood", "heart", "was"),
            ("turns", "eyes", "are"),
        ):
            source = f"She {verb} beside the old window at the far end of the hall, her {noun} trembling in the wind."
            changed = ed.absolute(source)
            self.assertIn(" " + expected + " trembling", changed)
            self.assertTrue(ed.valid(source, changed, "absolute"))
            self.assertFalse(ed.valid(source, changed.replace("wind", "snow"), "absolute"))

    def test_quoted_text_names_negation_quantities_modality_tense(self):
        self.assertFalse(ed.sane("Mara walked to the door.", "Mara walks to the door."))
        a = "Dr. Mara might not have kept 15 keys from Finn."
        for original, sub in (
            ("Mara", "Anne"),
            ("not ", ""),
            ("15", "five"),
            ("might", "will"),
            ("have", "had"),
            ("Finn", "Jim"),
        ):
            self.assertFalse(ed.sane(a, a.replace(original, sub)))
        text = (
            "“I made an attempt to stay in order to see. I made an attempt to see it. It was late.”"
        )
        self.assertFalse(list(ed.narration(text)))
        self.assertEqual(len(list(ed.spans(a))), 1)
        self.assertEqual(len(list(ed.spans("Dr. Green nodded. He turned away."))), 2)

    @unittest.skipUnless(cpu.MODEL.is_file(), "Requires frozen local CPU weights")
    def test_ranking_reaches_beyond_first_sixteen_sentences(self):
        model = cpu.model()
        draft = (
            "I watched the boats come home from the open sea. " * 19
            + "I stood in the dimly lit room, my heart pounding at the sudden noise."
        )
        spans = ed.rank(draft, model)
        self.assertTrue(any("pounding" in draft[a:b] for a, b in spans))
        self.assertLessEqual(len(spans), 8)
        self.assertEqual(spans, sorted(spans))

    def test_arbitrary_patch_not_admitted(self):
        with (
            patch.object(cpu, "model", return_value={"mined": {}}),
            self.assertRaisesRegex(ValueError, "Uncertified"),
        ):
            cpu.checked(
                "He listened to all three.", {"items": [[0, 2, "She", "clean", 1, 1]], "veto": {}}
            )
        with self.assertRaises(ValueError):
            ed.splice("abcd", [[0, 3, "a"], [1, 3, "c"]])

    def test_search_does_not_trade_negative_wqrm_for_markers(self):
        with (
            patch.object(cpu.SHADOW, "score", return_value={"status": "ok", "delta": -0.001}),
            patch.object(
                cpu,
                "signals",
                return_value={
                    "antislop_delta": 1,
                    "style_continuity_delta": 1,
                    "context_delta": None,
                },
            ),
        ):
            choice, _ = cpu.select("A tapestry.", ["A cloth."], "", 1)
        self.assertEqual(choice, "A tapestry.")

    def test_fronting_only_a_simultaneous_and_attached_action(self):
        a = "She scanned the empty room, searching for the missing letter."
        self.assertEqual(
            ed.front(a), "Searching for the missing letter, she scanned the empty room."
        )
        for s in (
            "She knocked him down, breaking his arm.",
            "She watched him crossing the road, searching for the car.",
            "She never touched the door, knowing the way out.",
            "When she stepped inside, looking very tired.",
            "He waited beside the window, hoping she would come.",
        ):
            self.assertEqual(ed.front(s), s)

    def test_narrative_absolute_conserves_number_and_tense(self):
        a = "The old man stood motionless in the aisle, his weathered hands clutching a bag."
        b = "The old man stood motionless in the aisle; his weathered hands were clutching a bag."
        self.assertEqual(ed.absolute(a), b)
        self.assertTrue(ed.valid(a, b, "absolute"))
        for changed in (
            b.replace("were", "are"),
            b.replace("his", "her"),
            b.replace("a bag", "two bags"),
        ):
            self.assertFalse(ed.valid(a, changed, "absolute"))
        a = "Mira listens patiently, her voice trembling in the silence."
        self.assertIn("is trembling", ed.absolute(a))
        a = "The sign had been moved, its paint peeling in the sun."
        self.assertEqual(ed.absolute(a), a)

    def test_transitions_do_not_change_however_much_or_dialogue(self):
        a = "However much he wanted to leave, he stayed."
        self.assertEqual(ed.transition(a), a)
        a = "However, he never found the book he had left under the window."
        self.assertEqual(
            ed.transition(a), "But he never found the book he had left under the window."
        )
        self.assertEqual(
            ed.transition("However, if they return, tell them."),
            "However, if they return, tell them.",
        )


class Hybrid(unittest.TestCase):
    def test_preclean_before_ranking(self):
        from scripts import research_hybrid

        data = dict(
            ai_draft="He made an attempt to see the distant ship.",
            context_before="A ship.",
            outline=["He looks."],
        )
        patch_result = {
            "combined": {
                "text": "He tried to see the distant ship.",
                "rules": ["clean"],
                "veto": {},
            }
        }
        with (
            patch.object(cpu, "screen", return_value=patch_result),
            patch.object(cpu, "hybrid_targets", return_value=[]) as rank,
        ):
            prepared, targets, stats = research_hybrid.prepare(data)
        rank.assert_called_once_with(prepared["ai_draft"])
        self.assertIn("tried to", prepared["ai_draft"])
        self.assertEqual(prepared["outline"], data["outline"])
        self.assertIn("made an attempt", data["ai_draft"])
        self.assertEqual(stats["preclean_edits"], 1)
        self.assertEqual(targets, [])
        with self.assertRaises(ValueError):
            research_hybrid.prepare(data | {"context_after": "secret"})


class ScreenBoundary(unittest.TestCase):
    def test_overlap_and_canonical_order(self):
        from scripts import research_screen as screen

        def fake(role, source):
            assert role == "explore"
            return [
                dict(component="one", source=source, before="word " * 100),
                dict(component="other", source=source, before="word " * 10),
            ]

        with patch.object(screen, "pairs", fake):
            self.assertEqual([r["source"] for r in screen.panel("explore")], ["lamp"])

    def test_plateau_stops_before_loading_data(self):
        from scripts import research_screen as screen
        import tempfile
        from pathlib import Path

        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(screen, "ROOT", Path(d)),
            patch.object(screen, "history", return_value=[{"plateau": True}] * 2),
            patch.object(screen, "pairs") as read,
        ):
            with self.assertRaisesRegex(ValueError, "Plateau"):
                screen.run("explore", "another edit")
            read.assert_not_called()

    def test_second_confirmation_cannot_open_panel(self):
        from scripts import research_screen as screen
        import tempfile
        from pathlib import Path

        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(screen, "ROOT", Path(d)),
            patch.object(screen, "history", return_value=[]),
            patch.object(screen, "pairs") as read,
            patch.object(screen, "freeze_inputs", return_value={}),
            patch.object(screen, "sha", return_value="digest"),
        ):
            screen.write_json(
                Path(d) / "frozen.json", dict(binding={}, journal="digest", methods=["search"])
            )
            (Path(d) / "exposed.lock").touch()
            with self.assertRaises(FileExistsError):
                screen.run("confirm", None)
            read.assert_not_called()

    def test_role_preserving_synthetic_modes(self):
        self.assertEqual(
            ed.front("She found Ben in the alley, clutching a torn coat."),
            "She found Ben in the alley, clutching a torn coat.",
        )
        for source in (
            "They walked the road.",
            "They walked beside two boys.",
            "They walked at night.",
        ):
            self.assertFalse(ed.sane(source, source.replace("walked", "walk")))
        self.assertRaises(ValueError, cpu.screen, "The sun was setting.", ["unknown"])
