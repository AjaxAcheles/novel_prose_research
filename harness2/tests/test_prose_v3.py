"""Versioned screen routing, scope and billing guards."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from scripts import research_v3 as v3, research_editor as ed
from scripts import research_systems as systems
from scripts.research_transport import Transport
from scripts.prose_common import read_json, write_json
from scripts.writer_providers import LIGHTNING


def config(offline=False):
    return dict(
        version=v3.VERSION,
        identity="synthetic",
        writers=[LIGHTNING],
        offline=offline,
        track="lamp",
        first="portfolio",
        rounds=1,
        daily=10,
        wall=7200,
        size=2,
        caps={"writer": 10, "judge": 60, "research": 2},
    )


class Integration(TestCase):
    def test_exact_six(self):
        arms = v3.portfolio(config())
        self.assertEqual(
            {k: r["calls"] for k, r in arms.items()},
            dict(algorithmic=0, classifier=0, slots=1, hybrid=1, two_pass=2, whole_passage=1),
        )
        self.assertEqual(sum(x["calls"] for x in arms.values()), 5)
        self.assertTrue(
            all(r["writer"] == LIGHTNING and r["temperature"] == 0.9 for r in arms.values())
        )
        for change in (
            dict(writers=["unknown"]),
            dict(track="other"),
            dict(rounds=2),
            dict(wall=99999),
            dict(caps=dict(writer=11, judge=60, research=2)),
        ):
            with self.assertRaises(ValueError):
                v3.bind(config() | change, 29)

    def test_global_day_and_holds_cannot_be_reset_by_output_path(self):
        from datetime import datetime, timezone
        from scripts.research_transport import Pause

        with (
            TemporaryDirectory() as tmp,
            patch.object(v3.evidence, "CAMPAIGNS", Path(tmp) / "historic"),
        ):
            folder = Path(tmp) / "new" / "example"
            with patch.dict("os.environ", {"NVIDIA_API_KEY": "fake"}, clear=True):
                bus = Transport(folder, config(), 1e20)
            day = (
                v3.evidence.CAMPAIGNS
                / "_daily"
                / (datetime.now(timezone.utc).date().isoformat() + ".json")
            )
            prior = dict(ids=list(range(10)), limit=10)
            write_json(day, prior)
            with self.assertRaisesRegex(Pause, "daily"):
                bus.reserve_day("extra")
            self.assertEqual(read_json(day), prior)
            self.assertFalse((folder.parent / "_daily").exists())
            write_json(v3.evidence.CAMPAIGNS / "writer-holds.json", {LIGHTNING: "held"})
            with self.assertRaisesRegex(Pause, "unavailable"):
                bus.write("dev/fixture", ed.BASE, "synthetic", 20, 0)

    def test_closed_before_offer(self):
        with (
            patch.dict("os.environ", {}, clear=True),
            patch.object(v3.providers, "research_offer") as offer,
        ):
            with self.assertRaises(ValueError):
                v3.live_gate(config())
            offer.assert_not_called()

    def test_legacy_and_v3_independent(self):
        r = systems.switch(ed.BASE | systems.SUPPLEMENT, "paradigm", "algorithmic")
        with (
            patch.object(systems, "execute", return_value="legacy"),
            patch.object(v3, "execute_cpu", return_value="new"),
        ):
            for version, out in [("sealed-loop-v2", "legacy"), (v3.VERSION, "new")]:
                bus = SimpleNamespace(config=config() | dict(version=version))
                self.assertEqual(ed.execute(bus, "dev/fixture", {}, r), out)
                self.assertEqual(
                    ed.execute(bus, "dev/fixture", {}, r | dict(program="custom")), "legacy"
                )

    def test_abstaining_hybrid_preserves_cleaning_and_reports_original_distance(self):
        original = "She made an attempt to stay by the gate."
        after = "She tried to stay by the gate."
        bus = SimpleNamespace(config=config())
        recipe = v3.portfolio(config())["hybrid"]
        with patch(
            "scripts.research_hybrid.prepare",
            return_value=(
                dict(ai_draft=after),
                [],
                dict(preclean_edits=1, preparation_seconds=0.13),
            ),
        ):
            r = ed.execute(bus, "dev/fixture", dict(ai_draft=original), recipe)
        self.assertEqual(r["llm_calls"], 0)
        self.assertEqual(r["rewritten_text"], after)
        self.assertGreater(r["retained_edit"], 0)
        self.assertGreaterEqual(r["local_cpu_seconds"], 0.13)


class RehearsalFixtures(TestCase):
    def test_positive_control_is_opt_in_and_keeps_cached_comparisons_disjoint(self):
        from scripts import research_rehearsal as sim
        original, explored, reserve = sim.fixtures()
        expanded, new, hold = sim.fixtures(positive_control=True)
        self.assertEqual((explored, reserve), (new, hold))
        for k in explored:
            self.assertEqual(original[k], expanded[k])
        for k in reserve:
            self.assertNotEqual(original[k]["revision"],expanded[k]["revision"])
            self.assertNotIn("highest oak",expanded[k]["ai_draft"])
            self.assertNotIn("parcel moves",expanded[k]["ai_draft"])
        self.assertIn("oak cabinet",expanded[hold[0]]["ai_draft"])
        self.assertIn("loosens loosens",expanded[hold[1]]["ai_draft"])
