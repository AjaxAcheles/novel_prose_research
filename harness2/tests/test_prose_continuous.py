"""Continuous sealed-loop boundaries. No inference, credential access or live data required."""

import hashlib
import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from scripts.prose_common import read_json, write_json
from scripts.research_ledger import Pending, Refused, transaction

from harness2.cli.run_sweep import main
from scripts import research_branches as branches
from scripts import research_decision, research_policy
from scripts import research_editor as editor
from scripts import research_loop as loop
from scripts import research_rehearsal as rehearsal
from scripts import research_transport as transport
from scripts import sealed_exclusion as exclusion
from scripts import writer_providers as provider


class Loop(TestCase):
    def setUp(self):
        d = TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        self.config = dict(
            offline=True,
            writers=[provider.LIGHTNING],
            daily=2,
            campaign="mock",
            caps=dict(research=2, writer=2, judge=1),
        )
        self.mock = SimpleNamespace()
        self.bus = self.connect()

    def connect(self):
        bus = transport.Transport(self.root, self.config, time.time() + 3600, self.mock)
        bus.round = 1
        return bus

    def test_guarded_entry(self):
        args = "--bench novel_prose --substrate cx --split dev --continuous".split()
        with patch("harness2.cli._common.make_adapter", side_effect=AssertionError):
            self.assertEqual(main(args), 1)
        with patch(
            "harness2.benchmarks.novel_prose.NovelProseAdapter.preflight_dev", return_value={"x": "x"}
        ):
            self.assertEqual(main(args + ["--rewrite-research", "--live-matched"]), 1)

    def test_controls_and_schema(self):
        for patch_value in [
            dict(temperature=0.1),
            dict(temperature=True),
            dict(calls=3),
            dict(calls=True),
            dict(writer="paid"),
            dict(selection="test"),
            dict(path=".env"),
            dict(instruction="leak"),
        ]:
            with self.assertRaises(ValueError):
                editor.check_recipe(editor.BASE | patch_value, self.config["writers"])
        scene = dict(ai_draft="Never send this.", unavailable=True, control=True)
        self.assertEqual(editor.control_check(scene)["calls"], 0)
        with self.assertRaises(ValueError):
            self.bus.write("test/fiction", editor.BASE, "", 20, 0)
        with self.assertRaises(ValueError):
            self.bus.write("dev/example", editor.BASE, "", 20, 1)
        self.assertEqual(self.bus.usage(), {})

    def test_recipe_and_frozen_spatial_test(self):
        draft = "I notice the scarf tied around the lowest branch of the tree."
        revision = "I notice the scarf tied on the lowest branch of the tree."
        self.assertFalse(editor.compatible(draft, revision, "strict"))
        self.assertTrue(editor.compatible(draft, revision, "spatial"))
        self.assertFalse(
            editor.compatible("It cost around seven coins.", "It cost seven coins.", "spatial")
        )
        self.assertTrue(editor.risk("She might leave.", "She leaves."))
        self.assertTrue(editor.risk("He left because of her.", "He left."))
        self.assertTrue(editor.risk("She considers leaving.", "She leaves."))

    def test_mask_and_recovery(self):
        with patch.object(research_policy, "isolated", return_value=[False]):
            with self.assertRaises(editor.EditorError):
                editor.choose("bad", ["text"])
        self.bus.simulator = lambda *args: "[P1] The cold sea stretched into the distance."
        source = "She notices the sky turn a shade of gray because a bank of clouds rolls in."
        with patch.object(research_policy, "isolated", return_value=[0]):
            result = editor.execute(
                self.bus, "dev/fixture", dict(ai_draft=source), editor.BASE | dict(recovery="anchors")
            )
        self.assertEqual(result["rewritten_text"], source)

    def test_script_isolation_and_rejection(self):
        with patch.object(research_policy, "isolated", side_effect=["meaning", "promotion"]):
            with self.assertRaises(ValueError):
                research_policy.loop_select(
                    branches.initial(provider.LIGHTNING)["active"], [], ["calls"]
                )
        a, b = [dict(round=n, arm="base", wins=n) for n in [1, 2]]
        self.assertEqual(research_decision.loop_observations([b, a, a]), [a, b])
        with self.assertRaises(ValueError):
            research_decision.loop_observations([a, a | dict(wins=3)])

    def test_exclusion_and_corruption(self):
        body = "One two three four five six seven eight nine"
        raw = b"".join(sorted(exclusion.grams(body)))
        path = self.root / exclusion.INDEX
        path.parent.mkdir(parents=True)
        path.write_bytes(raw)
        with patch.object(exclusion, "PIN", hashlib.sha256(raw).hexdigest()):
            index = exclusion.Exclusion(self.root)
            index.check(["No copied snippets."])
            for item in [
                dict(code="ONE two three! four five six seven-eight"),
                ["human_control"],
                "test/file",
            ]:
                with self.assertRaises(ValueError):
                    index.check(item)
            path.write_bytes(raw[:-1])
            with self.assertRaises(ValueError):
                exclusion.Exclusion(self.root)

    def test_quota_retry_does_not_refund_or_double_send(self):
        def reject(*args):
            raise Refused("quota")

        self.bus.simulator = reject
        with self.assertRaises(Refused):
            self.bus.research("reflect", "prompt")
        resumed = self.connect()
        resumed.simulator = lambda *args: "[]"
        self.assertEqual(resumed.research("reflect", "prompt"), "[]")
        resumed.simulator = reject
        self.assertEqual(resumed.research("reflect", "prompt"), "[]")
        self.assertEqual(resumed.usage(), {"research": 2})
        with self.assertRaises(transport.Pause):
            resumed.research("new", "prompt")

    def test_unknown_delivery_stays_blocked(self):
        def crash(*args):
            raise RuntimeError("interrupt")

        self.bus.simulator = crash
        with self.assertRaises(RuntimeError):
            self.bus.research("reflect", "prompt")
        with self.assertRaises(Pending):
            self.connect().research("reflect", "prompt")

    def test_recover_only_unsent(self):
        ledger = self.bus.ledger
        with transaction(ledger.root, "reservations", {}) as data:
            data.update(
                config=ledger.config,
                slots={},
                attempts=dict(a=dict(status="preflight"), b=dict(status="pending")),
            )
        self.connect()
        state = read_json(ledger.root / "reservations.json")
        self.assertEqual(state["unsent"], ["a"])
        self.assertEqual(set(state["attempts"]), {"b"})

    def test_release_before_dispatch_and_hard_caps(self):
        bus = self.bus
        bus.simulator = lambda *args: "prose"
        bus.reserve_day("a")
        bus.reserve_day("b")
        with self.assertRaisesRegex(transport.Pause, "daily"):
            bus.write("dev/a", editor.BASE, "text", 42, 0)
        self.assertEqual(bus.usage(), {})
        with self.assertRaisesRegex(ValueError, "Changed"):
            bus.write("dev/a", editor.BASE, "changed", 42, 0)
        bus.deadline = time.time() - 1
        with self.assertRaisesRegex(transport.Pause, "wall"):
            bus.research("edit", "test")
        bus.deadline += 50
        (self.root / "STOP").touch()
        with self.assertRaisesRegex(transport.Pause, "operator"):
            bus.check()

    def test_offer_and_charge(self):
        for name in provider.RESEARCH_WRITERS:
            page = (
                '<h2 id="build-prototype-heading">Prototype</h2><span class="x">Start building with a free API endpoint.</span>'
                "<a>Free Endpoint</a> https://integrate.api.nvidia.com/v1 " + name.split("/", 1)[1]
            ).encode()
            self.assertTrue(provider.lightning_offer(page, model=name))
            with self.assertRaises(provider.RouteBlocked):
                provider.lightning_offer(page + b" paid endpoint", model=name)
        for name in provider.UNAVAILABLE:
            with self.assertRaises(provider.RouteBlocked):
                provider.research_offer(name)
        with self.assertRaises(provider.ChargeReported):
            provider.check_cost(
                {"choices": [{"usage": {"nested": {"amount_billed": "0.001"}}}]}, nvidia=True
            )

    def test_disjoint_registration_and_single_use(self):
        scenes, used, fresh = rehearsal.fixtures()
        texts = [set(exclusion.grams(scenes[k]["ai_draft"])) for k in used + fresh]
        self.assertTrue(all(t.isdisjoint(v) for i, t in enumerate(texts) for v in texts[:i]))
        self.assertEqual(loop.claim("A", self.root, fresh), fresh)
        self.assertEqual(loop.claim("B", self.root, fresh), [])
        self.assertEqual(loop.claim("A", self.root, fresh), fresh)

    def test_confirmation_rejects_overlap(self):
        folder = self.root / "runs/rewrite-research/_history"
        scenes = {
            f"dev/confirm-{i}": dict(
                revision=str(i),
                control=False,
                unavailable=False,
                start=1,
                end=8,
                book=str(i),
                context_before="",
                body="independent",
            )
            for i in range(2)
        }
        reg = {
            k: dict(pin=v["revision"], clearance="independent-new-book-v1", unused=True)
            for k, v in scenes.items()
        }
        write_json(folder / "confirmation.json", reg)
        adapter = SimpleNamespace(root=self.root, _scenes=scenes)
        self.assertEqual(len(loop.registry(adapter)[2]), 2)
        for s in scenes.values():
            s["body"] = "one two three four five six seven eight"
        with self.assertRaises(ValueError):
            loop.registry(adapter)

    def test_no_unsafe_adoption(self):
        bad = dict(judge=dict(gate="fidelity_uncertain", comparisons={}))
        gain = dict(
            judge=dict(
                gate="passed",
                comparisons=dict(
                    draft=dict(
                        material_win=True, decision="candidate", protected_regression=False, delta=0.55
                    )
                ),
            )
        )
        before = {1: bad, 2: bad}
        after = {1: gain, 2: gain}
        active = branches.initial(provider.LIGHTNING)
        arms = dict(base=editor.BASE, challenger=editor.BASE | dict(temperature=0.2))
        state, action, _, _ = branches.advance(
            active, arms, dict(base=before, challenger=after), dict(branch=active["active"]), []
        )
        self.assertEqual(action, "keep")
        self.assertEqual(state["active"], active["active"])
        self.assertIsNotNone(state["pending"])
        state["previous"] = active["active"]
        self.assertEqual(
            branches.advance(
                state,
                arms | {"monitor": editor.BASE},
                dict(base=before, challenger=after, monitor=after),
                dict(branch=active["active"]),
                [],
            )[1],
            "rollback",
        )

    def test_live_bridge_with_fake_provider_and_codex(self):
        import os
        from datetime import datetime, timedelta, timezone
        from unittest.mock import MagicMock

        from scripts.story_contract import JUDGE

        model = provider.RESEARCH_WRITERS[1]
        now = datetime.now(timezone.utc)
        offer = dict(
            terms="https://build.nvidia.com/" + model.split("/", 1)[1],
            offer_digest="abc",
            revision="mock",
            upstream="nvidia",
            key_env="NVIDIA_API_KEY",
            endpoint="https://integrate.api.nvidia.com/v1/chat/completions",
            pricing_page_sha256="first",
            purposes=["research-prose"],
            model_id=model.split("/", 1)[1],
            zero_cost=True,
            verified_at=now.isoformat(),
            expires_at=(now + timedelta(minutes=5)).isoformat(),
            retention="accepted",
            training_retention_accepted=True,
        )

        def fake(model, prompt, *, candidate, sources, audit, edit, timeout, retry_quota):
            self.assertEqual(model, JUDGE)
            self.assertFalse(edit or retry_quota or sources or list(candidate.iterdir()))
            self.assertNotIn("NVIDIA_API_KEY", os.environ)
            write_json(
                audit, dict(channel="codex_cli", model=model.split("/")[1], answer="[]", returncode=0)
            )
            return "[]"

        def fake_open(request, timeout):
            data = json.loads(request.data)
            self.assertEqual(data["temperature"], 0.3)
            reply = MagicMock()
            reply.__enter__.return_value = reply
            reply.headers = {"Content-Type": "text/event-stream"}
            reply.__iter__.return_value = [
                b"data: "
                + json.dumps(
                    dict(
                        model=data["model"],
                        choices=[
                            dict(
                                index=0, delta={"content": "[P1] The door opened."}, finish_reason="stop"
                            )
                        ],
                        usage={"details": [{"cost": 0}]},
                    )
                ).encode(),
                b"data: [DONE]",
            ]
            return reply

        with (
            patch.dict(os.environ, NVIDIA_API_KEY="nvapi-fixture"),
            patch.object(provider, "research_offer", side_effect=lambda m: offer.copy()) as offers,
            patch.object(provider, "build_opener") as opener,
            patch.object(transport.candidate_isolation, "codex_isolated", side_effect=fake) as codex,
        ):
            opener.return_value.open.side_effect = fake_open
            cfg = self.config | dict(writers=[model], offline=False)
            bus = transport.Transport(self.root / "local", cfg, time.time() + 200)
            bus.round = 1
            args = (
                "dev/a",
                editor.BASE | dict(temperature=0.3, writer=model),
                "body-revision-v1\nprose",
                8,
                0,
            )
            self.assertIn("door", bus.write(*args))
            self.assertIn("door", bus.write(*args))
            self.assertEqual(offers.call_count, 2)
            self.assertEqual(opener.return_value.open.call_count, 1)
            self.assertEqual(bus.call("describe", None, "blind-json-1").text, "[]")
            self.assertEqual(bus.research("propose", "generic"), "[]")
            self.assertEqual(codex.call_count, 2)
            self.assertEqual(bus.usage(), dict(writer=1, judge=1, research=1))
            for f in self.root.rglob("*.json"):
                self.assertNotIn("nvapi-fixture", f.read_text())

    def test_no_silent_promotion_or_mutable_arm(self):
        bus = SimpleNamespace(config=self.config)
        active = branches.initial(provider.LIGHTNING)
        for key in ("promotion", "budget", "judge", "outline", "path"):
            data = dict(
                hypothesis="Try another approach",
                proposals={key: True},
                decision="def decide(view): return True",
                policy="def decide(view): return True",
            )
            with self.assertRaises(ValueError):
                branches.validate_proposal(bus, active, data)
        self.assertEqual(active, branches.initial(provider.LIGHTNING))

    def test_all_abstention_reflection_survives_interruption(self):
        folder = self.root / "round-000001"
        store = self.root / "memory"
        opts = (
            self.bus,
            SimpleNamespace(check=lambda v: v),
            folder,
            store,
            [dict(arm="base", skips=5)],
            dict(lever="temperature", changes={"base": {}}),
            "retire",
            "no_yield",
        )

        def reject(*args):
            raise Refused("quota")

        self.bus.simulator = reject
        with self.assertRaises(Refused):
            loop.reflect(*opts)
        self.assertEqual(loop.memory._read_records(store)[0]["status"], "pending")
        self.bus.simulator = lambda *args: "[]"
        self.assertEqual(loop.reflect(*opts)["status"], "complete")
        self.assertEqual(len(loop.memory._read_records(store)), 1)
