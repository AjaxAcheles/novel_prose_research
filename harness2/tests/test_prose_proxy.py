"""No network, models, protected data or credentials in these fixtures."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from scripts.research_cases import digest

from scripts import prose_proxy_edits as edits
from scripts import prose_proxy_local as offline
from scripts import prose_proxy_review as review
from scripts import prose_proxy_study as study


class AssemblyTests(TestCase):
    def test_alignment_lossless(self):
        for a, b in [
            ("He left.\n\nHe came back.", "He left and came back."),
            (
                "She spoke. “I ran. I ran.” Then she sat.",
                "She spoke. “I ran. I ran.”\n\nThen she took a seat.",
            ),
            ("Dr. Patel turned.", "Dr. Patel turned. His mouth opened."),
            ("She waited. At dawn she left.", "She waited.\n\nAt dawn she left."),
        ]:
            spans = edits.align(a, b)
            for code, text in [("D", a), ("R", b)]:
                self.assertEqual("".join(text[slice(*s[code])] for s in spans), text)

    def test_transitive_rollback(self):
        a = "A. B. C. D."
        b = "E. F. G. H."
        bounds = [0, 2, 5, 8, 11]
        spans = [
            {"id": str(i + 1), "D": bounds[i : i + 2], "R": bounds[i : i + 2]} for i in range(4)
        ]
        record = dict(
            decisions={"1": "R", "2": "R", "3": "D", "4": "R"},
            links=[["1", "2"], ["2", "3"]],
            reason="Time and location.",
            survivors="Event.",
        )
        result = edits.choose_groups(a, b, spans, record)
        self.assertEqual(result["text"], "A. B. C. H.")
        self.assertTrue(result["proper"])
        with self.assertRaises(ValueError):
            edits.choose_groups(a, b, spans, record | {"links": [["1", "5"]]})
        with self.assertRaises(ValueError):
            edits.choose_groups(a, b, spans, record | {"decisions": {"1": "prose"}})

    def test_all_and_none_not_recovery(self):
        a, b = "The rain came.", "Rain came."
        for code, expected in [("D", a), ("R", b)]:
            result = edits.choose_groups(
                a,
                b,
                edits.align(a, b),
                dict(decisions={"1": code}, links=[], reason="test", survivors="test"),
            )
            self.assertFalse(result["proper"])
            self.assertEqual(result["text"], expected)


class BlindingTests(TestCase):
    def test_distinct_labels_and_inversion(self):
        versions = {
            "D": "Original",
            "R": "Alternative",
            "F": "Original",
            "M": "Minor",
            "S": "Recovery",
            "H": None,
        }
        a, x = review.queue("x", versions, False)
        b, y = review.queue("x", versions, True)
        self.assertEqual(len(a), 4)
        self.assertEqual(list(a.values()), list(b.values())[::-1])
        self.assertEqual(x["D"], x["F"])
        self.assertNotIn("H", x)
        self.assertEqual(len(review.pair_order("x", list(a))), 6)
        self.assertEqual(set(x), set(y))

    def test_opposite_positions_and_duplicates(self):
        v = dict(D="source", R="rejected", S="salvage", M=None, F="source")

        def read(rev):
            public, labels = review.queue("z", v, rev)
            pairs = review.pair_order("z", list(public))
            return {
                "labels": labels,
                "ballot": {"votes": {p: labels["S"] if labels["S"] in p else "=" for p in pairs}},
            }

        one, two = read(False), read(True)
        self.assertEqual(review.direction(one, "FD"), "identical")
        self.assertEqual(review.direction(one, "MD"), "missing")
        self.assertEqual(review.direction(two, "RD"), "tie")
        groups = review.agreements(v, one, two)
        self.assertEqual(len(groups), 2)
        self.assertIn(["SD", "SF"], list(groups.values()))
        self.assertEqual(review.agreements(v, one, two | {"ballot": None}), {})

    def test_quote(self):
        self.assertEqual(review.quote_at("He wouldn’t.", "wouldn't"), [3, 11])
        self.assertIsNone(review.quote_at("No.", "Maybe"))
        self.assertIsNone(review.quote_at("No.", ""))

    def test_no_metadata_to_reader(self):
        class Fake:
            def call(inner, route, role, unit, system, prompt, schema, limit):
                data = json.loads(prompt)
                self.assertEqual(set(data), {"versions", "pairs"})
                self.assertEqual(set(data["versions"].values()), {"Text here", "Other"})
                self.assertNotIn("case_secret", prompt + system)
                self.assertNotIn("challenger", prompt + system)

        review.first_call(Fake(), {}, "read1", "case_secret", {"D": "Text here", "F": "Other"})

    def test_schema(self):
        layout = study.obj({"A": study.enum("yes", "no"), "B": study.TXT})
        self.assertTrue(offline.matches({"A": "yes", "B": "text"}, layout))
        for x in (None, {}, ["yes"], {"A": "maybe", "B": "t"}, {"A": "no", "B": [], "C": "d"}):
            self.assertFalse(offline.matches(x, layout))


class LedgerTests(TestCase):
    def test_sandbox(self):
        a = offline.namespace("/models", "/bridge")
        self.assertIn("--unshare-all", a)
        self.assertNotIn("--share-net", a)
        for k in [
            "OLLAMA_NO_CLOUD",
            "OLLAMA_NUM_PARALLEL",
            "OLLAMA_MAX_LOADED_MODELS",
            "HARNESS2_NO_DOTENV",
        ]:
            self.assertEqual(a[a.index(k) + 1], "1")
        self.assertEqual(a[a.index("OLLAMA_HOST") + 1], "127.0.0.1:11434")

    def setUp(self):
        d = TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        self.bus = offline.LocalStudy(self.root, {"roles": {"sample": [offline.QWEN, 1]}})
        self.route = {"tag": offline.QWEN, "digest": offline.PINS[offline.QWEN]}
        self.reply = {
            "message": {"content": '{"item":"ok"}'},
            "done": True,
            "done_reason": "stop",
            "model": offline.QWEN,
        }
        self.http = self.enterContext(
            patch.object(offline.client, "_request", return_value=self.reply)
        )
        self.enterContext(patch.object(offline, "check_route"))
        self.enterContext(patch.object(offline, "available_gib", return_value=20))

    def call(self, unit="one", prompt="source"):
        return self.bus.call(
            self.route, "sample", unit, "test", prompt, study.obj({"item": study.TXT}), 120
        )

    def test_reserved_once(self):
        self.assertEqual(self.call(), {"item": "ok"})
        self.assertEqual(self.call(), {"item": "ok"})
        self.assertEqual(self.http.call_count, 1)
        self.assertIn('"item":"string"', self.http.call_args.args[1]["messages"][1]["content"])
        self.assertEqual(len(self.bus.verify()), 1)
        with self.assertRaises(ValueError):
            self.call(prompt="other")
        with self.assertRaises(ValueError):
            self.call(unit="two")
        self.assertEqual(self.http.call_count, 1)

    def test_truncated_never_retried(self):
        self.reply["done_reason"] = "length"
        self.assertIsNone(self.call())
        self.assertIsNone(self.call())
        self.assertEqual(self.http.call_count, 1)
        self.assertEqual(len(self.bus.verify()), 1)

    def test_uncertain_never_retried(self):
        self.http.side_effect = TimeoutError()
        with self.assertRaises(TimeoutError):
            self.call()
        with self.assertRaises(ValueError):
            self.call()
        with self.assertRaises(ValueError):
            self.bus.verify()
        self.assertEqual(self.http.call_count, 1)

    def test_model_rejection(self):
        self.reply["model"] = "wrong"
        with self.assertRaises(ValueError):
            self.call()
        with self.assertRaises(ValueError):
            self.bus.verify()

    def test_stop(self):
        (self.root / "STOP").touch()
        with self.assertRaises(ValueError):
            self.call()
        self.http.assert_not_called()

    def test_batch_boundary_allows_replay_only(self):
        self.bus.batch = 1
        self.assertEqual(self.call(), {"item": "ok"})
        self.assertEqual(self.call(), {"item": "ok"})
        with self.assertRaisesRegex(offline.Boundary, "batch"):
            self.call("two")
        self.assertEqual(len(self.bus.verify()), 1)
        self.assertEqual(self.http.call_count, 1)

    def test_operator_pause_never_creates_reservation(self):
        self.bus.closing = True
        with self.assertRaisesRegex(offline.Boundary, "operator"):
            self.call()
        self.assertEqual(self.bus.verify(), {})
        self.http.assert_not_called()

    def test_ordinary_call_cannot_be_reclassified_as_lost(self):
        self.call()
        file = self.root / "reservations.json"
        state = offline.unpack(json.loads(file.read_text()))
        next(iter(state["entries"].values()))["state"] = "failed_local"
        file.write_text(json.dumps(offline.sealed(state)))
        with self.assertRaises((FileNotFoundError, ValueError)):
            self.bus.verify()
        with self.assertRaises((FileNotFoundError, ValueError)):
            self.call()
        self.assertEqual(self.http.call_count, 1)

    def test_corruption(self):
        self.call()
        receipt = next((self.root / "receipts").glob("*.json"))
        receipt.write_text(json.dumps(offline.sealed({"response": digest("forged")})))
        with self.assertRaises(ValueError):
            self.bus.verify()


class ReadoutTests(TestCase):
    def setUp(self):
        from scripts import prose_proxy_results as results

        self.r = results
        self.v = {"D": "A girl watched. An owl landed.", "S": "The girl watched. The owl landed."}
        self.c = {
            "category": "syntax",
            "anchor1": "A girl",
            "anchor2": "An owl",
            "problem1": "one",
            "problem2": "two",
        }
        self.reads = []
        self.traces = []
        self.facts = {digest(self.v["S"]): {"status": "clean"}}
        left, right = self.v["D"], self.v["S"]
        for rev in (False, True):
            public, labels = review.queue("key", self.v, rev)
            self.reads.append({"labels": labels, "ballot": {"votes": {"AB": labels["S"]}}})
            self.traces.append(
                {
                    results.hashpair(left, right): {
                        "note": {
                            "prefer": labels["S"],
                            "offsetting_loss": "no",
                            "id1": "1",
                            "id2": "2",
                            "scope": "scene",
                            "effect1": "first",
                            "effect2": "second",
                        },
                        "names": ["A", "B"],
                        "output_ids": list(map(digest, public.values())),
                        "spans": edits.align(*public.values()),
                        "changed": ["1", "2"],
                    }
                }
            )

    def result(self):
        return self.r.assess("SD", self.v, self.reads, self.facts, self.traces, self.c)

    def test_primary_requires_both_sites(self):
        self.assertEqual(self.result()["material"], "W")
        self.c["anchor2"] = "invented"
        self.assertEqual(self.result()["material"], "U")
        self.assertEqual(self.result()["local"], "W")

    def test_bad_trace(self):
        next(iter(self.traces[1].values()))["note"]["id1"] = "unavailable"
        self.assertEqual(self.result()["local"], "U")

    def test_harm_and_unresolved(self):
        self.facts[digest(self.v["S"])]["status"] = "hard"
        self.assertEqual(self.result()["material"], "L")
        self.facts[digest(self.v["S"])]["status"] = "uncertain"
        self.assertEqual(self.result()["material"], "U")

    def test_ties_and_splits(self):
        self.reads[0]["ballot"]["votes"]["AB"] = "="
        self.assertEqual(self.result()["material"], "U")
        self.reads[1]["ballot"]["votes"]["AB"] = "="
        self.assertEqual(self.result()["material"], "T")

    def test_bounds(self):
        rows = [
            {"pairs": {"SF": {"material": v}}, "fallback": i == 0} for i, v in enumerate("WWLATUI")
        ]
        totals = self.r.tally(rows, "SF", actual=True)
        self.assertEqual((totals["low"], totals["high"], totals["n"]), (-1, 1, 6))


class Ballots(TestCase):
    def test_missing_optional_id_is_only_a_local_sensitivity(self):
        from scripts.prose_proxy_audit import second_site_only

        fields = dict(
            prefer="B",
            id1="2",
            effect1="A pause",
            scope="local",
            offsetting_loss="no",
            stock="absent",
        )
        record = {"changed": ["2"], "names": ["A", "B"]}

        def read(**kw):
            return second_site_only({"done_reason": "stop", "raw": json.dumps(fields | kw)}, record)

        self.assertEqual(read()["id2"], "none")
        self.assertEqual(read(id2="", effect2="none")["scope"], "local")
        for bad in (
            dict(id1="3"),
            dict(effect1="none"),
            dict(scope="scene"),
            dict(id2="2"),
            dict(prefer="D"),
            dict(effect2="new claim"),
        ):
            self.assertIsNone(read(**bad))

    def test_wrong_letter_voids_that_vote(self):
        reply = {
            "impressions": dict(A="a", B="b", C="c"),
            "votes": {"AB": "C", "BC": "B", "AC": "="},
        }
        proof = {"done_reason": "stop", "raw": json.dumps(reply)}
        args = (["A", "B", "C"], ["AB", "BC", "AC"])
        self.assertEqual(
            review.parse_ballot(proof, *args)["votes"], {"AB": "?", "BC": "B", "AC": "="}
        )
        self.assertIsNone(review.parse_ballot(proof | {"done_reason": "length"}, *args))
        self.assertIsNone(
            review.parse_ballot(
                proof | {"raw": proof["raw"].replace('"AB":', '"AB":"B","AB":')}, *args
            )
        )
        del reply["votes"]["BC"]
        self.assertIsNone(review.parse_ballot(proof | {"raw": json.dumps(reply)}, *args))


class StudyReplayTests(TestCase):
    """End-to-end synthetic flow. Only the deterministic test transport supplies answers."""

    def test_independent_phases_and_receipts(self):
        from scripts import prose_proxy_results as results

        case = {
            "case": {
                "texts": {
                    "D": "The girl watched. An owl landed.",
                    "R": "The child watched. An owl alighted.",
                    "F": "The girl watched. An owl landed.",
                    "M": "The girl watched. One owl landed.",
                },
                "control": True,
                "fallback": True,
                "task": "synthetic",
            }
        }
        controls = {"case": "She watched. An owl landed."}
        tag = None

        def fake_http(path, payload, timeout):
            self.assertEqual(path, "/api/chat")
            fields = payload["format"]["properties"]
            if "category" in fields:
                answer = dict(
                    category="syntax",
                    anchor1="The girl watched",
                    problem1="Repeated opening",
                    anchor2="An owl landed",
                    problem2="Repetition",
                    protect="Actions",
                )
            elif "decisions" in fields:
                answer = dict(
                    decisions={"1": "R", "2": "D"}, links=[], survivors="First act", reason="test"
                )
            elif "text" in fields:
                answer = dict(text=controls["case"])
            elif "impressions" in fields:
                header = payload["messages"][1]["content"].split("\n\nReturn exactly one JSON")[0]
                versions = json.loads(header)["versions"]
                answer = dict(
                    impressions={k: "note" for k in versions},
                    votes={
                        k: min(k, key=lambda v: versions[v]) for k in fields["votes"]["properties"]
                    },
                )
            elif "source_quote" in fields:
                packet = json.loads(
                    payload["messages"][1]["content"].split("\n\nReturn exactly one JSON")[0]
                )
                answer = dict(
                    axis="none",
                    source_quote=packet["source"][:12],
                    revision_quote=packet["revision"][:12],
                    difference="No change",
                    status="clean",
                )
            elif "prefer" in fields:
                answer = dict(
                    prefer="=",
                    id1="none",
                    id2="none",
                    effect1="too similar",
                    effect2="none",
                    scope="neither",
                    offsetting_loss="no",
                    stock="absent",
                )
            else:
                raise AssertionError("Unknown call")
            return dict(
                model=tag, done=True, done_reason="stop", message=dict(content=json.dumps(answer))
            )

        with (
            TemporaryDirectory() as td,
            patch.object(study, "source_cases", return_value=case),
            patch.object(offline, "available_gib", return_value=21),
            patch.object(offline, "check_route"),
            patch.object(offline.client, "_request", side_effect=fake_http) as http,
        ):
            root = Path(td)
            study.snapshot(root, "protocol", study.CONFIG)
            bus = offline.LocalStudy(root, study.CONFIG)
            for name, (tag, _) in study.ROLES.items():
                route = dict(tag=tag, digest=study.PINS[tag])
                output = (
                    study.generation(bus, route, name, case)
                    if name in ("curate", "salvage", "control")
                    else study.review_stage(bus, route, name, case)
                )
                study.snapshot(root, name, output)
            self.assertGreater(len(bus.verify()), 8)
            count = http.call_count
            http.side_effect = AssertionError("Replay must be offline")
            result = results.analysis(root)
            self.assertEqual(http.call_count, count)
            self.assertEqual(result["summary"]["recoveries"], 0)
            self.assertEqual(result["summary"]["counts"]["FD"]["material"]["A"], 1)
            self.assertEqual(result["strict_complete_ballots"], result["summary"])
            self.assertEqual(result["pending"], 0)
            self.assertFalse(result["promotion"])


class GateTests(TestCase):
    def setUp(self):
        from scripts import prose_proxy_gates as gates

        self.g = gates
        self.panel = [
            dict(
                component="group" + str(i),
                split="new_development",
                draft_words=[500, 750, 1100][i % 3],
                prefix_words=1000,
                consent=True,
                held_apart=True,
                lineage_checked=True,
                ai_assisted=True,
                real_prefix=True,
                protected_site=True,
                opportunity=True,
            )
            for i in range(24)
        ]
        self.controls = [
            dict(
                family=str(i),
                setting=j,
                kind=k,
                action={"hard": "block", "ambiguous": "review"}.get(k, "allow"),
                localized=k == "hard",
                elapsed=0.01,
            )
            for i in range(12)
            for j in range(2)
            for k in ("hard", "benign", "ambiguous", "identity")
        ]
        self.natural = [
            dict(group=str(i), independent=True, stratum=["pass", "reject", "small"][i % 3])
            for i in range(24)
        ]

    def test_advance_requires_actual_mechanism(self):
        b = self.g.decide_b(
            self.controls,
            self.natural,
            mechanism="verification",
            automatic=True,
            benefit=True,
            extra_recoveries=2,
        )
        self.assertFalse(self.g.eligibility_c(b, self.panel)["eligible_to_preflight"])

    def test_protection(self):
        def check():
            return self.g.decide_b(
                self.controls,
                self.natural,
                mechanism="closed",
                automatic=True,
                benefit=True,
                extra_recoveries=2,
            )

        self.assertTrue(check()["admit_contextual_trial"])
        self.controls[0]["action"] = "allow"
        self.assertFalse(check()["admit_contextual_trial"])
        self.controls[0]["action"] = "block"
        self.natural[0]["group"] = "1"
        self.assertFalse(check()["admit_contextual_trial"])

    def test_missing_rights_and_wrong_phase(self):
        phase = {"admit_contextual_trial": True}
        self.assertTrue(self.g.eligibility_c(phase, self.panel)["eligible_to_preflight"])
        self.panel[0]["consent"] = False
        self.panel[1]["split"] = "confirmation"
        self.panel[2]["prefix_words"] = 0
        self.assertEqual(self.g.eligibility_c(phase, self.panel)["missing"], [1, 1, 1])
        with self.assertRaises(ValueError):
            self.g.eligibility_c(phase, self.panel * 4)

    def test_dispute_requires_two_different_cases(self):
        pair = {"material": "T", "local": "T"}
        rows = [
            {
                "case": str(i),
                "control": i < 8,
                "fallback": i < 3,
                "recovery": False,
                "pairs": {k: pair for k in study.CONFIG["reader_pairs"] if k != "HD" or i < 8},
            }
            for i in range(16)
        ]
        one = dict(case="1", old="text", new="rewrite", relation="scope", reason="time")
        self.assertEqual(self.g.decide_a(rows, [one, one])["choose"], "stop")
        self.assertEqual(
            self.g.decide_a(rows, [one, one | {"case": "2"}])["choose"], "verification"
        )
