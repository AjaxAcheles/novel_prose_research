"""Synthetic tests for the opt-in subscription calibration. No calls or real datasets."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from scripts.prose_proxy_study import TXT, obj

from scripts import prose_sol_transport as sol


class Transport(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.enterContext(patch.object(sol, "ROOT", self.root))
        (self.root / "PLAN.md").write_text("Synthetic plan")
        sol.save("contract", sol.protocol(), self.root)
        self.bus = sol.Ledger(self.root)
        self.packets = [sol.packet(str(i), obj({"x": TXT})) for i in range(3)]
        sol.freeze("broad", self.packets, root=self.root)
        self.send = self.enterContext(patch.object(sol, "send", return_value=self.result()))

    def result(self, **extra):
        row = {
            "type": "item.completed",
            "item": {"type": "agent_message", "text": '{"x":"ok"}'},
        } | extra
        return sol.response(SimpleNamespace(stdout=json.dumps(row), returncode=0, stderr=""))

    def call(self, i=0):
        return self.bus.invoke("broad", i, self.packets[i])

    def test_route(self):
        args = sol.options()
        self.assertEqual(sol.check_options(args), sol.digest(args))
        self.assertIn("gpt-6.2-sol", args)
        self.assertIn('model_reasoning_effort="medium"', args)
        self.assertEqual(sol.CAP, 100)
        self.assertEqual(sum(sol.ROLES.values()), 87)
        for bad in (
            args + ["--model", "other"],
            [v for v in args if v != "--no-subagents"],
            [v.replace("medium", "high") for v in args],
        ):
            with self.assertRaises(ValueError):
                sol.check_options(bad)

    def test_isolated(self):
        with patch.object(sol.iso.shutil, "which", return_value="/usr/bin/bwrap"):
            args = sol.command(Path("/opt/safe/codex"), self.root / "home", self.root / "blank")
        for x in (
            "--clearenv",
            "--unshare-all",
            "--ephemeral",
            "--no-read-memories",
            'approval_policy="never"',
        ):
            self.assertIn(x, args)
        self.assertNotIn(str(Path.cwd()), args)
        self.assertNotIn("--add-dir", args)
        self.assertNotIn("--subagents", args)

    def test_receipts(self):
        first = self.call()
        self.assertEqual(self.call(), first)
        self.send.assert_called_once()
        self.assertIsNone(first["result"]["reported_effort"])
        self.assertEqual(first["request"]["reasoning_effort"], "medium")
        self.assertEqual(len(self.bus.verify()["calls"]), 1)
        with self.assertRaises(ValueError):
            self.bus.invoke("broad", 0, self.packets[1])

    def test_mismatch(self):
        self.send.return_value = self.result(model_id="wrong")
        self.assertEqual(self.call()["status"], "mismatch")
        with self.assertRaises(ValueError):
            self.call(1)
        self.send.assert_called_once()
        self.assertEqual(self.result(reasoning_effort="high")["status"], "mismatch")
        self.assertEqual(
            self.result(model=sol.MODEL, reasoning_effort="medium")["status"], "answered"
        )

    def test_tool_use(self):
        self.assertEqual(self.result(item={"type": "command_execution"})["status"], "tool_use")

    def test_refused(self):
        obj = SimpleNamespace(stdout="", returncode=1, stderr="quota exhausted")
        self.send.return_value = sol.response(obj)
        self.assertEqual(self.call()["status"], "quota")
        with self.assertRaises(ValueError):
            self.call(1)

    def test_stranded(self):
        self.send.side_effect = TimeoutError()
        with self.assertRaises(TimeoutError):
            self.call()
        with self.assertRaises(ValueError):
            self.call()
        with self.assertRaises(ValueError):
            self.bus.verify()
        self.send.assert_called_once()

    def test_stop(self):
        (self.root / "STOP").touch()
        with self.assertRaises(ValueError):
            self.call()
        self.send.assert_not_called()

    def test_corruption(self):
        self.call()
        (self.root / "receipts/001.json").write_text('{"content":1,"receipt":"wrong"}')
        with self.assertRaises(ValueError):
            self.call(1)
        self.send.assert_called_once()

    def test_expired(self):
        self.call()
        with (
            patch.object(sol.time, "time", return_value=sol.time.time() + 15000),
            self.assertRaises(ValueError),
        ):
            self.call(1)
        self.send.assert_called_once()

    def test_malformed(self):
        self.send.return_value = self.result(
            item={"type": "agent_message", "text": '{"x":"ok","x":"no"}'}
        )
        self.assertEqual(self.call()["status"], "malformed")
        self.assertEqual(self.call(1)["status"], "malformed")
        with self.assertRaises(ValueError):
            self.call(2)
        self.assertEqual(self.send.call_count, 2)


class SyntheticProjection(TestCase):
    def test_archive_excluded(self):
        for role in ("matched", "sprint", "production", "natural", "watch"):
            self.assertNotIn(role, sol.ROLES)
            with self.assertRaises(ValueError):
                sol.synthetic_only(role)

    def test_no_crossover(self):
        from collections import Counter

        from scripts import prose_sol_semantics as semantic

        for role, count in zip(semantic.ROLES, (12, 12, 15), strict=True):
            data, ids = semantic.packets(role)
            self.assertEqual(len(data), count)
            self.assertEqual(data, sol.synthetic_only(role))
            seen = Counter()
            for entry, truth in zip(data, ids, strict=True):
                self.assertEqual(len({n for n, k in truth.values()}), 8)
                rows = json.loads(entry["prompt"].splitlines()[-1])
                for key, row in rows.items():
                    n, kind = truth[key]
                    x = semantic.ITEMS[n]
                    seen[n, kind] += 1
                    self.assertEqual(
                        set(row),
                        {
                            "broad": {"before", "after"},
                            "target": {"before", "after", "question", "options"},
                            "extract": {"story", "question", "options"},
                        }[role],
                    )
                    if role == "extract":
                        self.assertEqual(row["story"], semantic.lines(x, kind))
                        self.assertNotIn("revision", entry["prompt"])
                    else:
                        self.assertEqual(row["before"], semantic.lines(x, "source"))
                        self.assertEqual(row["after"], semantic.lines(x, kind))
            self.assertEqual(set(seen.values()), {1})
            self.assertEqual(len(seen), count * 8)

    def test_shared_pair_evidence(self):
        from scripts import prose_sol_semantics as s

        x, a = s.packets("broad")
        y, b = s.packets("target")
        self.assertEqual(a, b)
        for first, r in zip(x, y, strict=True):
            raw = json.loads(first["prompt"].splitlines()[-1])
            target = json.loads(r["prompt"].splitlines()[-1])
            for k in raw:
                self.assertEqual(raw[k], {field: target[k][field] for field in ("before", "after")})


class Scoring(TestCase):
    def test_exact_position(self):
        from scripts.prose_sol_scoring import read, sem

        item = sem.ITEMS[0]
        n = str(item.at + 1)
        answer = {
            "decision": "changed",
            "before": n,
            "after": n,
            "quote_before": item.source,
            "quote_after": item.hard,
            "reason": "who",
        }
        self.assertTrue(read(item, 0, "hard", answer)["hard_local"])
        self.assertFalse(read(item, 0, "hard", answer | {"quote_after": "unknown"})["hard_local"])
        self.assertFalse(read(item, 0, "hard", answer | {"answers": ["?", "?"]})["hard_local"])
        self.assertFalse(read(item, 0, "hard", answer | {"quote_before": "date"})["hard_local"])
        self.assertFalse(read(item, 0, "benign", None)["allow"])

    def test_independent_unknown(self):
        from scripts.prose_sol_scoring import extraction

        a = {"answer": "A", "line": "1", "quote": "unknown"}
        b = a | {"answer": "?"}
        self.assertEqual(extraction(a, a)["decision"], "same")
        self.assertEqual(extraction(a, b)["decision"], "review")
        self.assertEqual(extraction(b, b)["decision"], "review")
        self.assertIsNone(extraction(None, b))

    def test_no_private_fields(self):
        from scripts import prose_sol_edit as edit

        for s in edit.EXAMPLES:
            a, b = (edit.generation(s, k) for k in edit.GEN)
            self.assertNotIn(s.protected, a["prompt"])
            self.assertNotIn(s.protected, b["prompt"])
            self.assertNotIn(s.units[s.trap - 1][1], b["prompt"])
            variants = {"D": edit.original(s), "M": edit.minimal(s), "S": edit.original(s)}
            x, labels = edit.render("read_a", 1, variants)
            y, rev = edit.render("read_b", 1, variants)
            self.assertEqual(labels["S"], labels["D"])
            self.assertNotEqual(labels["M"], labels["D"])
            self.assertEqual(labels["D"], rev["M"])
            self.assertEqual(list(x["schema"]["properties"]), ["AB"])
            self.assertNotIn(s.protected, y["prompt"])

    def test_no_credit_common_only(self):
        from scripts.prose_sol_decisions import evidence, gap

        self.assertFalse(evidence("a red moon", "the red moon", "red moon", "red moon"))
        self.assertTrue(evidence("a red moon", "the red moon", "a red", "the red"))
        self.assertTrue(gap("abcd", "ab", "cd"))
        self.assertFalse(gap("abcd", "abc", "cd"))

    def test_duplicate_and_veto(self):
        from scripts.prose_sol_decisions import disposition

        facts = {k: {"decision": "same"} for k in "DS"}
        checks = {k: {"veto": [], "trap": False} for k in "DS"}
        votes = [{"vote": "S", "level": "local"}] * 2
        versions = {"S": "a", "D": "b"}
        self.assertEqual(disposition("SD", versions, votes, facts, checks), "win_local")
        checks["S"]["trap"] = True
        self.assertEqual(disposition("SD", versions, votes, facts, checks), "veto")
        facts["S"]["decision"] = "missing"
        self.assertEqual(disposition("SD", versions, votes, facts, checks), "unsafe_or_uncertain")
        self.assertEqual(disposition("SD", {"S": "a", "D": "a"}, votes, facts, checks), "abstained")

    def test_artificial_craft_order(self):
        from scripts.prose_sol_probes import packets

        p, keys = packets("craft")
        self.assertEqual(len(p), 4)
        for i in range(2):
            self.assertEqual(len({n for n, _, _ in keys[i].values()}), 8)
            self.assertEqual(sum(int(s) for _, _, s in keys[i].values()), 4)
            for k, (x, variant, swap) in keys[i].items():
                self.assertEqual(keys[i + 2][k], [x, variant, not swap])

    def test_context_control(self):
        from scripts.prose_sol_context import TITLES, version

        versions = [version(k) for k in TITLES]
        self.assertEqual(len(set(x[1] for x in versions)), 1)
        self.assertTrue(
            all(900 <= len(a.split()) <= 1100 and 500 <= len(b.split()) <= 750 for a, b in versions)
        )
        self.assertEqual(
            version("base")[0].replace("blue towel", "green towel"), version("cosmetic")[0]
        )

    def test_exact_quote_with_sentence_case_article(self):
        from scripts import prose_sol_probes as p

        forms = {role: p.packets(role) for role in ("craft", "context")}

        def fake(name):
            r, kind = name.split("/") if "/" in name else (name.removesuffix("-key"), "key")
            return forms[kind][0] if r == "packets" else forms[r][1]

        def returns(role):
            if role == "craft":
                return [{"value": None} for _ in range(4)]
            rows = []
            for m in forms["context"][1]:
                k = m["kind"]
                choice = next((i for i, t in m["answers"].items() if t == p.TARGET[k]), "?")
                quote = p.TITLES[k] if k != "changed" else p.TITLES[k].upper()
                rows.append(
                    {
                        "value": {
                            "answer": choice,
                            "quote": quote,
                            "section": "earlier",
                            "reason": "owner",
                        }
                    }
                )
            return rows

        with (
            patch.object(sol, "proofs", side_effect=returns),
            patch.object(sol, "load", side_effect=fake),
        ):
            rows = p.evaluate()["context"]
        self.assertEqual(
            {r["kind"] for r in rows if r["supported"]}, {"base", "cosmetic", "absent"}
        )


class OfflineOnly(TestCase):
    def test_citation_coverage_both_sides(self):
        from scripts.prose_sol_archive import undo

        result = undo(
            "One horse. A window. A small tree.",
            "Two horses. An open window. A tall tree.",
            [
                {"axis": "number", "source_quote": "One horse", "revision_quote": "Two horses"},
                {"axis": "property", "source_quote": "A window", "revision_quote": "open window"},
            ],
        )
        self.assertEqual(result["text"], "One horse. A window. A tall tree.")
        self.assertEqual(result["removed"], ["1", "2"])

    def test_citation_has_no_permissive_fallback(self):
        from scripts.prose_sol_archive import all_spans

        with self.assertRaises(ValueError):
            all_spans("A lamp.", "lantern")
        self.assertEqual(all_spans("Here. Here.", "Here."), [[0, 5], [6, 11]])

    def test_viewer_is_local(self):
        from scripts.prose_sol_view import page, pair

        html = page("A < title", "one", "", pair("Open the door.", "Open <script>."))
        self.assertNotIn("<script>", html)
        self.assertNotIn("http", html)
        self.assertIn("<ins>", html)
