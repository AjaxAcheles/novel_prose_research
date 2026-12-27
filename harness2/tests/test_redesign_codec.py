"""Independent complete-path oracle on toy strings. All development-only."""

import random
from functools import lru_cache
from itertools import product
from unittest import TestCase

from scripts.main4_redesign import codec as c
from scripts.main4_redesign.common import encode, sha, size


def brute(a, b, k):
    @lru_cache(None)
    def dp(i, j, r):
        if a[i:] == b[j:]:
            return 0
        if not r:
            return c.INF
        costs = [
            9 + size(encode("".join(b[j:v]))) - 2 + dp(u, v, r - 1)
            for u in range(i, len(a) + 1)
            for v in range(j, len(b) + 1)
            if u > i or v > j
        ]
        if i < len(a) and j < len(b) and a[i] == b[j]:
            costs.append(dp(i + 1, j + 1, r))
        return min(costs)

    return dp(0, 0, k)


class Costs(TestCase):
    def test_exact_minimum(self):
        values = ["".join(p) for n in range(3) for p in product(["a", "é", "\n", '"'], repeat=n)]
        values += ["A—B.", "a a", "€ 'a'", "🜲\t̊", "e\u0301"]
        for left, right in product(values, repeat=2):
            a, b = c.units(left), c.units(right)
            outcomes = c.bounded(a, b, (1, 2, 3))
            for k, (cost, ops) in outcomes.items():
                self.assertEqual(cost, brute(a, b, 5 if k == "free_count" else int(k)))
                self.assertEqual(c.apply(left, "attached", c.serialize(ops), sha(left)), right)
                self.assertEqual(c.unpack(c.alternate(ops)[0]), ops)
                self.assertEqual(c.unpack(c.alternate(ops)[1], binary=True), ops)

    def test_separated_oracle(self):
        rng = random.Random(937)
        for _ in range(80):
            a, b = (
                [
                    rng.choice(["x" * 16, "y" * 16, "x", "🚘", "\r\n"])
                    for _ in range(rng.randrange(3, 9))
                ]
                for _ in range(2)
            )
            for k, (price, operations) in c.bounded(a, b, (1, 2, 3, 4)).items():
                limit = 9 if k == "free_count" else int(k)
                self.assertEqual(price, brute(a, b, limit))
                self.assertEqual(c.assemble(a, operations), "".join(b))

    def test_source_and_target_binding(self):
        s = "It's 9.\r\nBack?"
        after = "It’s 9.\n\nBack."
        for mode in c.SHAPES:
            _, ops = c.unrestricted(c.units(s, mode), c.units(after, mode))
            text, receipt = c.transaction(s, mode, ops)
            self.assertEqual(text, after)
            self.assertEqual(c.undo(text, receipt), s)
            with self.assertRaises(ValueError):
                c.undo(text + "!", receipt)
            wire = c.serialize(ops)
            self.assertEqual(c.apply(s, mode, wire, sha(s), expected=sha(text)), after)
            with self.assertRaises(ValueError):
                c.apply(s + "!", mode, wire, sha(s))
            with self.assertRaises(ValueError):
                c.apply(s, mode, "", sha(s), expected=sha(after))

    def test_malformed_payload(self):
        s = "A B"
        cases = [
            'fff001""\n',
            '000000"b"\n000001"c"\n',
            '001001"d"\n000001""\n',
            '000000""\n',
            '000001"hi"',
            "000001null\n",
            'zz0001"x"\n',
            '000003"x"\n',
        ]
        for x in cases:
            with self.assertRaises(ValueError):
                c.apply(s, "attached", x, sha(s))
        for binary in [b"\x80", b"\x00\x00\x02!"]:
            with self.assertRaises(ValueError):
                c.unpack(binary, binary=True)

    def test_layout(self):
        for a, b in [
            ("Stop. Then.", "Stop.\n\nThen."),
            ("one two", "one, two!"),
            ("She left.\r\n", "“She left.”\n"),
        ]:
            self.assertEqual(c.apply_layout(a, c.layout(a, b), sha(a)), b)
        self.assertIsNone(c.layout("A B", "B A"))
        with self.assertRaises(ValueError):
            c.apply_layout("a", encode([[0, "b"]]), sha("a"))


class Payloads(TestCase):
    def test_identical_units_against_brute_force(self):
        from scripts.main4_redesign.addresses import payloads

        values = [list(x) for n in range(4) for x in product(("a", "🌟", '"'), repeat=n)]
        for a, b in product(values, repeat=2):

            @lru_cache(None)
            def oracle(i, j, k):
                if a[i:] == b[j:]:
                    return 0
                if not k:
                    return c.INF
                choices = [
                    size("".join(b[j:v])) + oracle(u, v, k - 1)
                    for u in range(i, len(a) + 1)
                    for v in range(j, len(b) + 1)
                    if u > i or v > j
                ]
                if i < len(a) and j < len(b) and a[i] == b[j]:
                    choices.append(oracle(i + 1, j + 1, k))
                return min(choices)

            for k in (1, 2, 3):
                o = payloads(a, b, k)
                self.assertEqual(o["capped"], oracle(0, 0, k))
                self.assertEqual(o["unlimited"], c.payload_floor(a, b))

    def test_neighbor_witness_can_repeat(self):
        from scripts.main4_redesign.addresses import shoulders

        src = c.units("A knock knock knock knock knock.")
        intended = c.Change(2, 1, " pause")
        shifted = c.Change(3, 1, " pause")
        self.assertEqual(shoulders(src, intended), shoulders(src, shifted))
        self.assertNotEqual(c.assemble(src, [intended]), c.assemble(src, [shifted]))

    def test_byte_copy_bound_can_cut_a_utf8_character(self):
        from scripts.main4.expression import lcs
        from scripts.main4_redesign.addresses import payloads

        self.assertEqual(payloads(["é"], ["è"])["unlimited"], 2)
        self.assertEqual(len("è".encode()) - lcs("é".encode(), "è".encode()), 1)
