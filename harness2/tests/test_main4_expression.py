import itertools
import unittest
from functools import lru_cache

from scripts.main4.expression import lcs, supplied_bytes


def oracle(a, b):
    @lru_cache(None)
    def solve(i, j, k):
        if a[i:] == b[j:]:
            return 0
        if not k:
            return 10**9
        options = [
            len(b[j:v].encode()) + solve(u, v, k - 1)
            for u in range(i, len(a) + 1)
            for v in range(j, len(b) + 1)
            if u > i or v > j
        ]
        if i < len(a) and j < len(b) and a[i] == b[j]:
            options.append(solve(i + 1, j + 1, k))
        return min(options)

    return [solve(0, 0, k) for k in (1, 2, 3)]


class Costs(unittest.TestCase):
    def test_exhaustive(self):
        words = ["".join(x) for i in range(4) for x in itertools.product("aé", repeat=i)]
        for a in words:

            def subsequences(s):
                return {
                    "".join(s[i] for i in range(len(s)) if j >> i & 1) for j in range(1 << len(s))
                }

            for b in words:
                self.assertEqual(supplied_bytes(a, b), oracle(a, b))
                self.assertEqual(lcs(a, b), max(map(len, subsequences(a) & subsequences(b))))

    def test_separated(self):
        self.assertEqual(supplied_bytes("a1b1c1z", "aXbYcZz"), [5, 4, 3])
        self.assertEqual(supplied_bytes("a1b1c1z", "abcz"), [2, 1, 0])
