"""Build once from the complete clean book corpus, independent of any scene split."""

import hashlib
import json
import re

from scripts.prose_common import ROOT
from scripts.research_cases import local

MANIFEST = "73a8769d1fde8dde1deb2a3372390bd209d5d4b5a65e693d32b1052658199e81"
INDEX = "runs/rewrite-research/_history/books-8-v1.bin"
PIN = "00e51fa82bfa1d84de54d65081b128e37daf53fe242f4fcf0a741e8b77fe5c79"


def grams(text):
    tokens = re.findall(r"[^\W_]+", text.casefold())
    for i in range(len(tokens) - 7):
        yield hashlib.sha256(" ".join(tokens[i : i + 8]).encode()).digest()[:16]


def build():

    books = local(ROOT, "references/clean_txt")
    items, pins = set(), {}
    for path in books.glob("*/*.txt"):
        name = str(path.relative_to(books.parent))
        data = local(books.parent, name).read_bytes()
        pins[name] = hashlib.sha256(data).hexdigest()
        items.update(grams(data.decode()))
    if hashlib.sha256(json.dumps(pins, sort_keys=True).encode()).hexdigest() != MANIFEST:
        raise ValueError("Book corpus changed")
    raw = b"".join(sorted(items))
    fingerprint = hashlib.sha256(raw).hexdigest()
    if PIN != fingerprint:
        raise ValueError("Unapproved index")
    with local(ROOT, INDEX).open("xb") as f:
        f.write(raw)
    print(len(items), fingerprint)


class Exclusion:
    def __init__(self, root=ROOT):
        raw = local(root, INDEX).read_bytes()
        if hashlib.sha256(raw).hexdigest() != PIN or not raw or len(raw) % 16:
            raise ValueError("Invalid exclusion index")
        self.raw = raw

    def check(self, value):
        if isinstance(value, dict):
            for key, v in value.items():
                self.check(key)
                self.check(v)
        elif isinstance(value, (list, tuple)):
            for v in value:
                self.check(v)
        elif isinstance(value, str):
            if re.search(
                r"(?i)\b(?:test|dev)/|human_(?:gold|control)|nvapi-|sk_[0-9a-f]{12}|api[_ -]?key", value
            ):
                raise ValueError("Private export")
            for gram in grams(value):
                if self.contains(gram):
                    raise ValueError("Source overlap")
        return value

    def contains(self, gram):
        lo, hi = 0, len(self.raw) // 16
        while lo < hi:
            m = (lo + hi) // 2
            item = self.raw[16 * m : 16 * m + 16]
            if gram == item:
                return True
            if gram < item:
                hi = m
            else:
                lo = m + 1
        return False


if __name__ == "__main__":
    build()
