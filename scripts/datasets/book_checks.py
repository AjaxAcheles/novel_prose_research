"""Review work identities against the actual clean inventory. No raw text exports."""
import csv
import hashlib
import io
import json
import re
import unicodedata
import zipfile
from pathlib import Path

from .overlap import PROJECT
from .registry import require
from .acquire_portfolio import save


def work(title, author):
    def norm(value):
        return re.findall('[a-z0-9]+', unicodedata.normalize('NFKD', value.casefold()))
    return tuple(norm(title)), tuple(sorted(norm(author)))


def catalog():
    books, ids, works = set(), set(), set()
    for path in ("references/manifest.json", "runs/reference-expansion/v1/registry.json",
                 "runs/reference-expansion/v2-staging/registry.json"):
        folder = (PROJECT / path).parent
        clean = {hashlib.sha256(p.read_bytes()).hexdigest() for p in (folder / "clean_txt").rglob("*.txt")}
        for book in json.loads((PROJECT / path).read_text())["books"]:
            if book.get("clean_sha256") not in clean:
                continue
            books.add(book["clean_sha256"])
            works.add(work(book["title"], book["author"]))
            ids.update(re.findall(r"gutenberg\.org/(?:ebooks|cache/epub|files)/(\d+)", json.dumps(book)))
    require(len(books) == 103, "changed clean book catalog")
    return ids, works


def check(root, source, entry):
    ids, works = catalog()
    path = next(root / f["path"] for f in entry["files"].values() if f["path"].endswith(".zip"))
    with zipfile.ZipFile(path) as z:
        if source == "litbank":
            readme = z.read(z.namelist()[0] + "README.md").decode()
            rows = [(i, work(t, a)) for i, a, t in
                    re.findall(r"^\|(\d+)\|[^|]*\|([^|]*)\|([^|]*)\|", readme, re.M)]
            layers = []
            for layer in ("entities/brat", "coref/brat", "quotations/tsv"):
                layers.append({Path(n).stem for n in z.namelist() if f"/{layer}/" in n and n.endswith(".ann")})
            require(layers[0] == layers[1] == layers[2] and len(layers[0]) == 100, "layer mismatch")
            require({i for i, _ in rows} == {n.split("_")[0] for n in layers[0]}, "work metadata mismatch")
            checked = mismatch = 0
            for n in z.namelist():
                if "/quotations/tsv/" not in n or not n.endswith(".ann"):
                    continue
                sentences = [s.split() for s in z.read(n[:-4]+".txt").decode().splitlines()]
                for line in z.read(n).decode().splitlines():
                    if not line.startswith("QUOTE\t"):
                        continue
                    fields = line.split("\t")
                    a,b,c,d = map(int, fields[2:6])
                    tokens = [word for i in range(a,c+1) for word in
                              sentences[i][b if i == a else 0:d+1 if i == c else None]]
                    checked += 1
                    mismatch += tokens != fields[6].split()
            stats = {"matched_layer_ids": len(layers[0]), "quotes_checked": checked, "quote_mismatch": mismatch}
        else:
            name = next(n for n in z.namelist() if n.endswith("/data/books/gutenberg.csv"))
            with z.open(name) as stream:
                rows = [(r["book_name"], work(r["title"], r["author"]))
                        for r in csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8-sig"))]
            stats = {}
        by_id = {i for i,_ in rows if i in ids}
        by_work = {i for i,w in rows if w in works}
        save(root / (source + "-excluded.json"), sorted(by_id | by_work))
        return dict(stats, gutenberg_matches=len(by_id), title_author_matches=len(by_work),
                    excluded_books=len(by_id | by_work))
