"""Host-only portfolio compiler. Never walk the benchmark tree. No remote loaders."""
import csv
import gzip
import hashlib
import io
import json
import os
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from scripts.prose_common import ROOT, read_json, write_json
from scripts.research_cases import digest, load_dev, local
from scripts.datasets.book_checks import work
from scripts.sealed_exclusion import Exclusion

DATA = Path("/home/imarg/Downloads/temp/Datasets/harness2-portfolio")
TOOLS = DATA.with_name(DATA.name + "-tools") / "bin/python"
LOCK = ROOT / "scripts/datasets/manifest.json"
BASE = ROOT / "runs/rewrite-research/rd-v1"
SPLIT = BASE / "split"
TOKEN = re.compile(r"[^\W_]+")
GRANTS = {
    "lamp": "screened train/validation only, preference rankings and WQ audit only",
    "helpsteer3": "English general prose edits train only",
    "iterater-doc": "train only, grouped by document",
    "iterater-sent": "train only, grouped by document",
    "paws": "train only, semantic features",
    "antislop": "statistics only",
    "slop-forensics": "lexicon only",
    "wqrm": "local inference",
    "clipper-chapters": "confirmation reservation only",
    "tmas": "excluded (LiteraryTaste train overlap)",
    "squality": "reserved, no fitting",
    "litbank": "reserved, no fitting",
}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(file):
    p = local(DATA, file["path"])
    if p.stat().st_size != file["bytes"] or sha(p) != file["sha256"]:
        raise ValueError("Changed portfolio object " + file["path"])
    return p


def inventory():
    entries = read_json(LOCK)["portfolio_acquisition"]
    for name, e in entries.items():
        if not e["user_authorized"]:
            raise PermissionError(name)
        for f in e["files"].values():
            verify(f)
    return entries


def asset(m, source, filename):
    return local(DATA, m[source]["files"][filename]["path"])


def archive(m, source):
    return zipfile.ZipFile(asset(m, source, next(iter(m[source]["files"]))))


def raw_strings(v):
    if isinstance(v, str):
        yield v
    elif isinstance(v, (list, dict)):
        for item in v.values() if isinstance(v, dict) else v:
            yield from raw_strings(item)


def parquet(path, columns=None):
    import pyarrow.parquet as pq
    for batch in pq.ParquetFile(path).iter_batches(batch_size=128, columns=columns):
        yield from batch.to_pylist()


def taste(m):
    with archive(m, "literarytaste") as z:
        path = next(n for n in z.namelist() if n.endswith("/preference_tasks.csv"))
        with z.open(path) as stream:
            yield from csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8-sig"))


def lamp(m, split):
    return read_json(verify(m["lamp"]["checks"]["exports"][split]))


def eval_documents(m):
    """Yield evaluation texts only to the deny index. Duplicate model CSVs have the same stories."""
    for source in ("lamp", "storysumm", "wpb", "iterater-doc", "iterater-sent", "helpsteer3", "paws",
                   "plagia", "litbench", "constory"):
        print("Checking", source, flush=True)
        if source == "lamp":
            for row in lamp(m, "test"):
                yield source, row
        for name in m[source]["files"]:
            path = asset(m, source, name)
            if source == "lamp" and "preference_ranking/" not in name and not name.endswith("wq_lamp-test.json"):
                continue
            if source in ("iterater-doc", "iterater-sent", "paws", "helpsteer3") and "train" in name:
                continue
            if name.endswith(".parquet"):
                for row in parquet(path):
                    yield source, row
            elif name.endswith(".jsonl.gz"):
                with gzip.open(path) as f:
                    for line in f:
                        yield source, json.loads(line)
            elif name.endswith(".json"):
                if source.startswith("iterater"):
                    with path.open() as f:
                        for line in f:
                            yield source, json.loads(line)
                else:
                    obj = read_json(path)
                    for row in obj.values() if isinstance(obj, dict) else obj:
                        yield source, row
    for row in taste(m):
        yield "literarytaste", row
    for s in ("train", "validation", "test"):
        with verify(m["tmas"]["checks"][s]).open() as f:
            for line in f:
                yield "tmas", json.loads(line)
    for source in ("squality", "slopbench"):
        with archive(m, source) as z:
            for name in z.namelist():
                if name.endswith(".jsonl") and ("v1-2/txt/" in name or source == "slopbench"):
                    with z.open(name) as f:
                        for line in f:
                            yield source, json.loads(line)


def catalog():
    ids, works, books = set(), set(), []
    for name in ("references/manifest.json", "runs/reference-expansion/v1/registry.json",
                 "runs/reference-expansion/v2-staging/registry.json"):
        path = local(ROOT, name)
        for b in read_json(path)["books"]:
            if not b.get("clean_sha256"):
                continue
            ids.update(re.findall(r"gutenberg\.org/(?:ebooks|cache/epub|files)/(\d+)", json.dumps(b)))
            works.add(work(b["title"], b["author"]))
            books.append(b["clean_sha256"])
    return ids, works, set(books)


def references():
    original = read_json(ROOT / "references/manifest.json")["books"]
    records = []
    corpus = {}
    for b in original:
        record = {k: b.get(k) for k in ("book_id", "title", "author", "rights", "genre", "era",
                  "split", "download_status", "raw_path", "preparation_status", "clean_path",
                  "clean_sha256", "clean_word_count", "excerpt_count")}
        records.append(record)
        if b["split"] != "reference_pool":
            continue
        if b["download_status"] == "awaiting_local_epub":
            if local(ROOT / "references", b["raw_path"]).exists() or b.get("clean_path"):
                raise ValueError("Reassess placeholder")
            continue
        p = local(ROOT / "references", b["clean_path"])
        if sha(p) != b["clean_sha256"] or len(b["excerpts"]) != b["excerpt_count"]:
            raise ValueError("Changed reference")
        text = p.read_text()
        for e in b["excerpts"]:
            if not (0 <= e["char_start"] < e["char_end"] <= len(text)):
                raise ValueError("Excerpt outside book")
        corpus[b["book_id"]] = text
    groups = Counter(b["split"] if b["preparation_status"] == "prepared" else b["download_status"] for b in records)
    if groups != dict(reference_pool=26, benchmark_test=2, benchmark_dev=3, awaiting_local_epub=22):
        raise ValueError("Unexpected inventory")
    if len({b["book_id"] for b in records}) != 53 or len({b["clean_sha256"] for b in records if b["clean_sha256"]}) != 31:
        raise ValueError("Duplicate source")
    return records, corpus


def fresh(m, ids, works):
    with archive(m, "clipper-chapters") as z:
        meta = next(n for n in z.namelist() if n.endswith("data/books/gutenberg.csv"))
        prefix = meta.rsplit("/", 1)[0] + "/"
        for row in csv.DictReader(io.TextIOWrapper(z.open(meta), encoding="utf-8-sig")):
            i = row["book_name"]
            if (not i.isdigit() or i in ids or work(row["title"], row["author"]) in works
                    or not row["num_tokens"].isdigit() or not 95000 <= int(row["num_tokens"]) <= 165000):
                continue
            path = prefix + i + ".txt"
            if path not in z.namelist():
                continue
            raw = z.read(path)
            text = raw.decode("utf-8-sig")
            count = len(text.split())
            if 70000 <= count <= 110000:
                yield dict(gutenberg_id=i, title=row["title"], author=row["author"], words=count,
                           member=path, sha256=hashlib.sha256(raw).hexdigest()), text


def inputs(m):
    """Only source-specific projections. No audit fields, private context or hidden labels."""
    for split in ("train", "validation"):
        for i, r in enumerate(lamp(m, split)):
            if r["type"].lower() in ("literary fiction", "fantasy"):
                yield "lamp", split, i, r["preedit"], r["postedit"], r["instruction"]
    for config, field in (("edit", "edited_response"), ("edit_quality", "good_edited_response")):
        with gzip.open(asset(m, "helpsteer3", config + "/train.jsonl.gz")) as file:
            for i, line in enumerate(file):
                r = json.loads(line)
                if r["domain"] != "general" or r["language"] != "english":
                    continue
                a, b = r["original_response"], r[field]
                if not (isinstance(a, str) and isinstance(b, str) and 65 <= len(a.split()) <= 700):
                    continue
                if re.search(r"(?m)^\s*(?:[-*#>•]|\d+[.)])|[<>{}=|`$\\]|https?:|\*\*|\d\s*[+*/]", a+"\n"+b):
                    continue
                yield "helpsteer3", config, i, a, b, " ".join(raw_strings(r["context"]))
    for source, fields in (("iterater-doc", ("before_revision", "after_revision")),
                           ("iterater-sent", ("before_sent", "after_sent"))):
        with asset(m, source, "train.json").open() as f:
            for i, line in enumerate(f):
                r = json.loads(line)
                yield source, "train", i, r[fields[0]], r[fields[1]], str(r["doc_id"])
    for i, r in enumerate(parquet(asset(m, "paws", "labeled_final/train-00000-of-00001.parquet"))):
        yield "paws", str(r["label"]), i, r["sentence1"], r["sentence2"], ""


def norm(text):
    return " ".join(TOKEN.findall(text.casefold()))


def keys(words):
    # One process, in-memory only. Hash collisions exclude a row, never admit it.
    for i in range(len(words)-7):
        yield hash(tuple(words[i:i+8]))


class Separation:
    """Connected components of work IDs, prompts, equal text and shared eight-grams."""
    def __init__(self):
        self.parent = {}
        self.owner = {}
        self.banned = defaultdict(set)
        self.hit = Counter()
        self.mask = defaultdict(set)

    def root(self, i):
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def add(self, i, fields, *, group=""):
        self.parent[i] = i
        for s in fields:
            words = TOKEN.findall(s.casefold())
            for key in [norm(s), *keys(words)]:
                if key == "":
                    continue
                a, b = self.root(i), self.root(self.owner.setdefault(key, i))
                self.parent[max(a,b)] = min(a,b)
        if group:
            a, b = self.root(i), self.root(self.owner.setdefault(("group", norm(group)), i))
            self.parent[max(a,b)] = min(a,b)

    def exclude(self, source, text):
        words = TOKEN.findall(text.casefold())
        hits = {k for k in keys(words) if k in self.owner}
        if len(words) < 5000:
            exact = " ".join(words)
            if exact and exact in self.owner:
                hits.add(exact)
        for k in hits:
            self.banned[self.root(self.owner[k])].add(source)
        self.hit[source] += len(hits)
        return hits


def mask_passages(text, blocked):
    spans = list(TOKEN.finditer(text))
    words = TOKEN.findall(text.casefold())
    if len(spans) != len(words):
        raise ValueError("Token alignment changed")
    remove = set()
    for i,k in enumerate(keys(words)):
        if k in blocked:
            remove.update(range(i,min(len(words),i+8)))
    result = list(text)
    for i in remove:
        a,b = spans[i].span()
        result[a:b] = "▓"*(b-a)
    return "".join(result), len(remove)


def build(dest):
    if os.environ.get("PYTHONHASHSEED") != "0" or dest.exists():
        raise ValueError("Use PYTHONHASHSEED=0 and a fresh release")
    csv.field_size_limit(20_000_000)
    Exclusion()
    m = inventory()
    records, pool = references()
    ids, works, hashes = catalog()
    taste_rows = list(taste(m))
    labels = " ".join(r[k] for r in taste_rows for k in ("text1_id","text2_id"))
    pg = set(re.findall(r"PG(\d+)_", labels))
    tmas = set(re.findall(r"example_(\d+)_train", labels))
    candidates = {}
    titles = {}
    for meta, text in fresh(m, ids | pg, works):
        if any(b["author"] == meta["author"] for b in titles.values()):
            continue
        key = "pg-" + meta["gutenberg_id"]
        candidates[key] = text
        titles[key] = meta
        if len(candidates) == 90:
            break
    batches = []
    for i in range(1,8):
        base = f"Writing_Alignment/preference_ranking/batch{i}/"
        rows = read_json(asset(m, "lamp", base+f"batch{i}.json"))
        fields = set.intersection(*(set(r) for r in rows))
        if not {"Human-Written","preedit","postedit","AI-edited"} <= fields:
            raise ValueError("Changed ranking schema")
        batches.append(dict(path=base, count=len(rows), fields=sorted(fields),
                            rankings={k:len(read_json(asset(m,"lamp",k))) for k in m["lamp"]["files"]
                                      if k.startswith(base) and k.endswith("_rankings.json")}))
    split = Separation()
    pairs = []
    groups = {}
    for source, config, i, a, b, group in inputs(m):
        if not a or not b or norm(a) == norm(b) or min(len(a.split()),len(b.split())) < 8:
            continue
        key = digest([source, config, i, a, b])
        if key in groups:
            raise ValueError("Duplicate record")
        groups[key] = len(pairs)
        split.add(len(pairs), [a,b] + ([group] if group and not source.startswith("iterater") else []), group=group)
        pairs.append(dict(id=key, source=source, config=config, row=i, before=a, after=b))
    print("Index",len(pairs),len(split.owner),flush=True)
    book_keys = {}
    duplicate = defaultdict(list)
    masks = defaultdict(set)
    maximum = defaultdict(Counter)
    hits = defaultdict(Counter)
    for key, text in (pool | candidates).items():
        split.exclude("books", text)
        for k in keys(TOKEN.findall(text.casefold())):
            first = book_keys.setdefault(k, key)
            if first != key and key not in duplicate[k]:
                duplicate[k].append(key)

    def exclude(source, text):
        if len(text)<8:
            return
        found = set()
        words = TOKEN.findall(text.casefold())
        if len(words)<5000:
            exact = " ".join(words)
            if exact in split.owner:
                split.banned[split.root(split.owner[exact])].add(source)
        for k in keys(words):
            if k in split.owner:
                split.banned[split.root(split.owner[k])].add(source)
                split.hit[source] += 1
            if k in book_keys:
                found.add(k)
        local_hits = Counter()
        for k in found:
            for key in [book_keys[k], *duplicate.get(k, ())]:
                if key != source:
                    masks[key].add(k)
                    hits[key][source] += 1
                    local_hits[key] += 1
        for key,n in local_hits.items():
            maximum[key][source] = max(maximum[key][source],n)

    # Only read the books themselves. Neither benchmark split is enumerated.
    seen = set()
    for directory in ("references", "runs/reference-expansion/v1", "runs/reference-expansion/v2-staging"):
        for p in (ROOT/directory/"clean_txt").rglob("*.txt"):
            h = sha(p)
            if h not in hashes:
                raise ValueError("Unregistered book")
            seen.add(h)
            source = next((r["book_id"] for r in records if r["clean_sha256"]==h), "expansion")
            exclude(source,p.read_text())
    if seen != hashes or len(seen)!=103:
        raise ValueError("Changed clean catalog")
    scenes = load_dev(ROOT)
    for scene in scenes.values():
        for field in ("context_before","ai_draft","body"):
            if scene.get(field):
                exclude("exposed", scene[field])
    # Specific disjointness checks apply to finished partitions, not just IDs.
    for key,text in candidates.items():
        exclude(key,text)
    checked = Counter()
    for source, doc in eval_documents(m):
        checked[source] += 1
        for text in set(raw_strings(doc)):
            exclude(source, text)
    print("Deny scan",checked,flush=True)
    selected = []
    rejected = {}
    for key in sorted(titles,key=lambda k:(not 80000<=titles[k]["words"]<=100000,len(masks[k]))):
        meta = titles[key]
        # Each evaluation document gets a separate comparison. Remove even
        # incidental hits from the actual confirmation window. Never fit the book.
        conflicts = {name:n for name,n in maximum[key].items()
                     if n >= (40 if name in pool or name in candidates or name=="expansion" else 3)}
        matches = list(TOKEN.finditer(candidates[key]))
        gram_keys = keys(TOKEN.findall(candidates[key].casefold()))
        blocked = [i for i,k in enumerate(gram_keys) if k in masks[key]]
        longest = 0
        for pos,i in enumerate(blocked):
            longest = longest+1 if pos and i==blocked[pos-1]+1 else 1
            if longest >= 16:
                conflicts["contiguous"] = longest
        if conflicts:
            rejected[key] = conflicts
            continue
        windows = [[matches[a+8].end(),matches[b].start()]
                   for a,b in zip([-1]+blocked,blocked+[len(matches)-1]) if b-a>=2800]
        if not windows:
            rejected[key]={"no_clean_window":len(blocked)}
            continue
        selected.append(dict(meta, book=key, excluded_positions=len(blocked), windows=windows))
        if len(selected)==12:
            break
    print("Eligible",len(selected),flush=True)
    out = dest.with_name(dest.name + ".v3-building")
    out.mkdir(parents=True,exist_ok=False)
    usage = Counter()
    exclusions = Counter()
    counts = defaultdict(Counter)
    components = {split.root(i):"fit" for i,r in enumerate(pairs) if r["source"]=="paws"}
    for i,row in enumerate(pairs):
        root = split.root(i)
        source = row["source"]
        if root in split.banned:
            exclusions[source]+=1
            continue
        ticket = int(pairs[root]["id"][:8],16)%10
        role = "fit" if source=="paws" or ticket<5 else "explore" if ticket<8 else "confirm"
        role = components.setdefault(root,role)
        row.update(role=role, component=pairs[root]["id"])
        usage[role]+=1
        counts[source][role]+=1
    for role in usage:
        write_json(out / (role+".json"), [r for r in pairs if r.get("role")==role])
    for r in records:
        key = r["book_id"]
        if key in pool:
            text, masked = mask_passages(pool[key], masks[key])
            path = out/"reference_pool"/(key+".txt")
            path.parent.mkdir(exist_ok=True)
            path.write_text(text)
            r.update(masked_tokens=masked,active_sha256=sha(path))
    write_json(out/"books.json",selected)
    write_json(out/"split.json",dict(
        manifest_sha256=sha(LOCK), reference_manifest=sha(ROOT/"references/manifest.json"),
        verified_objects=sum(len(e["files"]) for e in m.values()), portfolio_root=str(DATA),
        portfolio={s:dict(revision=e.get("revision"), policy=e["usage_policy"],
            use="audit-only" if e["usage_policy"]=="eval-only" else GRANTS.get(s,"excluded"),
            user_authorized=e["user_authorized"], license=e.get("upstream_license"),
            paths=[f["path"] for f in e["files"].values()], overlap=e.get("overlap")) for s,e in m.items()},
        inventory=records, dev=len(scenes), sealed_declared=8, local_clean=len(seen),
        lamp_rankings=batches, literarytaste_pg=len(pg), literarytaste_reference=sorted(pg & ids),
        tmas_train_overlap=len(tmas), evaluation_documents=checked, selected=len(selected),
        hits=hits, maximum=maximum, rejected_books=rejected, usage=usage, exclusions=exclusions, sources=counts, fit_hits=split.hit,
        compiler=sha(Path(__file__))))
    files = {str(p.relative_to(out)):sha(p) for p in sorted(out.rglob("*")) if p.is_file()}
    write_json(out/"lock.json",files)
    if len(selected)!=12:
        raise ValueError("Insufficient clean book candidates")
    out.rename(dest)
    print("Lock", digest(files), counts)


if __name__=="__main__":
    build(SPLIT)
