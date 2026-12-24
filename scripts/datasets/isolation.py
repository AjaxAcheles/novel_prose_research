"""Host-only policy. No remote processing or training grants in release zero."""
import hashlib
import re
from collections import defaultdict

from .registry import require


def fingerprint(text):
    return hashlib.sha256(text.encode()).hexdigest()


def tokens(text):
    return re.findall(r"\w+", text.casefold())


def authorize(record_id, index, purpose, destination):
    # index is the trusted, verified host catalog. Never accept caller-supplied labels.
    pending = [record_id]
    seen = set()
    while pending:
        key = pending.pop()
        if key in seen:
            continue
        row = index[key]
        if (row["partition"] != "eval" or row["source"] not in ("lamp", "wpb")
                or purpose != "audit" or destination != "local"):
            raise PermissionError("use denied by source or ancestor")
        pending.extend(row["parents"])
        seen.add(key)
    return {field: index[record_id][field] for field in ("id", "source", "partition", "group")}


def group(rows):
    roots = {}
    owners = {}
    pairs = defaultdict(set)

    def root(key):
        while roots[key] != key:
            roots[key] = roots[roots[key]]
            key = roots[key]
        return key

    for row in rows:
        key = row["id"]
        require(key not in roots, "duplicate upstream ID")
        roots[key] = key
        sides = [fingerprint(" ".join(tokens(text))) for text in row["sides"]]
        pairs[(row["source"], *sorted(sides))].add(sides[row["preference"]])
        links = [("text", value) for value in sides]
        for field in ("prompt", "writer", "author", "work", "gutenberg_id", "context", "prompt_id"):
            value = row.get(field)
            if value:
                links.append((field, " ".join(tokens(str(value)))))
        for link in links:
            a, b = sorted((root(key), root(owners.setdefault(link, key))))
            roots[b] = a
    partitions = defaultdict(set)
    for row in rows:
        row["group"] = root(row["id"])
        partitions[row["group"]].add(row["partition"])
    require(all(len(values) == 1 for values in partitions.values()), "cross-split group")
    return {"groups": len(partitions), "pairs": len(pairs),
            "conflicting_preferences": sum(len(v) > 1 for v in pairs.values())}


def audit_view(root, purpose, destination):
    """Reverify the entire release before exposing an allowlisted local view."""
    from .ingest import build, digest, private_store
    import json

    if (purpose, destination) != ("audit", "local"):
        raise PermissionError("no approved view")
    verified = build(root, verify=True)
    with private_store(root):
        path = root / verified["release"] / "eval.jsonl"
        require(digest(path) == verified["files"]["eval.jsonl"], "view changed after verification")
        with path.open(encoding="utf8") as stream:
            index = {row["id"]: row for row in map(json.loads, stream)}
        return [authorize(key, index, purpose, destination) for key in index]
