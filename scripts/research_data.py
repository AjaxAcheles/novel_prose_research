"""Trusted release verifier. Never mount the host release root in a candidate."""

from collections import Counter

from scripts.prose_common import ROOT, read_json
from scripts.research_cases import digest, local
from scripts.research_split import SPLIT, LOCK, sha, norm, keys

PIN = "78d94dcf691256e48b921b3da50307c22d9f452134b402c08660c89852ceabd7"


def verify_release(root=SPLIT, *, pin=PIN):
    lock = read_json(local(root, "lock.json"))
    if not pin or digest(lock) != pin:
        raise ValueError("Unapproved split")
    for name, expected in lock.items():
        path = local(root, name)
        if not path.is_file() or sha(path) != expected:
            raise ValueError("Changed role or source")
    data = read_json(root / "split.json")
    if data["manifest_sha256"] != sha(LOCK):
        raise ValueError("Changed dataset identities")
    if data["reference_manifest"] != sha(local(ROOT,"references/manifest.json")):
        raise ValueError("Changed book catalog")
    pool = {
        r["book_id"]
        for r in data["inventory"]
        if r["split"] == "reference_pool" and r["preparation_status"] == "prepared"
    }
    books = read_json(root / "books.json")
    if (
        len(pool) != 26
        or len(books) != 12
        or len({b["book"] for b in books}) != 12
        or {r["book_id"] for r in data["inventory"]}.intersection(b["book"] for b in books)
    ):
        raise ValueError("Book overlap")
    expected = {"split.json", "books.json", "fit.json", "explore.json", "confirm.json"}
    expected.update(f"reference_pool/{name}.txt" for name in pool)
    if set(lock) != expected:
        raise ValueError("Unexpected release member")
    return data


def checked_file(name, root=SPLIT):
    lock = read_json(local(root, "lock.json"))
    if digest(lock) != PIN or name not in lock:
        raise ValueError("Unapproved resource")
    p = local(root, name)
    if sha(p) != lock[name]:
        raise ValueError("Resource drift")
    return p


def pairs(role, source=None):
    if role not in ("fit", "explore", "confirm"):
        raise ValueError("Unknown role")
    for row in read_json(checked_file(role + ".json")):
        if row["role"] != role or row["source"] not in (
            "lamp",
            "iterater-doc",
            "iterater-sent",
            "paws",
            "helpsteer3",
        ):
            raise ValueError("Unexpected edit source")
        if source is None or source == row["source"]:
            yield row


def verify_separation():
    data = verify_release()
    seen = {}
    counts = Counter()
    for role in ("fit", "explore", "confirm"):
        for row in pairs(role):
            counts[role] += 1
            for key in [row["component"], row["id"]]:
                if seen.setdefault(key, role) != role:
                    raise ValueError("Component crossed split")
            for side in ("before", "after"):
                text = norm(row[side])
                for key in keys(text.split()):
                    if seen.setdefault(key, role) != role:
                        raise ValueError("Shared eight-gram across active pools")
    if dict(counts) != data["usage"]:
        raise ValueError("Unexpected split counts")
    return counts


if __name__ == "__main__":
    print(verify_separation())


def panel(source, *, explore_only=False):
    """Track A. Use just one representative per grouped task. No human rewrite in the scene."""
    if source not in ("lamp", "helpsteer3", "iterater-doc", "iterater-sent"):
        raise ValueError("Unapproved real edits")
    scenes = {}
    panels = {"explore": [], "confirm": []}
    used = set()
    for role in (("explore",) if explore_only else panels):
        for row in pairs(role, source):
            n = len(row["before"].split())
            if row["component"] in used or not 50 <= n <= 1400:
                continue
            used.add(row["component"])
            # One exposure claim per connected component, including across corpora.
            key = "dev/edit-" + row["component"]
            panels[role].append(key)
            scenes[key] = dict(
                ai_draft=row["before"],
                context_before="",
                revision=row["id"],
                tier="poor",
                control=False,
                unavailable=False,
                book=row["component"],
                genre="literary-fiction" if source == "lamp" else "",
            )
    # Synthetic protected check; no gold identity leaves the host.
    scenes["dev/protected"] = dict(ai_draft="A bell rang.", control=True, unavailable=True)
    return scenes, panels["explore"], panels["confirm"]
