"""Host-only, opt-in local successor to the release-zero source allowlist.

The historical manifest, release and evaluator are immutable. Build *one* index over all
sources before projecting a subset. Never mount the index, truth or source root in a worker.
"""

from __future__ import annotations

import os
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path

from scripts.datasets.isolation import fingerprint
from scripts.main4.common import encode, require
from scripts.research_split import ROOT, norm

VERSION = "local-research-groups-1"
# Dec 31 owner grant, separate from all previous provenance and from dispatch authority.
GRANT = "owner-2026-12-31-local-downloaded-research"
PURPOSES = {
    "development": {"fit", "propose", "develop", "replay"},
    "calibration": {"calibrate", "replay"},
    "selection": {"select"},
    "audit": {"audit"},
}
EXPOSURE = ("indexed", "diagnostic", "used", "reserved", "blocked")


def token(value):
    return sha256(encode(value).encode()).hexdigest()


@dataclass(frozen=True, repr=False, slots=True)
class Sample:
    source: str
    task: str
    part: str  # upstream only, not an instruction
    locator: str
    texts: tuple[str, ...]
    truth: object = field(default=None, repr=False)
    prompt: str = ""
    links: tuple[str, ...] = ()
    exposure: str = "used"

    @property
    def key(self):
        return token((self.source, self.task, self.part, self.locator))

    @property
    def binding(self):
        return token((self.key, self.texts, self.prompt, self.truth, self.links, self.exposure))


@dataclass(frozen=True, slots=True)
class Entry:
    binding: str
    group: str
    partition: str
    exposure: str
    duplicate: bool


class Index:
    """Union work, parent, prompt and exact passage links before making any assignment."""

    def __init__(self, records):
        roots, anchors, seen, pieces, duplicates = {}, {}, {}, {}, set()
        self.counts, self.parts = Counter(), Counter()

        def root(k):
            while k != roots[k]:
                roots[k] = roots[roots[k]]
                k = roots[k]
            return k

        def union(a, b):
            a, b = sorted((root(a), root(b)))
            roots[b] = a

        for r in records:
            k = r.key
            require(
                k not in roots and r.exposure in EXPOSURE, "Duplicate locator or unknown exposure"
            )
            require(
                r.texts and all(isinstance(t, str) and t.strip() for t in r.texts), "Empty record"
            )
            roots[k] = k
            self.parts[r.source, r.task, r.part] += 1
            fragments = []
            links = set()
            for text in r.texts:
                normalized = norm(text)
                fragments.append(fingerprint(normalized or text))
                # Join substantial embedded copies/sibling excerpts without linking
                # unrelated works on boilerplate opening words alone.
                if len(normalized) > 300 and r.task not in {"catalogue", "reservation"}:
                    for window in (normalized[:200], normalized[-200:]):
                        links.add(fingerprint("passage:" + window))
            links.update(fragments)
            if r.prompt.strip():
                links.add(fingerprint(norm(r.prompt)))
            for link in r.links:
                require(link.strip(), "Empty link")
                links.add(link[8:] if link.startswith("content:") else fingerprint("id:" + link))
            for link in links:
                union(k, anchors.setdefault(link, k))
            # Reversed mirrors count once within a task. Distinct votes are pooled upstream.
            duplicate = token((r.task, sorted(fragments)))
            if duplicate in seen:
                duplicates.add(k)
            seen[duplicate] = k
            pieces[k] = (r.source, r.task, r.binding, EXPOSURE.index(r.exposure))
        require(pieces, "Empty portfolio")
        del anchors, seen
        owners, flags = defaultdict(set), defaultdict(int)
        for k, (s, _, _, rank) in pieces.items():
            g = root(k)
            owners[g].add(s)
            flags[g] = max(flags[g], rank)
        self.entries = {}
        self.groups = Counter()
        self.overlaps = Counter()
        for g, names in owners.items():
            self.groups[self._partition(g, flags[g])] += 1
            for s in names:
                for t in names:
                    if t > s:
                        self.overlaps[s, t] += 1
        for k, (source, task, binding, _) in pieces.items():
            g = root(k)
            part = self._partition(g, flags[g])
            dup = k in duplicates
            self.entries[k] = Entry(binding, g, part, EXPOSURE[flags[g]], dup)
            self.counts[source, task, "duplicate" if dup else part] += 1
        self.digest = token(
            [
                VERSION,
                GRANT,
                sorted(
                    (k, e.binding, e.group, e.partition, e.duplicate, e.exposure)
                    for k, e in self.entries.items()
                ),
            ]
        )

    @staticmethod
    def _partition(group, rank):
        # A spent, ambiguous or reserved relative takes precedence over a new record.
        if rank >= 2:
            return ("development", "reserved", "blocked")[rank - 2]
        bucket = int(fingerprint(VERSION + group)[:8], 16) % 100
        if rank == 1:
            return "development" if bucket < 25 else "calibration"
        return (
            "development"
            if bucket < 50
            else "calibration"
            if bucket < 70
            else "selection"
            if bucket < 85
            else "audit"
        )

    def check(self, record, purpose, destination="local"):
        e = self.entries.get(record.key)
        if (
            destination != "local"
            or e is None
            or e.duplicate
            or purpose not in PURPOSES.get(e.partition, set())
            or record.binding != e.binding
        ):
            raise PermissionError("Unavailable record, changed content or prohibited use")
        return e

    def rows(self, records, purpose, *, task, destination="local"):
        """Trusted host only. Worker projections are made separately. Never silently return zero."""
        if purpose == "audit":
            raise PermissionError("Audit requires an exclusive reservation")
        result, seen = [], set()
        for r in records:
            if r.task != task:
                continue
            e = self.entries[r.key]
            require(r.key not in seen and e.binding == r.binding, "Repeated or modified input")
            seen.add(r.key)
            if purpose in PURPOSES.get(e.partition, set()) and not e.duplicate:
                result.append((self.check(r, purpose, destination), r))
        require(result, "Empty requested task or partition")
        return result

    def project(self, record, purpose, actor, *, destination="local"):
        """Local allowlist. No answers, locators or variants visible to a proposer or editor."""
        self.check(record, purpose, destination)
        if purpose == "audit" or actor not in {"proposer", "editor", "judge"}:
            raise PermissionError("Invalid actor or unreleased audit")
        if actor == "proposer":
            require(purpose == "propose", "No selection data to proposers")
            return {"task": record.task, "lengths": sorted(len(t.split()) for t in record.texts)}
        if actor == "editor":
            require(purpose in {"develop", "select"} and record.task in EDITS, "No editable source")
            return {"ai_draft": record.texts[0]}
        require(purpose in {"calibrate", "select", "replay"}, "No reader grant")
        return blind(record)

    def audit(self, records, root: Path, *, rubric, expected, judge):
        """Host-only, one charge per group even on failure. Judge sees only orders.
        The caller must use an isolated evaluator and a stable private study root.
        No author, selection code or model receives host truth or scored feedback.
        """
        require(rubric and self.digest == expected and records, "Unbound audit")
        private(root)
        require(root == getattr(self, "archive_root", root), "Keep the original exposure register")
        groups = set()
        prepared = []
        for r in records:
            e = self.check(r, "audit")
            require(e.group not in groups, "Duplicate audit group")
            prepared.append(blind(r))
            groups.add(e.group)
        with (root / "audit.lock").open("xb") as f:
            f.write(encode([VERSION, self.digest, rubric, sorted(groups)]).encode())
            f.flush()
            os.fsync(f.fileno())
        # A host scorer may join these private answers to its own key. No label back channel.
        return [tuple(judge(x) for x in orders) for orders in prepared]


EDITS = {"ranked", "professional", "general-edit", "document-edit", "sentence-edit"}


def blind(record):
    # Project only role inputs. No task, model, verdict, choice or source ID is serialized.
    texts = record.texts
    extra = {}
    if record.task == "ranked":
        require(len(texts) == 3, "Missing sibling")
        texts = texts[:2]
    elif record.task == "edit-quality":
        require(len(texts) == 3, "Missing alternatives")
        extra = {"ai_draft": texts[0]}
        texts = texts[1:]
    elif record.task == "summary":
        return [dict(story=texts[0], summary=texts[1])]
    elif record.task in {
        "consistency-probe",
        "stock-probe",
        "unlabelled",
        "annotated-work",
        "reference-summary",
        "continuation",
    }:
        return [dict(passage=texts[0])]
    elif record.task in {"prior", "lineage", "reservation", "catalogue", "wq-derived", "partial"}:
        raise PermissionError("Host linkage only")
    require(len(texts) == 2 and texts[0] != texts[1], "Need distinct pair")
    a, b = texts
    if int(record.key[-1], 16) % 2:
        a, b = b, a
    prompt = (
        {"prompt": record.prompt}
        if record.prompt and record.task in {"response", "story-pair"}
        else {}
    )
    return [{"A": x, "B": y, **prompt, **extra} for x, y in ((a, b), (b, a))]


def private(path):
    require(
        path.is_absolute()
        and path.is_dir()
        and path.resolve() == path
        and not path.is_relative_to(ROOT)
        and path.stat().st_uid == os.getuid()
        and not path.stat().st_mode & 0o077,
        "Private local directory required",
    )
