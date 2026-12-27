"""Pairwise, delivered-text research meter. No model client or automatic provenance."""

from collections import Counter
from dataclasses import asdict, dataclass
from itertools import combinations

from scripts.main4 import forms as form
from scripts.main4.alignment import atoms, overlap
from scripts.main4_redesign.common import encode, require, sha
from scripts.main4_redesign.permissions import Review, disposition

CHANGE = form.obj(a=form.TXT, b=form.TXT, effect=form.TXT)
READ = form.obj(
    ticket=form.TXT,
    choice=form.enum("A", "B", "equal", "unable"),
    confidence=form.enum("low", "medium", "high"),
    extent=form.enum("line", "scene", "unclear"),
    offset=form.enum("none", "cost", "unsure"),
    evidence=form.seq(CHANGE),
)
FINDING = form.obj(
    item=form.TXT,
    source_quote=form.TXT,
    new_quote=form.TXT,
    state=form.enum(
        "preserved",
        "rephrased",
        "moved_verified",
        "elsewhere",
        "duplicate",
        "implicit",
        "lost",
        "texture",
        "wrong_holder",
        "invention",
        "contradiction",
        "hardened",
        "reveal",
        "changed_scope",
        "unresolved",
    ),
    account=form.TXT,
)
SAFETY = form.obj(
    ticket=form.TXT,
    observations=form.seq(FINDING),
    other_risk=form.enum("none", "harm", "unsure", "input_conflict"),
    other_account=form.TXT,
)
READ_TASK = (
    "Read two continuations of the same passage without assuming which was written first. "
    "Which belongs in this book? Equal and unable are different. State your confidence, "
    "whether the benefit is local or felt across the scene, and any cost of the preferred text. "
    "For a preference identify one or two actual changes. Copy a short unique excerpt from "
    "each side per effect and describe the difference it made. For a cut cite the surviving "
    "neighbor. A scene-wide effect needs evidence in two separated places. No assumptions "
    "about the writer. Quotes at most 180 characters, each reason at most 240."
)
CHECK_TASK = (
    "Check this continuation against the draft, preceding prose, supplied requirements and locks. "
    "Check every listed relationship once. Quote exact short evidence from the draft and the candidate, "
    "using the nearest surviving words on omissions. Search the whole text for moved information before "
    "calling a loss. Check speaker, time, agency, intent, outcome, motive, causation, consent, viewpoint, "
    "degree and remaining uncertainty. Mark ambiguity unresolved. Report any unlisted risk separately. "
    "No stylistic preferences. No authority to grant a change. Maximum 220 characters per quote and "
    "260 per account."
)


@dataclass(frozen=True)
class Duty:
    item: str
    question: str
    authority: str


@dataclass(frozen=True)
class Source:
    context: str
    draft: str
    outline: tuple
    locks: tuple
    duties: tuple
    targets: tuple

    def valid(self):
        require(
            self.draft.strip()
            and self.context.strip()
            and self.duties
            and len({d.item for d in self.duties}) == len(self.duties)
            and all(d.item and d.question for d in self.duties),
            "Missing or repeated obligation",
        )
        require(all(x and self.draft.count(x) == 1 for x in self.locks), "Invalid source lock")
        require(
            all(type(i) is int and 1 <= i <= len(self.draft.split("\n\n")) for i in self.targets),
            "Bad targets",
        )

    def token(self):
        return sha(encode(asdict(self)))


def token(*fields):
    return sha(encode(fields))


def review_of(source, duty, state):
    return Review(
        sha(source.draft),
        sha(source.context),
        sha(encode(source.outline)),
        duty.item,
        duty.question,
        state,
        duty.authority,
        True,
    )


def checks(source, text):
    source.valid()
    require(
        type(text) is str and text.strip() and text != source.draft, "No duplicated identity check"
    )
    ident = token("check-v2", source.token(), text)[:18]
    return form.packet(
        CHECK_TASK,
        {
            "ticket": ident,
            "preceding": source.context,
            "draft": source.draft,
            "proposal": text,
            "requirements": list(source.outline),
            "locks": list(source.locks),
            "relationships": [{"id": d.item, "question": d.question} for d in source.duties],
        },
        SAFETY,
    )


def read_pair(source, x, y, order, seed):
    source.valid()
    require(
        x != y and x.strip() and y.strip() and type(order) is int and order in (0, 1), "Bad pair"
    )
    first, second = sorted(
        [x, y], key=lambda t: token(seed, source.token(), t), reverse=bool(order)
    )
    t = token("pair-v2", source.token(), first, second, seed)[:18]
    return form.packet(
        READ_TASK, {"ticket": t, "preceding": source.context, "A": first, "B": second}, READ
    )


def scheduled(source, versions, edges, seed):
    """Deduplicate review and reading *content*. Never infer indirect edges."""
    items = {}
    keys = set()
    for x, y in edges:
        sides = tuple(sorted([versions[x], versions[y]]))
        if sides[0] == sides[1] or sides in keys:
            continue
        keys.add(sides)
        for order in (0, 1):
            p = read_pair(source, *sides, order, seed)
            h = token(p)
            require(h not in items, "Duplicate reading ID")
            items[h] = p
    for s in sorted(set(versions.values()) - {source.draft}):
        p = checks(source, s)
        items[token(p)] = p
    return items


def span(text, quote, width):
    if not form.nonempty(quote, width):
        return None
    i = text.find(quote)
    return (i, i + len(quote)) if i >= 0 and text.find(quote, i + 1) < 0 else None


@dataclass(frozen=True)
class Attestation:
    binding: str
    reviewer: str
    disposition: str
    sites: tuple = ()
    facts: tuple = ()
    scope_verified: bool = False


def verified(p, raw, attestation):
    return (
        isinstance(attestation, Attestation)
        and attestation.binding == token(p, raw)
        and attestation.scope_verified is True
        and form.nonempty(attestation.reviewer, 96)
        and attestation.disposition == "supported"
    )


def locks_survive(source, text):
    return all(text.count(x) == 1 for x in source.locks) and (
        sorted(source.locks, key=text.index) == sorted(source.locks, key=source.draft.index)
    )


def inspect(source, text, raw, attestation, mode, grants):
    """No inferred 'same'. A cited state needs a separate, bound scope review."""
    require(mode in ("polish", "suggest"), "Research policies only")
    if text == source.draft:
        return {"status": "identity", "states": {}, "use": []}
    if not locks_survive(source, text):
        return {"status": "unsafe", "states": {}, "use": [], "why": "lock"}
    p = checks(source, text)
    unknown = {"status": "unresolved", "states": {}, "use": []}
    if raw is None:
        return unknown | {"why": "missing"}
    try:
        d = form.parse(SAFETY, raw, 16384)
        require(d["ticket"] == form.projected(p)["ticket"], "Wrong check")
        require(form.nonempty(d["other_account"], 260), "Missing remainder review")
        rows = d["observations"]
        require(
            Counter(r["item"] for r in rows) == Counter(t.item for t in source.duties),
            "Incomplete checks",
        )
        for r in rows:
            require(
                span(source.draft, r["source_quote"], 220)
                and span(text, r["new_quote"], 220)
                and form.nonempty(r["account"], 260),
                "Unbound finding",
            )
    except (ValueError, TypeError, KeyError, UnicodeError):
        return unknown | {"why": "invalid"}
    states = {r["item"]: r["state"] for r in rows}
    if d["other_risk"] == "harm":
        return unknown | {"status": "unsafe", "states": states, "why": "other_harm"}
    if d["other_risk"] != "none":
        return unknown | {"states": states, "why": d["other_risk"]}
    if not verified(p, raw, attestation) or Counter(attestation.facts) != Counter(
        (k, v) for k, v in states.items()
    ):
        return unknown | {"states": states, "why": "needs_source_adjudication"}
    use = []
    for item in source.duties:
        r = review_of(source, item, states[item.item])
        result = disposition(r, mode, grants.get(item.item))
        if result == "restore":
            return unknown | {
                "status": "unsafe",
                "states": states,
                "why": "binding_loss_or_contradiction",
            }
        if result.startswith("refer"):
            return unknown | {"states": states, "why": result}
        if result == "offer_reversible":
            use.append(item.item)
    return {"status": "review_pass", "states": states, "use": use}


def single(source, x, y, order, seed, raw, attestation):
    """Preserve preferences even when responsibility cannot be verified."""
    p = read_pair(source, x, y, order, seed)
    pair = form.projected(p)
    missing = {"raw": "missing", "qualified": False, "sites": []}
    if raw is None:
        return missing
    try:
        obj = form.parse(READ, raw, 5000)
        require(obj["ticket"] == pair["ticket"] and len(obj["evidence"]) <= 2, "Wrong verdict")
    except (ValueError, TypeError, KeyError, UnicodeError):
        return missing | {"issue": "malformed"}
    choice = obj["choice"]
    vote = ("left" if pair[choice] == x else "right") if choice in ("A", "B") else choice
    result = {
        "raw": vote,
        "confidence": obj["confidence"],
        "scope": obj["extent"],
        "cost": obj["offset"],
        "qualified": False,
        "sites": [],
        "evidence_count": len(obj["evidence"]),
    }
    if vote in ("equal", "unable"):
        return result
    # Always use the same alignment in both orders. Swapping must not change the addressed unit.
    boundaries = atoms(x, y)
    exact = []
    excerpts = []
    for claim in obj["evidence"]:
        a, b = span(pair["A"], claim["a"], 180), span(pair["B"], claim["b"], 180)
        if pair["A"] != x:
            a, b = b, a
        excerpts.append((a, b))

        def near(bound, ref):
            return max(0, ref[0] - bound[1], bound[0] - ref[1]) <= 48

        matched = (
            [
                j
                for j, piece in enumerate(boundaries)
                if a
                and b
                and (overlap(piece.old, a) or overlap(piece.new, b))
                and near(piece.old, a)
                and near(piece.new, b)
            ]
            if form.nonempty(claim["effect"], 240)
            else []
        )
        exact.append(matched)
    result["changed_atoms"] = exact
    if not exact or not all(exact):
        return result | {"issue": "locate_manually"}
    if not verified(p, raw, attestation):
        return result | {"issue": "verify_effect"}
    if len(attestation.sites) != len(exact) or not all(
        type(s) is int and 1 <= s <= len(source.draft.split("\n\n")) for s in attestation.sites
    ):
        return result | {"issue": "missing_site_review"}
    # A single quote can intersect two changed atoms. Reusing it, or
    # overlapping its evidence on either side, cannot create a second site.
    if len(excerpts) == 2 and (
        any(overlap(*side) for side in zip(*excerpts, strict=True)) or set(exact[0]) & set(exact[1])
    ):
        return result | {"issue": "overlapping_evidence"}
    for (a, b), site in zip(excerpts, attestation.sites, strict=True):
        for text, loc in ((x, a), (y, b)):
            if text == source.draft and (
                text[: loc[0]].count("\n\n") + 1 != site or "\n\n" in text[slice(*loc)]
            ):
                return result | {"issue": "site_mismatch"}
    return result | {"qualified": True, "sites": list(attestation.sites)}


def reconcile(source, x, y, seed, inbox):
    if x == y:
        return {"raw": "identical", "measure": "identical", "sites": [], "readings": []}
    both = []
    for order in (0, 1):
        p = read_pair(source, x, y, order, seed)
        raw, att = inbox.get(token(p), (None, None))
        both.append(single(source, x, y, order, seed, raw, att))
    a, b = both
    raw = (
        "missing"
        if "missing" in [a["raw"], b["raw"]]
        else a["raw"]
        if a["raw"] == b["raw"]
        else "split"
    )
    result = {"raw": raw, "measure": "unknown", "sites": [], "readings": both}
    if raw == "equal":
        return result | {"measure": "equal"}
    if raw not in ("left", "right"):
        return result
    if not all(v["qualified"] and v["scope"] != "unclear" and v["cost"] == "none" for v in both):
        return result | {"review_needed": True}
    # Two sides agree on the same actual difference, not just a paragraph.
    joint = set()
    for i, sa in enumerate(a["sites"]):
        for j, sb in enumerate(b["sites"]):
            if sa == sb:
                joint.update(
                    (sa, atom) for atom in set(a["changed_atoms"][i]) & set(b["changed_atoms"][j])
                )
    if not joint:
        return result | {"review_needed": True}
    sites = sorted({s for s, _ in joint})
    scene = all(v["scope"] == "scene" for v in both) and any(
        abs(s - t) >= 2 and u != v for (s, u), (t, v) in combinations(joint, 2)
    )
    return result | {
        "measure": raw + ("_scene" if scene else "_local"),
        "sites": sites,
        "targeted": sorted(set(sites) & set(source.targets)),
        "independent": sorted(set(sites) - set(source.targets)),
    }


@dataclass(frozen=True)
class Contrast:
    """A prespecified local change to one exact paragraph in a registered source."""

    binding: str
    duty: str
    paragraph: int
    strict: str
    licensed: str

    def matches(self, source, x, y):
        if (
            self.binding != source.token()
            or self.paragraph not in source.targets
            or self.licensed == self.strict
        ):
            return False
        if (
            self.duty not in {d.item for d in source.duties}
            or not self.strict.strip()
            or not self.licensed.strip()
        ):
            return False
        parts = source.draft.split("\n\n")
        for text, replacement in ((x, self.licensed), (y, self.strict)):
            parts[self.paragraph - 1] = replacement
            if "\n\n" in replacement or text != "\n\n".join(parts):
                return False
        return True


def deliver(
    source,
    versions,
    policies,
    edges,
    seed,
    inbox,
    *,
    failed=(),
    control="D",
    license_comparisons=None,
):
    """Require a policy for every revision, including an active comparison."""
    require(
        versions.get(control) == source.draft and set(failed) <= set(versions) - {control},
        "Bad fallback source",
    )
    source.valid()
    contrasts = {} if license_comparisons is None else license_comparisons
    require(
        type(contrasts) is dict
        and set(contrasts) <= set(edges)
        and len(edges) == len(set(edges))
        and all(x in versions and y in versions and x != y for x, y in edges),
        "Unregistered comparison",
    )
    require(
        all(
            isinstance(c, Contrast) and c.matches(source, versions[x], versions[y])
            for (x, y), c in contrasts.items()
        ),
        "Unregistered intervention",
    )
    statuses = {}
    delivered = {}
    for label, text in versions.items():
        if label in failed:
            s = {"status": "failed", "states": {}, "use": []}
        elif text == source.draft:
            s = {"status": "identity", "states": {}, "use": []}
        else:
            p = checks(source, text)
            raw, approval = inbox.get(token(p), (None, None))
            mode, grants = policies.get(label, ("polish", {}))
            s = inspect(source, text, raw, approval, mode, grants)
        statuses[label] = s
        delivered[label] = text if s["status"] in ("review_pass", "identity") else source.draft
    records = {}
    for x, y in edges:
        proposed = reconcile(source, versions[x], versions[y], seed, inbox)
        released = reconcile(source, delivered[x], delivered[y], seed, inbox)
        unverified = any(statuses[a]["status"] in ("failed", "unresolved") for a in (x, y))
        fatal = unverified or any(
            r["raw"] == "missing" or any(q.get("issue") for q in r["readings"])
            for r in (proposed, released)
        )
        final = "unknown" if fatal else released["measure"]
        record = {
            "proposed": proposed,
            "delivered": released,
            "failed_measurement": fatal,
            "score": final,
            "fallback": [a for a in (x, y) if delivered[a] != versions[a] or a in failed],
            "licensed_effect": None,
        }
        contrast = contrasts.get((x, y))
        if (
            contrast
            and not fatal
            and not record["fallback"]
            and statuses[x]["use"] == [contrast.duty]
            and not statuses[y]["use"]
            and released.get("targeted") == [contrast.paragraph]
            and final.startswith(("left_", "right_"))
        ):
            record["licensed_effect"] = final
        records[x + "/" + y] = record
    return {
        "source": source.token(),
        "work": token(source.context, source.draft),
        "delivered_ids": {k: sha(v) for k, v in delivered.items()},
        "statuses": statuses,
        "comparisons": records,
        "auto_release": False,
        "promotion": False,
    }


def bound(rows, key, *, scene=True):
    require(len({r["source"] for r in rows}) == len(rows) and rows, "Incomplete source identities")
    labels = Counter()
    bands = set()
    invalid = 0
    for row in rows:
        comparison = row["comparisons"].get(key)
        if not comparison or comparison["failed_measurement"]:
            invalid += 1
            labels["unknown"] += 1
            continue
        v = comparison["score"]
        if v in ("identical", "equal"):
            labels[v] += 1
        elif v in ("left_scene", "right_scene") or (
            not scene and v in ("left_local", "right_local")
        ):
            if v.startswith("left"):
                labels["wins"] += 1
                bands.add(row["band"])
            else:
                labels["losses"] += 1
        else:
            labels["unknown"] += 1
    net = labels["wins"] - labels["losses"]
    return {
        "n": len(rows),
        "labels": dict(labels),
        "lower": net - labels["unknown"],
        "upper": net + labels["unknown"],
        "invalid": invalid,
        "winning_bands": sorted(bands),
    }


def screen(rows, primary, original, active):
    require(
        len(rows) == 6 and len({primary, original, active}) == 3,
        "All three direct edges on six settings required",
    )
    require(
        len({k.partition("/")[0] for k in (primary, original, active)}) == 1
        and original.endswith("/D")
        and all(
            "/" in k and k.partition("/")[0] != k.partition("/")[2]
            for k in (primary, original, active)
        ),
        "Unmatched comparison",
    )
    comparator = active.partition("/")[2]

    def eligible(r):
        outputs = r.get("delivered_ids", {})
        return (
            r.get("delivered_hard") is False
            and r.get("active_two_sites_checked") is True
            and outputs.get("D")
            and outputs.get(comparator)
            and outputs[comparator] != outputs["D"]
            and r.get("statuses", {}).get(comparator, {}).get("status") == "review_pass"
        )

    require(len({r.get("work") for r in rows if r.get("work")}) == 6, "Repeated work")

    def assess(rr):
        findings = [bound(rr, k) for k in (primary, original, active)]
        clear = all(eligible(r) for r in rr) and not any(z["invalid"] for z in findings)
        return {
            "assessments": findings,
            "clear": clear,
            "positive": clear and all(z["lower"] > 0 for z in findings),
        }

    whole = assess(rows)
    omitted = {r["source"]: assess([x for x in rows if x is not r])["positive"] for r in rows}
    top = whole["assessments"][0]
    return {
        "whole": whole,
        "omit": omitted,
        "replication_only": whole["positive"]
        and top["lower"] >= 2
        and len(top["winning_bands"]) >= 2
        and all(omitted.values()),
        "promotion": False,
    }
