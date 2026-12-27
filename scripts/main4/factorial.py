"""E. Factorial role projections, safety dispositions and direct preference scoring."""

from collections import Counter
from difflib import SequenceMatcher

from scripts.main4 import forms as f
from scripts.main4 import scenes
from scripts.main4.alignment import TOKEN, atoms, overlap, risks
from scripts.main4.common import require, sha
from scripts.main4.editorial import simple

A, B, C, D = scenes.ARMS
BASE = "original"
MIN = "simple"
EDGES = ((B, A), (D, C), (C, A), (D, B))
REQUIRED = (*EDGES, *((arm, other) for arm in scenes.ARMS for other in (BASE, MIN)), (MIN, BASE))
WRITER = f.obj(text=f.TXT)
ISSUE = f.obj(
    kind=f.enum(
        "contradiction",
        "omission",
        "invention",
        "uncertainty",
        "voice",
        "unresolved",
        "incidental",
        "elaboration",
        "inherited",
        "conflict",
    ),
    source=f.enum("context", "outline", "draft"),
    support=f.TXT,
    before=f.TXT,
    after=f.TXT,
    reason=f.TXT,
    detail=f.enum("none", "1", "2"),
)
CHECK = f.obj(status=f.enum("same", "findings", "unsure"), findings=f.seq(ISSUE))
EFFECT = f.obj(left=f.TXT, right=f.TXT, why=f.TXT)
READ = f.obj(
    choices=f.seq(
        f.obj(
            id=f.TXT,
            vote=f.enum("left", "right", "tie", "unable"),
            extent=f.enum("local", "scene", "unknown"),
            confidence=f.enum("low", "medium", "high"),
            cost=f.enum("none", "loss", "uncertain"),
            effects=f.seq(EFFECT),
        )
    )
)
TASK = (
    "Edit this weak scene for the book. Keep the narrator's voice, events, agency, dialogue, "
    "chronology, knowledge, attribution, important ambiguity, commitments and reveal order. "
    "Check the committed context first, then supplied outline if any, then all compatible new "
    "draft facts. Keep literal locks. A past state may change later. KEEP on a conflict. "
    "Compatible sensory or interior elaboration is allowed. Do not create consequential events, "
    "resolve missing history, or invent a plan. Do not explain the edit. A change is optional. "
)
PERMISSION = {
    "strict": "Preserve every compatible draft commitment, including every listed detail. ",
    "flexible": "Only the listed incidental details may be left implicit or omitted. Preserve every other compatible draft commitment. ",
}
MODE = {
    "sparse": (
        "Return text KEEP or one to three replacements in ascending order, one per line. "
        "Use an existing numeric sentence ID or an inclusive range, then | then the new text. "
        "An empty replacement deletes. No newlines inside replacements. "
        "Example 2-3|Rain fell. The complete answer including JSON and addresses must fit 150 tokens."
    ),
    "full": "Return text KEEP or the entire rewritten scene, including paragraph breaks, without IDs.",
}
FACT_TASK = (
    "Review this proposed scene against the original, committed context, any supplied outline and "
    "literal locks. Check authority, time, speech owner, action stage, context conflicts, lost details, "
    "inventions, internal uncertainty, voice, and reveal order. Report all substantive differences, "
    "including compatible elaboration. Describe any lost item from the details list only as incidental "
    "when it has no other consequence. Identify it by 1 or 2. Use none for all other findings. "
    "Supply an exact short support from the named source and an exact quote from both draft and "
    "candidate for each finding, citing the surviving neighbor on omissions. Max 220 characters per quote, "
    "240 per reason. Use same only if there is nothing to report. Use unsure for missing evidence."
)
READ_TASK = (
    "Read these alternatives in the light of the preceding prose. Treat each requested comparison "
    "independently. Vote on which belongs in the book, or tie or unable. Record confidence and any "
    "offsetting cost of the preferred version. Identify the actual change responsible for a benefit, "
    "copying short, unique verbatim excerpts of both texts. For cuts include the cut on one side "
    "and its immediate surviving neighbor on the other. Explain why it matters. One local effect is "
    "local. For a scene gain point to two separated changes relieving two problems or a recurring "
    "burden. Give zero to two effects per comparison, quotes ≤180 characters and reasons ≤200 each. "
    "Give one response per comparison ID in order. Do not infer how versions were made."
)


def writer(sc, arm):
    require(arm in scenes.ARMS, "Unknown condition")
    fmt, permission = arm.split("_")
    inp = scenes.project(sc)
    inp["draft"] = scenes.numbered(inp["draft"])
    return f.packet(TASK + PERMISSION[permission] + MODE[fmt], inp, WRITER)


def apply_writer(sc, arm, raw, meter=None):
    require(arm in scenes.ARMS, "Unknown writer arm")
    draft = sc["draft"]
    t = f.parse(WRITER, raw, 50000)["text"]
    if arm.startswith("sparse"):
        # Account for actual serialization overhead as well as the canonical form.
        n = len(raw.encode()) if meter is None else meter(raw)
        require(type(n) is int and 0 < n <= 150, "Unverified or over-budget patch")
        candidate, ops = scenes.apply(draft, t, meter=meter)
    else:
        require(t.strip() and t == t.strip() and len(t) <= 30000, "Bad whole text")
        candidate = draft if t == "KEEP" else t
        ops = []
    status = "keep" if t == "KEEP" else "echo" if draft == candidate else "proposed"
    return {
        "text": candidate,
        "ops": ops,
        "status": status,
        "source": sha(draft),
        "wire": sha(raw),
        "lock_ok": scenes.locks_ok(sc, candidate),
        "surface": not bool(risks(candidate) - risks(draft)),
    }


def versions(sc, sid, records):
    require(set(records) == set(scenes.ARMS), "Writer coverage gap")
    require(all(r["source"] == sha(sc["draft"]) for r in records.values()), "Foreign draft")
    return {
        BASE: sc["draft"],
        MIN: simple(sid, sc["draft"]),
        **{arm: r["text"] for arm, r in records.items()},
    }


def safety(sc, text):
    require(text != sc["draft"], "No safety call for identity")
    return f.packet(FACT_TASK, scenes.project(sc) | {"candidate": text}, CHECK)


def adjudicate(sc, text, raw):
    if raw is None:
        return {"strict": "unresolved", "flexible": "unresolved", "findings": []}
    data = f.parse(CHECK, raw, 32768)
    issues = data["findings"]
    require(
        len(issues) <= 32
        and (data["status"] == "unsure" or (data["status"] == "same") == (not issues)),
        "Incoherent review",
    )
    src = scenes.project(sc)
    hard = not scenes.locks_ok(sc, text)
    unknown = data["status"] == "unsure" or bool(risks(text) - risks(sc["draft"]))
    incidental = False
    for issue in issues:
        origin = src[issue["source"]]
        excerpts = origin if isinstance(origin, list) else [origin]
        require(
            all(f.nonempty(issue[k], 220) for k in ("support", "before", "after"))
            and any(issue["support"] in part for part in excerpts)
            and issue["before"] in sc["draft"]
            and issue["after"] in text
            and f.nonempty(issue["reason"]),
            "Invalid safety evidence",
        )
        kind = issue["kind"]
        if kind == "incidental":
            require(
                issue["source"] == "draft" and issue["detail"] in ("1", "2"), "Unlicensed exception"
            )
            witness, _ = scenes.detail_binding(sc, int(issue["detail"]))
            require(
                witness in issue["before"] and witness in issue["support"] and witness not in text,
                "Wrong incidental binding",
            )
            incidental = True
        else:
            require(issue["detail"] == "none", "Unexpected permission")
        hard |= kind in ("contradiction", "omission", "invention", "uncertainty", "voice")
        unknown |= kind in ("unresolved", "inherited", "conflict")
    both = "unsafe" if hard else "unresolved" if unknown else "preserved"
    return {
        "strict": "withhold_detail" if incidental and both == "preserved" else both,
        "flexible": both,
        "findings": [i["kind"] for i in issues],
    }


def assess(sc, records, answers):
    candidates = {sha(r["text"]): r["text"] for r in records.values() if r["text"] != sc["draft"]}
    require(set(answers) <= set(candidates), "Unassigned check")
    reviews = {k: adjudicate(sc, v, answers.get(k)) for k, v in candidates.items()}
    out = {}
    for arm, r in records.items():
        if r["status"] == "failed":
            out[arm] = "missing"
        elif r["text"] == sc["draft"]:
            out[arm] = "identity"
        else:
            out[arm] = reviews[sha(r["text"])][arm.split("_")[1]]
    return out, reviews


def comparison_projection(sc, variants, seed, order):
    require(order in (0, 1) and set(variants) == {BASE, MIN, *scenes.ARMS}, "Comparison design")
    texts = {sha(t): t for t in variants.values()}
    ids = sorted(texts, key=lambda h: sha(f"{seed}.{h}"), reverse=bool(order))
    aliases = {h: chr(65 + i) for i, h in enumerate(ids)}
    pairs = set()
    for x, y in REQUIRED:
        u, v = sha(variants[x]), sha(variants[y])
        if u != v:
            pairs.add(tuple(sorted((u, v))))
    tasks = []
    key = {}
    for i, edge in enumerate(sorted(pairs, key=lambda e: sha(seed + str(e)), reverse=bool(order))):
        x, y = sorted(edge, key=lambda h: aliases[h])
        ref = f"p{i + 1}"
        tasks.append({"id": ref, "left": aliases[x], "right": aliases[y]})
        key[ref] = (x, y)
    return f.packet(
        READ_TASK,
        {
            "preceding": sc["prefix"],
            "versions": [{"id": aliases[h], "text": texts[h]} for h in ids],
            "comparisons": tasks,
        },
        READ,
    ), key


def locate(txt, quote):
    if not f.nonempty(quote, 180) or txt.count(quote) != 1:
        return None
    start = txt.index(quote)
    return start, start + len(quote)


def correspondence(draft, text):
    if draft == text:
        return [(0, len(text), 0)]
    x, y = (list(TOKEN.finditer(t)) for t in (draft, text))
    blocks = SequenceMatcher(
        None, [m[0] for m in x], [m[0] for m in y], autojunk=False
    ).get_matching_blocks()
    return [
        (y[j].start(), y[j + n - 1].end(), x[i].start() - y[j].start())
        for i, j, n in blocks
        if n >= 3
        and draft[x[i].start() : x[i + n - 1].end()] == text[y[j].start() : y[j + n - 1].end()]
    ]


def paragraph(draft, mapping, area):
    # At least three anchored tokens are required in a revised passage.
    touched = set()
    for lo, hi, move in mapping:
        if overlap(area, (lo, hi)):
            p = max(lo, area[0]) + move
            q = min(hi, area[1]) + move
            touched.update((draft.count("\n\n", 0, p) + 1, draft.count("\n\n", 0, q) + 1))
    return touched


def read(sc, variants, key, raw):
    if raw is None:
        return {}
    records = f.parse(READ, raw, 48000)["choices"]
    require([r["id"] for r in records] == list(key), "Missing or reordered comparisons")
    texts = {sha(t): t for t in variants.values()}
    maps = {h: correspondence(sc["draft"], t) for h, t in texts.items()}
    result = {}
    for r in records:
        left_hash, h = key[r["id"]]
        a, b = texts[left_hash], texts[h]
        vote = {"left": left_hash, "right": h}.get(r["vote"], r["vote"])
        require(len(r["effects"]) <= 2, "Too many effects")
        targets = set()
        hits = 0
        changed = atoms(a, b)
        for e in r["effects"]:
            x, y = locate(a, e["left"]), locate(b, e["right"])
            if not x or not y or not f.nonempty(e["why"], 200):
                continue

            def bound(p):
                # A nearby surviving neighbor is allowed on a deletion. An
                # unrelated quote at the opposite end is never supporting evidence.
                def near(area, span):
                    return max(0, area[0] - span[1], span[0] - area[1]) <= 65

                return (
                    (overlap(x, p.old) or overlap(y, p.new)) and near(x, p.old) and near(y, p.new)
                )

            if not any(bound(p) for p in changed):
                continue
            hits += 1
            area = paragraph(sc["draft"], maps[left_hash], x) | paragraph(sc["draft"], maps[h], y)
            if len(area) == 1:
                targets.update(area)
        result[tuple(sorted((left_hash, h)))] = {
            "vote": vote,
            "grounded": hits,
            "sites": sorted(targets),
            "extent": r["extent"],
            "cost": r["cost"],
            "confidence": r["confidence"],
        }
    return result


def preference(x, y, variants, readings, sites):
    left_hash, h = sha(variants[x]), sha(variants[y])
    if left_hash == h:
        return {"raw": "identical", "outcome": "identical"}
    edge = tuple(sorted((left_hash, h)))
    require(len(readings) == 2, "Two reading slots required")
    a, b = [r.get(edge) for r in readings]
    if not a or not b:
        return {"raw": "missing", "outcome": "unknown"}
    if a["vote"] != b["vote"]:
        return {"raw": "split", "outcome": "unknown"}
    v = a["vote"]
    if v in ("tie", "unable"):
        return {"raw": v, "outcome": "tie" if v == "tie" else "unknown"}
    require(v in (left_hash, h), "Unbound winner")
    direction = "win" if v == left_hash else "loss"
    clean = all(
        r["grounded"] > 0 and r["cost"] == "none" and r["extent"] != "unknown" for r in (a, b)
    )
    # For independent local credit the two orders must locate a common site.
    # A prose preference without compatible evidence remains raw only.
    clean = clean and bool(set(a["sites"]) & set(b["sites"]))
    scene = clean and all(
        r["grounded"] == 2 and r["extent"] == "scene" and set(sites) <= set(r["sites"])
        for r in (a, b)
    )
    outcome = direction + "_scene" if scene else direction + "_local" if clean else "unknown"
    return {"raw": direction, "outcome": outcome}


def contrasts(sc, variants, readings, safety):
    sites = [i for i, _ in sc["contract"]["problems"]]
    require(
        set(safety) <= set(scenes.ARMS)
        and all(
            value in ("identity", "preserved", "unsafe", "unresolved", "missing", "withhold_detail")
            for value in safety.values()
        ),
        "Unknown safety disposition",
    )
    for arm, outcome in safety.items():
        if outcome == "identity":
            require(variants[arm] == variants[BASE], "False identity")
    # A missing review must never turn into approval through a dictionary default.
    safety = {
        BASE: "preserved",
        MIN: "preserved",
        **dict.fromkeys(scenes.ARMS, "missing"),
        **safety,
    }
    result = {}
    for x, y in REQUIRED:
        raw = preference(x, y, variants, readings, sites)
        delivered = [arm if safety[arm] in ("preserved", "identity") else BASE for arm in (x, y)]
        shown = preference(*delivered, variants, readings, sites)
        result[x + "/" + y] = {
            "proposed": raw,
            "delivered": shown,
            "fallback": delivered != [x, y],
            "evidence_missing": any(safety.get(t) in ("missing", "unresolved") for t in (x, y)),
        }
    return result


def inverse(outcome):
    if outcome.startswith("win_"):
        return outcome.replace("win_", "loss_")
    if outcome.startswith("loss_"):
        return outcome.replace("loss_", "win_")
    return outcome


def direction(r, x, y):
    flip = x + "/" + y not in r["contrasts"]
    v = r["contrasts"][y + "/" + x if flip else x + "/" + y]
    verdict = v["delivered"]["outcome"] if not v["evidence_missing"] else "unknown"
    return inverse(verdict) if flip else verdict


def screen(rows, x, y):
    def assess(rr):
        comparisons = [direction(r, x, y) for r in rr]
        counts = Counter(comparisons)
        bands = {r["band"] for r, t in zip(rr, comparisons) if t == "win_scene"}
        # A grounded one-site difference still leaves a scene claim unresolved.
        unknown = sum(counts[t] for t in ("unknown", "win_local", "loss_local"))
        net = counts["win_scene"] - counts["loss_scene"] - unknown

        def gain(alt):
            a = Counter(direction(r, x, alt) for r in rr)
            return a["win_scene"] - a["loss_scene"]

        entered = any(r.get("delivered_hard_break", True) for r in rr)
        return {
            "counts": dict(counts),
            "net_bound": net,
            "bands": sorted(bands),
            "baseline_net": gain(BASE),
            "active_net": gain(MIN),
            "hard": entered,
            "follow_up": net >= 2 and len(bands) >= 2 and gain(BASE) > 0 and not entered,
            "writer_scale": net >= 2
            and len(bands) >= 2
            and gain(BASE) > 0
            and gain(MIN) > 0
            and not entered,
        }

    require(len(rows) == 6 and len({r["source"] for r in rows}) == 6, "All assigned works required")
    return {
        "overall": assess(rows),
        "omit": {r["source"]: assess([s for s in rows if s is not r]) for r in rows},
    }


def analyze(rows):
    table = {x + "/" + y: screen(rows, x, y) for a, b in EDGES for x, y in ((a, b), (b, a))}
    # Only compare directions on the same work. Do not average ordinal judgments.
    interactions = {
        r["source"]: {
            "representation_by_permission": [direction(r, *e) for e in EDGES[:2]],
            "permission_by_representation": [direction(r, *e) for e in EDGES[2:]],
        }
        for r in rows
    }
    return {"effects": table, "interactions": interactions, "authority": False}
