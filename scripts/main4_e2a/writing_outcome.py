"""Local W1 analysis helpers. No sending, creation of reader opinions or assumption of safety."""

from scripts.main4 import forms
from scripts.main4_e2a import writing
from scripts.main4_e2a.common import digest, require, sha
from scripts.main4_e2a.report import artifact
from scripts.main4_redesign import judgment as j

EDGES = tuple(tuple(t.split("/")) for t in writing.EDGES)
SEED = "local-W1.1-2026-12-27"


def prepare(w, bodies):
    """Use supplied replies only. Failed writers stay in the denominator."""
    require(set(bodies) <= {"C", "D"}, "No unexpected treatment")
    source = j.Source(
        w.context,
        w.draft,
        (),
        (w.intent["lock"],),
        tuple(j.Duty(f"q{n}", q, "essential") for n, q in enumerate(w.intent["commitments"], 1)),
        (w.focus,),
    )
    source.valid()
    active = writing.render(w, "C", writing.rehearsal_wire(w, "C"))["body"]
    texts = {"A": w.draft, "B": active}
    rows = {}
    for name in ("C", "D"):
        text = w.draft
        status = "missing"
        position = None
        if name in bodies:
            try:
                received = writing.render(w, name, bodies[name])
                text = received["body"]
                status = received["action"]
                position = received["position"]
            except (ValueError, KeyError, TypeError, UnicodeError):
                status = "invalid"
        texts[name] = text
        rows[name] = {
            "status": status,
            "position": position,
            "receipt": sha(bodies[name]) if type(bodies.get(name)) is str else None,
            "landed_on_focus": None if position is None else position == w.focus,
            "proposal": sha(text),
            "change_in_words": len(text.split()) - len(w.draft.split()),
        }
    return source, texts, rows


def checks(w, bodies):
    s, v, _ = prepare(w, bodies)
    return {j.token(p): p for t in sorted(set(v.values()) - {v["A"]}) for p in [j.checks(s, t)]}


def assess(w, bodies, evidence):
    """Trusted local importer must validate distinct assessors and exact role/fact bindings first."""
    s, v, rows = prepare(w, bodies)
    failed = tuple(a for a, row in rows.items() if row["status"] in ("invalid", "missing"))
    require(set(evidence) <= set(j.scheduled(s, v, EDGES, SEED)), "Unexpected review")
    return rows, j.deliver(s, v, {}, EDGES, SEED, evidence, failed=failed, control="A")


def reading_views(w, bodies, safety):
    """Return two separate lists for voluntary readers. No mapping, diagnosis, lock or active label."""
    require(set(safety) <= set(checks(w, bodies)), "Review isolation")
    rows, out = assess(w, bodies, safety)
    original, versions, _ = prepare(w, bodies)
    delivered = {
        k: text if out["statuses"][k]["status"] in ("identity", "review_pass") else original.draft
        for k, text in versions.items()
    }
    views = [[], []]
    addressed = set()
    for a, b in EDGES:
        x, y = delivered[a], delivered[b]
        key = digest(sorted((x, y)))
        if x == y or key in addressed:
            continue
        addressed.add(key)
        for order in (0, 1):
            p = j.read_pair(original, x, y, order, SEED)
            view = forms.projected(p)
            require(set(view) == {"ticket", "A", "B", "preceding"}, "Leaked cue")
            views[order].append(view)
    return [sorted(items, key=lambda x: sha(x["ticket"])) for items in views]


def outcomes(w, bodies, evidence):
    rows, result = assess(w, bodies, evidence)
    for arm, item in rows.items():
        check = result["statuses"][arm]["status"]
        pair = result["comparisons"][arm + "/A"]
        raw = pair["proposed"]["raw"]
        score = pair["score"]
        supported = (
            score in ("left_local", "left_scene")
            and check == "review_pass"
            and not pair["fallback"]
        )
        sites = pair["delivered"].get("sites", [])
        item.update(
            safety=check,
            raw=raw,
            delivery=score,
            delivered_id=result["delivered_ids"][arm],
            qualified_gain=bool(supported),
            benefit_at_focus=bool(supported and w.focus in sites),
            benefit_elsewhere=bool(supported and sites and w.focus not in sites),
            kept_unchanged=check == "identity" and item["status"] == "keep",
            unresolved=check in ("failed", "unresolved") or score == "unknown",
            adverse=check == "unsafe" or score in ("right_local", "right_scene"),
        )
    return {
        "work": w.key,
        "target": w.focus,
        "function": w.intent["function"],
        "arms": rows,
        "comparisons": {
            k: {
                "score": r["score"],
                "raw": r["proposed"]["raw"],
                "fallback": r["fallback"],
                "failed": r["failed_measurement"],
            }
            for k, r in result["comparisons"].items()
        },
        "promotion": False,
    }


def aggregate(works):
    require(
        len(works) == 4
        and len({x["work"] for x in works}) == 4
        and {x["function"] for x in works} == {"compression", "expansion", "rhythm", "restraint"},
        "Missing assignments",
    )
    positive = [x for x in works if x["function"] != "restraint"]
    (clean,) = [x for x in works if x["function"] == "restraint"]
    result = {}
    for arm in ("C", "D"):
        data = [x["arms"][arm] for x in positive]
        good = sum(x["qualified_gain"] for x in data)
        unknown = sum(x["unresolved"] for x in data)
        safe = not any(
            x["arms"][arm]["safety"] in ("unsafe", "unresolved", "failed") for x in works
        )
        keep = clean["arms"][arm]["kept_unchanged"]
        complete = all(
            not x["failed"] and x["score"] != "unknown"
            for w in works
            for x in w["comparisons"].values()
        )
        result[arm] = {
            "supported": good,
            "possible": good + unknown,
            "unresolved": unknown,
            "same_site_found": sum(x["landed_on_focus"] is True for x in data),
            "off_site_gains": sum(x["benefit_elsewhere"] for x in data),
            "clean_kept": keep,
            "eligible_to_replicate": good >= 2 and not unknown and safe and keep and complete,
        }

    def valid(x):
        return not x["comparisons"]["C/D"]["failed"] and not x["comparisons"]["C/D"]["fallback"]

    result["nomination_advantage_cases"] = sum(
        bool(
            valid(x)
            and x["arms"]["D"]["landed_on_focus"] is not True
            and x["arms"]["C"]["qualified_gain"]
            and x["comparisons"]["C/D"]["score"] in ("left_local", "left_scene")
        )
        for x in positive
    )
    result["independent_discovery_wins"] = sum(
        bool(
            valid(x)
            and x["arms"]["D"]["qualified_gain"]
            and x["comparisons"]["C/D"]["score"] in ("right_local", "right_scene")
        )
        for x in positive
    )
    result["unresolved_head_to_head"] = sum(
        not valid(x) or x["comparisons"]["C/D"]["score"] == "unknown" for x in positive
    )
    result["promotion"] = False
    return result


def execute(verify=False):
    # Do not populate unopened packets with the prepared reference or pseudo-raters.
    rows = [outcomes(w, {}, {}) for w in writing.works().values()]
    report = {
        "status": "not_launched",
        "submitted_writer_replies": 0,
        "source_or_reader_assessments": 0,
        "denominators": aggregate(rows),
        "rows": rows,
    }
    require(
        not any(report["denominators"][a]["eligible_to_replicate"] for a in "CD"),
        "Unjustified grant",
    )
    artifact("writing/empty-inbox.json", report, verify)
    return report
