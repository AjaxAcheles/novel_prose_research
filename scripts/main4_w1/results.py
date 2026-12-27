"""Read only the closed W1.1 ledger. Recompute every delivery without a model or vote."""

from collections import Counter
from difflib import SequenceMatcher

from scripts.main4_e2a import writing_outcome as meter
from scripts.main4_redesign import codec
from scripts.main4_w1 import journal, scope, wire
from scripts.main4_w1 import registry as g
from scripts.main4_w1.registry import require


def verify_marks(events, states, preflight):
    """A prior launch, reused thread, unspent issue, stale marker or duplicate request fails."""
    evidence = []
    seen = {preflight}
    require(len(events) == 4 * g.CAP + 1 and events[-1]["kind"] == "stop", "Broken closure")
    for k in ("claims", "use", "send"):
        require(set(states[k]) == set(range(1, g.CAP + 1)), "Incomplete one-use evidence")
    for n in range(1, g.CAP + 1):
        i = 4 * (n - 1)
        e = events[i : i + 4]
        a, b, c, d = e
        row = c["content"]
        p = row["proof"]
        s, t, result = p["session"], p["timeline"], p["delivery"]
        used, sent = states["use"][n], states["send"][n]
        require(
            [x["kind"] for x in e] == ["reserved", "issued", "settled", "reviewed"]
            and row["position"] == n
            and row["validation"]["ok"]
            and states["claims"][n] == {"issued": b["id"]}
            and c["prev"] == b["id"] == used["issue"] == sent["issue"]
            and a["at"]
            <= b["at"]
            <= used["at"]
            <= p["started"]
            <= p["submitted_at"]
            <= sent["before_send"]
            <= result["completed_at"]
            <= p["finished"]
            <= c["at"]
            <= d["at"]
            and sent["packet"] == p["request_binding"] == row["request"]["packet"]
            and sent["thread_hash"] == s["thread_hash"]
            and p["submitted"] == 1
            and d["content"]["review"]["receipt"] == c["id"]
            and d["content"]["review"]["evidence"]["bind"] == row["validation"]["proposal"]
            and p["status"] == "received"
            and t["phase"] == "closing",
            "Unreconciled single-use marker",
        )
        identifiers = {s["thread_hash"], result["turn_hash"]}
        require(len(identifiers) == 2 and seen.isdisjoint(identifiers), "Repeated session or turn")
        seen.update(identifiers)
        require(
            all(
                0 < notice["ordinal"] <= 12000
                and p["submitted_at"] <= notice["at"] <= result["completed_at"]
                for notice in t["notices"]
            ),
            "Out-of-sequence diagnostic",
        )
        usage = result["usage"]["usage"]
        require(
            usage["inputTokens"] + usage["outputTokens"] == usage["totalTokens"]
            and 0 <= usage["reasoningOutputTokens"] <= usage["outputTokens"]
            and result["usage"]["window"] >= wire.WINDOW,
            "Bad CLI usage",
        )
        evidence.append(
            {
                "attempt": n,
                **row["request"],
                "action": row["validation"]["action"],
                "site": row["validation"]["position"],
                "decision": d["content"]["decision"]["status"],
                "elapsed_s": p["elapsed"],
                "session": s["thread_hash"],
                "turn": result["turn_hash"],
                "response": result["response_digest"],
                "raw_bytes": row["validation"]["raw_bytes"],
                "usage": usage,
                "notices": t["notices"],
                "ledger": [x["id"] for x in e],
            }
        )
    return evidence


def markers():
    result = {}
    for group in ("claims", "use", "send"):
        path = g.local(g.RUN, "state/" + group)
        require(
            {p.name for p in path.iterdir()} == {f"{i:02}.json" for i in range(1, g.CAP + 1)},
            "Extra or missing state",
        )
        result[group] = {i: g.read(f"state/{group}/{i:02}.json") for i in range(1, g.CAP + 1)}
    return result


def ledger(log):
    require(
        log.phase == "closed"
        and log.count == g.CAP
        and log.reason == "complete"
        and g.read("STOP") == {"spent": g.CAP, "why": "complete", "head": log.head}
        and log.log[-1]["content"]["unused_void"] == 0,
        "Require completed W1.1",
    )
    first = g.read("state/preflight.json")
    journal.validate_session(first["session"])
    require(
        first["writer_calls"] == 0
        and first["events"]["barrier_passed"]
        and not first["events"]["notices"]
        and not first["events"]["turn_acknowledged"]
        and first["at"] < log.log[0]["at"],
        "Launch before checks",
    )
    for n in (1, 8):
        journal.check_test(log.reg, g.read(f"checks/isolated-fixture-{n}.json"), n)
    rows = verify_marks(log.log, markers(), first["session"]["thread_hash"])
    usage = sum((Counter(x["usage"]) for x in rows), Counter())
    return {
        "grant": g.digest(log.cfg),
        "manifest": g.MANIFEST,
        "head": log.head,
        "route": [log.cfg["method"], log.cfg["reasoning"]],
        "charged": log.count,
        "dispatched": len(rows),
        "valid": len(rows),
        "reviewed": len(log.reviews),
        "events": len(log.log),
        "distinct_threads": len({x["session"] for x in rows}),
        "distinct_turns": len({x["turn"] for x in rows}),
        "notices": sum(len(x["notices"]) for x in rows),
        "resubmissions": 0,
        "judge_calls": 0,
        "provider_switches": 0,
        "remaining": 0,
        "closed": True,
        "action_counts": dict(Counter(x["action"] for x in rows)),
        "cli_usage": {k: usage[k] for k in rows[0]["usage"]},
        "elapsed_total_s": sum(x["elapsed_s"] for x in rows),
        "packet_bytes": sum(x["bytes"] for x in rows),
        "raw_response_bytes": sum(x["raw_bytes"] for x in rows),
        "rows": rows,
    }


def verified_inbox(log, work):
    """Only the original reference and real, explicitly reviewed deliveries."""
    bodies = {}
    marks = {"B": g.read("review/references.json")[work.name]}
    expected = {"B": log.cfg["prechecked_reference"][work.name]["review"]}
    for i, (name, arm) in enumerate(g.ORDER, 1):
        if name != work.name:
            continue
        proof = log.results[i]["content"]["proof"]
        review = log.reviews[i]["content"]
        bodies[arm] = proof["delivery"]["raw"]
        marks[arm] = review["review"]["evidence"]
        expected[arm] = review["decision"]
    src, texts, _ = meter.prepare(work, bodies)
    require(set(bodies) == {"C", "D"} and src.draft == texts["A"], "Incomplete actual roles")
    inbox = {}
    for key in "BCD":
        entry, decision = scope.pack(work, texts[key], marks[key])
        require(
            expected[key] == decision and decision["status"] in ("review_pass", "identity"),
            "Source evidence changed",
        )
        if entry is not None:
            token, value = entry
            require(token not in inbox or inbox[token] == value, "Conflicting review")
            inbox[token] = value
    require(set(inbox) == set(meter.checks(work, bodies)), "Unreviewed edit or non-source judgment")
    _, check = meter.assess(work, bodies, inbox)
    require(
        all(check["statuses"][k] == expected[k] for k in "BCD")
        and all(check["delivered_ids"][k] == g.sha(texts[k]) for k in "ABCD"),
        "Safety drift",
    )
    return bodies, inbox, texts, marks


def diff(work, n, row):
    """Descriptive changes only. Do not turn edit distance or word counts into quality."""
    out = {"proposal": g.sha(row["body"]), "action": row["action"], "site": n}
    if n is None:
        require(row["body"] == work.draft and row["undo"] is None, "Broken KEEP")
        return out
    old = work.paragraphs[n - 1]
    begin, end, before = row["undo"]["reverse"][0]
    new = row["body"][begin:end]
    require(
        old == before
        and codec.undo(row["body"], row["undo"]) == work.draft
        and work.draft[:begin] + new + work.draft[begin + len(old) :] == row["body"],
        "Bad edit",
    )
    wx, wy = old.split(), new.split()
    edits = [
        (" ".join(wx[a:b]), " ".join(wy[c:d]))
        for op, a, b, c, d in SequenceMatcher(None, wx, wy, autojunk=False).get_opcodes()
        if op != "equal"
    ]
    return out | {
        "before": old,
        "after": new,
        "change_chunks": [list(p) for p in edits],
        "words": [len(wx), len(wy)],
        "left": work.paragraphs[n - 2] if n > 1 else None,
        "right": work.paragraphs[n] if n < len(work.paragraphs) else None,
        "restore": row["undo"],
    }


def calculate(log):
    audit = ledger(log)
    answers = []
    examples = []
    decks = [{}, {}]
    for name, w in log.reg.works.items():
        bodies, inbox, texts, marks = verified_inbox(log, w)
        outcome = meter.outcomes(w, bodies, inbox)
        for r in outcome["comparisons"].values():
            require(
                (r["raw"], r["score"]) in (("missing", "unknown"), ("identical", "identical"))
                and not r["fallback"],
                "Unobserved human vote",
            )
        views = meter.reading_views(w, bodies, inbox)
        count = len(set(texts.values()))
        require(len(views[0]) == len(views[1]) == count * (count - 1) // 2, "Duplicate delivery")
        for view, cards in zip(decks, views, strict=True):
            view[name] = cards
        answers.append({"name": name, "pairs": len(views[0]), **outcome})
        targets = {}
        for n, (label, arm) in enumerate(g.ORDER, 1):
            if name != label:
                continue
            row = log.reg.render(n, bodies[arm])
            targets[arm] = diff(w, row["position"], row) | {
                "attempt": n,
                "review": marks[arm],
                "evidence": log.reviews[n]["id"],
                "binding": log.results[n]["id"],
            }
        examples.append(
            {
                "name": name,
                "title": w.intent["title"],
                "intent": w.intent,
                "focus": w.focus,
                "source": g.sha(w.draft),
                "versions": {k: g.sha(t) for k, t in texts.items()},
                "reference": marks["B"],
                "writers": targets,
            }
        )
    summary = meter.aggregate(answers)
    bounds = {}
    for arm in "BCD":
        positives = [r for r in answers if r["function"] != "restraint"]
        possible = [
            r["name"] for r in positives if r["comparisons"][arm + "/A"]["raw"] == "missing"
        ]
        bounds[arm] = {
            "support": [0, len(possible)],
            "denominator": len(positives),
            "unmeasured_differences": possible,
            "omit_one_upper": {r["name"]: len(set(possible) - {r["name"]}) for r in positives},
        }
        if arm in "CD":
            require(
                summary[arm]["possible"] == len(possible)
                and not summary[arm]["eligible_to_replicate"],
                "Primary endpoint drift",
            )
    data = {
        "protocol": "W1.1",
        "closing_head": log.head,
        "source_assessor": scope.PARENT,
        "reader_submissions": 0,
        "unique_pairs": sum(r["pairs"] for r in answers),
        "rows": answers,
        "frozen_aggregate": summary,
        "distinct_gain_bounds": bounds,
        "production": False,
        "promotion": False,
        "training": False,
    }
    return audit, data, examples, decks


def run(verify=True):
    log = journal.load(g.Registry())
    audit, data, examples, decks = calculate(log)
    for name, item in [("accounting", audit), ("outcomes", data), ("edits", examples)]:
        g.matches("analysis/" + name + ".json", item, verify)
    return log, audit, data, examples, decks
