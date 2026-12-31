"""Optional matched research branch. Only local cached or simulated deliveries are accepted.

The editor never sees this host, the challenge set, ledger, memory or the judge. No live
authority, user ballots, automatic selection, campaign migration or deployment path.
"""

from __future__ import annotations

import fcntl
import os
import re
import time
from collections import Counter, defaultdict

from sandbox.edit_policy import select_edits, source_id
from scripts import prose_experience as memory
from scripts import research_a1_review as review
from scripts import research_evidence as history
from scripts import research_schedule as schedule
from scripts import research_stops as stops
from scripts import story_contract as v5
from scripts.datasets.local_research.view import private
from scripts.main4 import alignment, forms, nomination
from scripts.main4.common import encode, require, sha
from scripts.main4_calibration import anchors, channels, controlled, reading
from scripts.main4_calibration import representation as rep
from scripts.main4_readers.evidence import judgment_loop
from scripts.prose_common import json_reply, read_json
from scripts.research_cases import digest
from scripts.research_ledger import Ledger, Pending, transaction
from scripts.sealed_exclusion import Exclusion

MODE = "protected-paragraph-offline-1"
RULES = {
    "slots": "Keep each replacement within its own sentence. Do not move information between fields.",
    "paragraph": "You may combine, split, reorder and redistribute sentences. Delete only redundant wording.",
    "fusion": "Make a two-sentence paragraph by combining linked beats, or KEEP. Preserve all commitments.",
}
ARMS = {"slots": "base", "paragraph": "challenger", "fusion": "challenger"}
NET = {"candidate": "candidate", "other": "other", "tie": "tie"}
WEAK = ("framing", "repetition", "cadence")


def locate(data, scope):
    if scope == "intact":
        return rep.region(data)
    require(scope == "window", "Unknown opportunity")
    # A separate stratum for longer paragraphs. Never cut across paragraphs or dialogue.
    draft = data["ai_draft"]
    choices = []
    start = 0
    for para in draft.split("\n\n"):
        ends = sorted(set(alignment.sentence_ends(para)))
        if len(ends) > 4:
            for a, b in zip(ends, ends[3:]):
                span = para[a:b]
                t = span.strip()
                if not t or re.search(r'["“”‘\n]', span):
                    continue
                try:
                    box = rep.region(dict(ai_draft=t))
                except ValueError:
                    continue
                at = start + a + span.index(t)
                choices.append((nomination.rank(t)[0]["combined"], -at, box))
        start += len(para) + 2
    require(choices, "No three-sentence window")
    _, offset, box = max(choices, key=lambda x: x[:2])
    return dict(
        start=-offset,
        end=box["end"] - offset,
        sites=[(a - offset, b - offset) for a, b in box["sites"]],
    )


def source(work, data, *, clean=False, locks=(), scope="intact"):
    """Bind the exact opportunity once. The assessment of weakness is only a hypothesis."""
    require(
        set(data) == {"context_before", "ai_draft"}
        and isinstance(work, str)
        and work.strip()
        and isinstance(data["context_before"], str)
        and type(clean) is bool,
        "Scope",
    )
    draft = data["ai_draft"]
    anchors.locks_intact(draft, draft, locks)
    target = locate(data, scope)
    p = draft[target["start"] : target["end"]]
    cue = nomination.rank(p)[0]
    kind = (
        "repetition"
        if cue["echo"] > cue["frames"] * 3
        else "framing"
        if cue["frames"]
        else "cadence"
    )
    return dict(
        data=data,
        work=digest(work),
        scene=digest(draft),
        locks=list(locks),
        defect="clean" if clean else kind,
        scope=scope,
        region=target,
        strength=cue["combined"],
    )


def form(method):
    require(method in RULES, "Unknown intervention")
    return "slots" if method == "slots" else "paragraph"


def writer(case, method):
    data = case["data"]
    arm = form(method)
    box = case["region"]
    a, b = box["start"], box["end"]
    template = rep.request(data | dict(ai_draft=data["ai_draft"][a:b]), arm)
    payload = forms.projected(template) | data | dict(paragraph_start=a)
    common = (
        rep.COMMON
        if case["scope"] == "intact"
        else rep.COMMON.replace("marked paragraph", "marked three-sentence span")
    )
    require(set(data) == {"ai_draft", "context_before"}, "Private metadata")
    if case["locks"]:
        payload["author_locks"] = case["locks"]
    return forms.packet(
        common
        + rep.FORMAT[arm]
        + " "
        + RULES[method]
        + " Preserve any author locks verbatim and in order.",
        payload,
        template["schema"],
    )


def match(case, method):
    return schedule.match_key(
        dict(
            task=case["scene"],
            tier="strong" if case["defect"] == "clean" else "poor",
            task_kind="line_edit",
            input_digest=digest(case["data"]),
            scope=digest([case["region"], case["locks"]]),
            writer="offline",
            judge=v5.STORY_RUBRIC,
            rubric=reading.VERSION,
            role="development",
            allowed_inputs=list(case["data"]),
            method_family=method,
            sampling={"strategy": "offline"},
            budget=0,
            calls=0,
        )
    )


def assemble(case, method, raw):
    data = case["data"]
    draft = data["ai_draft"]
    a, b = case["region"]["start"], case["region"]["end"]
    if case["scope"] == "intact":
        r = rep.assemble(data, form(method), raw)
    else:
        # Parse the target alone. No artificial paragraph boundaries in role projections.
        # Recheck actual scene, joins and length envelope before judging the result.
        r = rep.assemble(
            dict(ai_draft=draft[a:b], context_before=data["context_before"]), form(method), raw
        )
        target = r["text"]
        r["source"] = sha(encode(data))
        r["text"] = draft[:a] + target + draft[b:]
        if r["allow_judgment"]:
            edit = dict(start=a, end=b, text=target, source_id=source_id(draft, a, b))
            verified = select_edits(draft, [edit], policy="revision")
            if (
                verified["rewritten_text"] != r["text"]
                or len(verified["applied"]) != 1
                or not 0.75 * len(rep.words(draft))
                <= len(rep.words(r["text"]))
                <= min(2500, 1.3 * len(rep.words(draft)))
            ):
                r.update(status="host_veto", allow_judgment=False)
            r["shadow"] = anchors.inspect(
                draft[a:b], target, context=data["context_before"] + "\n\n" + draft[:a] + draft[b:]
            )["action"]
    if r["changed"]:
        r["target_sentences"] = (
            len(
                set(
                    alignment.sentence_ends(
                        r["text"][
                            case["region"]["start"] : case["region"]["end"]
                            + len(r["text"])
                            - len(draft)
                        ]
                    )
                )
            )
            - 1
        )
        if not anchors.locks_intact(draft, r["text"], case["locks"]):
            raise Halt("protected_text")
    if r["allow_judgment"]:
        fields = forms.parse(writer(case, method)["schema"], raw, 16000)
        if (
            method == "slots"
            and any(
                len(set(alignment.sentence_ends(t.strip()))) != 2
                for t in fields.values()
                if t.strip() != "KEEP"
            )
            or method == "fusion"
            and r["target_sentences"] != 2
        ):
            r.update(status="invalid", allow_judgment=False)
        elif not r["legacy"]:
            r.update(status="anchor_veto", allow_judgment=False)
    return r


def ballot(a, b, ctx, items):
    """Map a validated order pair to the existing attribution channel without changing the reader."""
    result = reading.reconcile(ctx, a, b, items)

    def vote(v, i):
        problem = v["problem"]
        fault = problem in ("invalid_evidence", "cost_evidence", "unexpected_evidence")
        return dict(
            order=i,
            ticket=items[i]["session"],
            response=v["signature"],
            reason="invalid_evidence" if fault else problem,
            sites=v["sites"],
            quote_changed_ratio=v["quote_fraction"] or 0,
            vote=v["raw"],
        )

    return dict(
        votes=[vote(v, i) for i, v in enumerate(result["votes"])],
        material_win=result["qualified"],
        shared_changes=result["shared"],
        decision=NET.get(result["net"], "unknown"),
        raw=result["raw"],
        net=result["net"],
        costs=[v["severity"] for v in result["votes"]],
        scope=result["scope"],
        problems=[v["problem"] for v in result["votes"] if v["problem"]],
    )


class Halt(RuntimeError):
    pass


def freeze(discovery, challenge, *, mode, seconds):
    require(
        mode == MODE
        and 2 <= len(discovery) <= 6
        and 0 <= len(challenge) <= 3
        and type(seconds) is int
        and 0 < seconds <= 3600,
        "Explicit bounded offline study required",
    )
    combined = [*discovery, *challenge]
    require(
        len({c["scene"] for c in combined}) == len(combined)
        and not {c["work"] for c in discovery} & {c["work"] for c in challenge},
        "Contamination",
    )
    require(len({c["scope"] for c in combined}) == 1, "Do not pool different scopes")

    def norm(c):
        return " ".join(rep.words(c["data"]["ai_draft"].casefold()))

    require(len({norm(c) for c in combined}) == len(combined), "Duplicate passage")
    for c in combined:
        require(
            set(c["data"]) == {"ai_draft", "context_before"}
            and c["region"] == locate(c["data"], c["scope"])
            and digest(c["data"]["ai_draft"]) == c["scene"]
            and c["defect"] in (*WEAK, "clean")
            and match(c, "slots")
            and match(c, "slots") == match(c, "paragraph"),
            "Unmatched opportunity",
        )
    # Reserve one comparison at a time. Full paired discovery = 2 writers, 2 v5, 6 reads.
    # Reserve single frozen transfer against draft only = 1 writer, 1 v5, 2 reads.
    n, t = len(discovery), len(challenge)
    roles = dict(writer=2 * n + t, judge=8 * n + 3 * t, research=0, repair=0)
    return dict(
        mode=mode,
        panel=digest(combined),
        challenge=len(challenge),
        discovery=len(discovery),
        rules=digest(RULES),
        v5=sha(v5.PROMPT),
        reader=sha(encode([reading.TASK, reading.FORM])),
        seconds=seconds,
        caps=roles,
        live=0,
        promotion=False,
    )


def snapshot(root):
    path = root / "attempts/reservations.json"
    return read_json(path) if path.exists() else {"attempts": {}, "slots": {}}


def reconcile(root, plan):
    state = snapshot(root)
    attempts = state["attempts"]
    if attempts:
        require(
            state["config"] == dict(campaign=digest(plan), caps=plan["caps"], per_arm=plan["caps"])
            and set(attempts) == {s["key"] for s in state["slots"].values()},
            "Ledger mismatch",
        )
    pending = 0
    roles = Counter()
    verified = set()
    sessions = set()
    for k, a in attempts.items():
        roles[a["resource"]] += 1
        if a["status"] != "verified":
            pending += 1
            continue
        rec = read_json(root / f"attempts/{k}.json")
        require(
            a["audit"] == digest(rec)
            and rec["key"] == k
            and rec["checksum"] == digest(rec["response"]),
            "Broken receipt",
        )
        verified.add(k)
        sessions.add(rec["response"]["session"])
    require(
        len(sessions) == len(verified) and all(n <= plan["caps"][r] for r, n in roles.items()),
        "Cross-session reuse or accounting overrun",
    )
    if not pending:
        require(
            verified == {p.stem for p in (root / "attempts").glob("?" * 64 + ".json")},
            "Missing ledger",
        )
    return dict(
        simulated=len(attempts),
        roles=dict(roles),
        pending=pending,
        verified=len(verified),
        unused=sum(plan["caps"].values()) - len(attempts),
        live=0,
    )


class Replay:
    """Ledger-backed packet lookup. The tape is keyed by the *exact* role projection."""

    def __init__(self, root, plan, tape, clock):
        self.root = root
        self.plan = plan
        self.tape = tape
        self.clock = clock
        self.sessions = set()
        self.counts = Counter()
        self.health = Counter()
        self.ledger = Ledger(root / "attempts", digest(plan), plan["caps"], plan["caps"])

    def check(self):
        if (self.root / "STOP").exists() or (self.root / "OPERATOR_STOP").exists():
            raise Halt("operator")
        if not self.plan["started"] <= self.clock() < self.plan["started"] + self.plan["seconds"]:
            raise Halt("wall")

    def outcome(self, kind):
        self.health[kind] += 1
        step = stops.StopPolicy.DISCOVERY.decide(
            kind,
            degenerations=self.health["degeneration"],
            invalid_measurements=self.health["invalid_measurement"],
        )
        if step.stop_campaign:
            raise Halt(step.stop_campaign)

    def issue(self, case, method, stage, packet, i=0):
        self.check()
        key = sha(encode(packet))
        role = "writer" if stage == "writer" else "judge"

        def send():
            self.check()
            if key not in self.tape:
                raise Pending("No cached delivery")
            return self.tape[key]

        def bound(x):
            return (
                set(x) == {"request", "session", "response"}
                and x["request"] == key
                and isinstance(x["response"], str)
                and forms.nonempty(x["session"], 128)
            )

        r = self.ledger.call(
            ARMS[method],
            case["scene"],
            stage,
            "offline",
            dict(mode=MODE, method=method),
            packet,
            i,
            role,
            send,
            bound,
        )
        require(r["session"] not in self.sessions, "Repeated session")
        self.sessions.add(r["session"])
        self.counts[stage] += 1
        self.check()
        return r


def quality(bus, case, key, a, b, stage):
    ctx = case["data"]["context_before"]
    items = []
    for i, p in enumerate(reading.pair(ctx, a, b)):
        r = bus.issue(case, key, stage, p, i)
        if judgment_loop(r["response"], reading.VERSION):
            raise Halt("judge_failure")
        items.append(r)
    assessed = ballot(a, b, ctx, items)
    if set(assessed["problems"]) & {"cost_evidence", "unexpected_evidence", "invalid_evidence"}:
        bus.outcome("invalid_measurement")
    return assessed


def evaluate(bus, case, methods):
    """Same scope and v5 gate, one reading per distinct cleared output. No judge sees an arm name."""
    data = case["data"]
    draft = data["ai_draft"]
    rows, meta, cache = {}, {}, {}
    for k in methods:
        r = bus.issue(case, k, "writer", writer(case, k))
        a = assemble(case, k, r["response"])
        if a["status"] == "degeneration":
            bus.outcome("degeneration")
        ok = a["allow_judgment"]
        meta[k] = {
            name: a.get(name)
            for name in (
                "status",
                "shadow",
                "legacy",
                "magnitude",
                "changed_fields",
                "target_sentences",
                "target_delta",
                "raw_hash",
            )
        }
        text = a["text"] if ok else draft
        meta[k]["output"] = digest(text)
        reason = {
            "keep": "keep",
            "invalid": "invalid",
            "echo": "invalid",
            "degeneration": "invalid",
        }.get(a["status"], "veto")
        result = dict(
            rewritten_text=text,
            outcome="applied" if ok else reason,
            accepted=int(ok),
            llm_calls=1,
            selected=1,
            diagnostics=dict(pool_size=1, degeneration=a["status"] == "degeneration"),
        )
        judge = dict(gate="skipped", reason=reason, comparisons={})
        if ok and text in cache:
            judge = dict(cache[text], reused=True)
        elif ok:
            packet = controlled.packet(dict(data, revision=text), "v5")
            raw = bus.issue(case, k, "fidelity", packet)["response"]
            audit = v5.validate(json_reply(raw), data, text)
            if judgment_loop(raw, "v5", data=data, revision=text):
                raise Halt("judge_failure")
            if audit["gate"] == "input_conflict":
                raise Halt("input_conflict")
            judge.update(
                story_audit=audit,
                gate=audit["gate"],
                unchanged_obligations=review._unchanged_obligations(data, text, audit),
            )
            if audit["gate"] == "passed":
                judge["comparisons"]["draft"] = quality(bus, case, k, text, draft, "draft")
            cache[text] = judge
        rows[k] = dict(result=result, judge=judge)
    left = rows[methods[0]]
    right = rows[methods[-1]]
    events = [stops.case_event(r["result"], r["judge"]) for r in rows.values()]
    different = left["result"]["rewritten_text"] != right["result"]["rewritten_text"]
    direct = None
    if (
        len(rows) == 2
        and different
        and "gain" in events
        and all(e in ("gain", "draft_preferred", "tie") for e in events)
    ):
        x, y = right["result"]["rewritten_text"], left["result"]["rewritten_text"]
        direct = quality(bus, case, methods[-1], x, y, "direct")
        right["judge"]["comparisons"]["base"] = direct
    observations = {}
    for k, r in rows.items():
        compare = k != methods[0]
        obs = channels.observe(
            case["work"],
            case["scene"],
            [MODE, k, RULES[k]],
            draft,
            r,
            incumbent=left if compare else None,
            comparator="slots" if compare else None,
        )
        if obs["hard"]:
            raise Halt(obs["hard"])
        observations[k] = obs
        e = r["judge"]["comparisons"].get("draft", {})
        meta[k].update(
            quality={
                key: e[key] for key in ("raw", "net", "costs", "problems", "scope") if key in e
            },
            reused=bool(r["judge"].get("reused")),
        )
    return dict(
        defect=case["defect"],
        scene=case["scene"],
        work=case["work"],
        arms=meta,
        observed=observations,
        different=different,
        diagnostics=history.diagnostics(rows),
        direct=direct["net"] if direct else "unmeasured",
    )


def remember(root, guard, result):
    """A local, campaign-specific procedural observation. Never store prose or human keys."""
    method = next(reversed(result["observed"]))
    item = result["observed"][method]
    event = item["absolute_event"]
    same = not result["different"] and result["defect"] != "clean"
    cue = (
        "converged"
        if same
        else "risk"
        if event == "new_harm"
        else "draft"
        if event == "gain"
        else "tested"
    )
    obs = dict(
        mechanism=method,
        defect=result["defect"],
        event=event,
        axes=item["absolute_axes"],
        direct=result["direct"],
        converged=same,
        simulated=True,
    )
    ref = digest([result["scene"], obs])[:20]
    label = " ".join([cue, method, result["defect"]])
    note = {
        "converged": "Try changing sentence boundaries on the next fresh opportunity.",
        "risk": "Retain the counterexample before considering transfer.",
        "draft": "Inspect adverse evidence before testing this scope on other material.",
        "tested": "Keep this exposure in the denominator.",
    }[cue]
    lesson = memory._lesson(
        label, note, [ref], "no observed effect", "medium", "offline intervention"
    )
    history.publish(
        root / "branch",
        guard,
        dict(
            source=digest(result),
            citations=[dict(id=ref, observation=obs, family="hybrid")],
            lessons=[lesson],
        ),
    )


def propose(lessons, prior):
    # Retrieval changes the intervention, not its score. Freeze a structural contrast.
    method = "paragraph"
    reason = "protected_exploration"
    if any(x["cue"].startswith("converged paragraph ") for x in lessons):
        method = "fusion"
        reason = "different_boundaries"
    if prior and "fusion" in prior[-1]["observed"]:
        method = "fusion"
    return method, reason


def aggregate(rounds):
    """Avoid averaging specialist evidence across mechanisms or erasing failed opportunities."""
    by = defaultdict(list)
    counts = defaultdict(Counter)
    exemplars = {}
    for r in rounds:
        for k, obs in r["observed"].items():
            label = k + "/" + r["defect"]
            c = counts[label]
            c["eligible"] += 1
            c[obs["absolute_event"]] += 1
            c["distinct"] += r["different"] and bool(obs["retained"])
            c["resegmented"] += r["arms"][k]["target_sentences"] not in (None, 3)
            if r["defect"] == "clean":
                c["restraint"] += obs["absolute_event"] == "keep"
                continue
            by[k].append(obs)
            if obs["absolute_event"] == "gain" and not r["arms"][k]["reused"]:
                exemplars.setdefault(label, []).append(
                    dict(
                        scene=r["scene"],
                        output=r["arms"][k]["output"],
                        direct=obs["relative"],
                        work=r["work"],
                    )
                )
    for c in counts.values():
        c["gain_per_eligible"] = c["gain"] / c["eligible"]
    return dict(
        techniques={k: channels.assess(v) for k, v in by.items()},
        specialists=dict(counts),
        examples=exemplars,
        works=len({r["work"] for r in rounds}),
    )


def next_step(rounds, *, remaining):
    summary = aggregate(rounds)
    events = [o for r in rounds for o in r["observed"].values()]
    health = stops.StopPolicy.DISCOVERY.decide(
        "keep",
        degenerations=sum(o["absolute_event"] == "degeneration" for o in events),
        invalid_measurements=sum(o["invalid_judge"] for o in events),
    )
    if health.stop_campaign:
        return health.stop_campaign, None
    if any(
        r["defect"] == "clean" and any(o["retained"] for o in r["observed"].values())
        for r in rounds
    ):
        return "control_regression", None
    stats = summary["techniques"]
    if any(
        t["next_step"] in ("retire_implementation", "pause_implementation") for t in stats.values()
    ):
        return "implementation_boundary", None
    if (
        len(rounds) >= 2
        and all(not r["different"] for r in rounds[-2:])
        and "fusion" in rounds[-1]["observed"]
    ):
        return "mechanisms_converged", None
    if remaining:
        return "discover", None
    for method, record in stats.items():
        if record["next_step"] == "challenge":
            return "challenge", method
    if any(record["next_step"] == "review_harm_before_challenge" for record in stats.values()):
        return "counterexample", None
    if any(record["next_step"] == "explore_draft_lead" for record in stats.values()):
        return "draft_only", None
    if any(t["absolute"]["gains"] for t in stats.values()):
        return "no_relative_gain", None
    if any(o["clear"] for o in events) and not any(
        o["absolute_event"] in ("gain", "draft_preferred") for o in events
    ):
        return "indistinguishable", None
    return "plateau", None


def _record(root, name, item):
    # Existing atomic ledger transactions also protect the per-round provenance.
    with transaction(root, name, {}) as saved:
        if saved:
            require(saved == item, "Changed run or receipt")
        else:
            saved.update(item)


def close_marker(stop, reason):
    if not stop.exists():
        with stop.open("x") as f:
            f.write(reason + "\n")
            f.flush()
            os.fsync(f.fileno())


def run(root, discovery, challenge, tape, *, mode, seconds=300, clock=time.time, checkpoint=None):
    """Exercise the actual scheduling, evidence, receipts and stops using a local response map.

    No path dispatches. A clean interruption can resume this exact plan by replaying the
    receipts. Missing or unsettled deliveries end the run. A STOP can never be cleared here.
    """
    private(root)
    require(type(tape) is dict and os.environ.get("HARNESS2_NO_DOTENV") == "1", "Local cache only")
    definition = freeze(discovery, challenge, mode=mode, seconds=seconds)
    with (root / "branch.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        stop = root / "STOP"
        require(not stop.exists() and not (root / "close.json").exists(), "Closed run")
        saved = root / "plan.json"
        require(saved.exists() or not (root / "attempts").exists(), "Missing plan")
        plan = definition | dict(started=read_json(saved)["started"] if saved.exists() else clock())
        _record(root, "plan", plan)
        bus = Replay(root, plan, tape, clock)
        guard = Exclusion()
        rounds = []
        tests = []
        status = "integrity"
        selected = None
        try:
            if reconcile(root, plan)["pending"]:
                raise Halt("delivery")
            initial = len(snapshot(root)["attempts"])
            done_before = {p.name for p in root.glob("round-*.json")}
            require(
                done_before == {f"round-{i}.json" for i in range(len(done_before))},
                "Missing rounds",
            )
            checkpoint_cost = sum(
                sum(read_json(root / name)["usage"].values()) for name in done_before
            )
            require(checkpoint_cost == initial, "Partial or missing receipt inventory")
            saved_history = root / "branch/verified.json"
            if saved_history.exists():
                prior_history = read_json(saved_history)["entries"]
                history.verify(prior_history, guard)
                require(
                    [entry["payload"]["source"] for entry in prior_history]
                    == [
                        digest(read_json(root / f"round-{j}.json")) for j in range(len(done_before))
                    ],
                    "Unbound reflection history",
                )
            else:
                require(not done_before, "Lost branch history")
            for i, c in enumerate(discovery):
                bus.check()
                # Only retrieve evidence that was available before this opportunity.
                lessons = (
                    history.retrieve(root / "branch", guard) if i and i >= len(done_before) else []
                )
                path = root / f"round-{i}.json"
                if path.exists():
                    log = read_json(path)
                    method, why = log["method"], log["reason"]
                else:
                    require(initial <= len(bus.sessions), "Unrecognized earlier slots")
                    method, why = propose(lessons, rounds)
                require(method in ("paragraph", "fusion"), "Unregistered arm")
                before = bus.counts.copy()
                r = evaluate(bus, c, ("slots", method))
                used = dict(bus.counts - before)
                require(
                    sum(used.values()) <= 10
                    and used.get("writer") == 2
                    and used.get("fidelity", 0) <= 2
                    and used.get("draft", 0) <= 4
                    and used.get("direct", 0) <= 2,
                    "Comparison ceiling",
                )
                r.update(usage=used, method=method, reason=why)
                rounds.append(r)
                _record(root, f"round-{i}", r)
                remember(root, guard, r)
                n = i + 1
                status, selected = next_step(rounds, remaining=n < len(discovery))
                if checkpoint and path.name not in done_before:
                    checkpoint(n)
                if status != "discover":
                    break
            if status == "challenge" and challenge:
                passed = True
                for c in challenge:
                    before = bus.counts.copy()
                    row = evaluate(bus, c, (selected,))
                    row.update(usage=dict(bus.counts - before))
                    require(sum(row["usage"].values()) <= 4, "Challenge ceiling")
                    tests.append(row)
                    event = row["observed"][selected]["absolute_event"]
                    if c["defect"] == "clean" and event != "keep":
                        raise Halt("control_regression")
                    passed &= event == ("keep" if c["defect"] == "clean" else "gain")
                    if event in ("new_harm", "invalid_measurement", "degeneration"):
                        break
                status = (
                    "transfer_observed"
                    if passed
                    and any(c["defect"] != "clean" for c in challenge)
                    and any(c["defect"] == "clean" for c in challenge)
                    else "challenge_failed"
                )
            bus.check()
        except Halt as stop_reason:
            status = str(stop_reason)
        except Pending:
            status = "delivery"
        except (KeyError, TypeError, ValueError, RecursionError, OSError):
            status = "integrity"
        except KeyboardInterrupt:
            status = "operator"
        try:
            accounts = reconcile(root, plan)
        except (OSError, ValueError, KeyError, TypeError):
            close_marker(stop, "accounting")
            raise
        if len(bus.sessions) != accounts["verified"] and status not in stops.HARD:
            status = "accounting"
        help_text = None
        if status == "indistinguishable":
            help_text = "Test reversed reading against disjoint existing human edit rankings before selecting another winner."
        output = dict(
            status=status,
            plan=digest(plan),
            rounds=rounds,
            transfer=tests,
            method=selected,
            discovery=aggregate(rounds),
            challenge=aggregate(tests),
            accounting=accounts,
            assistance=help_text,
            simulated=True,
            winner=None,
            promotion=False,
            closed=True,
        )
        _record(root, "close", output)
        close_marker(stop, digest(output))
        return output
