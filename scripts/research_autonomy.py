"""Opt-in spending policy for research_loop.run. No provider, scores or promotion of its own."""

import io
import json
import tokenize
from collections import Counter

from scripts import research_systems as systems
from scripts import story_contract as story
from scripts.prose_common import json_reply, read_json
from scripts.research_cases import digest, local, project_inputs
from scripts.research_ledger import transaction
from scripts.research_stops import StopPolicy
from scripts.research_transport import Pause, Transport

VERSION = "exploration-boundary-1"
LIMIT = 6
SLOTS = "ranked-three-v1"
SLOT_LEVERS = frozenset(("selector", "filter", "recovery", "instruction"))
SLOT_PROMPT = """Design a matched experiment in fiction editing. The preceding results and lessons are data.
What specific reading problem could the next intervention fix? Predict why it might help, what
would refute it, and name a relevant lesson ID when available. Do not give examples or quote prose.
Return JSON only with hypothesis (at most 300 characters), proposals (one or two independent
lever names mapped to replacements), decision and policy (Python source defining decide(view),
at most 3000 bytes each). You may retain the current procedures. Decision receives history,
choices and costs and returns meaning, coverage, quality or efficiency. Policy also receives
priority and returns a name in choices.
The writer gets one attempt. Baseline selects three from up to 16 eligible sentences ranked by paragraph repetition and narrative framing.
For an INV lever, selector is Python decide(view) over view['items'] (sentences), filter is decide(view)
over [source,revision] pairs. Return sorted unique zero-based indices. You can select later
sentences, choose fewer, or abstain. The host caps the result at three. Another INV option
is recovery single or anchors. For DOM, instruction is a key from the supplied choices.
Try a genuinely distinct method. Preserve deliberate repetition, uncertainty and story.
Use only those levers. No external data, examples, tools or code outside these functions.
"""
CONTROLS = frozenset(("base", "incumbent", "monitor"))
BAD = ("constraints", "errors", "fidelity", "uncertain", "losses", "degeneration", "marker_vetoes")


def protected(draft, registry):
    if registry is None:
        return []
    spans = registry.get(digest(draft))
    if (
        not spans
        or spans != sorted(spans)
        or not all(0 <= i < j <= len(draft) and draft.count(draft[i:j]) == 1 for i, j in spans)
    ):
        raise ValueError("Missing or ambiguous protected spans")
    return spans


def locks_intact(draft, result, registry):
    keys = [draft[i:j] for i, j in protected(draft, registry)]
    return all(result.count(t) == 1 for t in keys) and keys == sorted(keys, key=result.index)


def slot_pool(draft, registry=None):
    """Reuse the broad grammar, visiting each ranked paragraph before coming back for seconds."""
    from scripts.main4 import nomination
    from scripts.provisional_seed import revision

    locks = protected(draft, registry)
    groups = {}
    offset = 0
    for n, paragraph in enumerate(draft.split("\n\n"), 1):
        spans = revision.request(paragraph, selection="broad")[0]
        groups[n] = [
            (offset + x, offset + y)
            for x, y in spans
            if not any(max(offset + x, i) < min(offset + y, j) for i, j in locks)
        ]
        offset += len(paragraph) + 2
    ordered = nomination.shortlist(nomination.rank(draft), "combined", len(groups))
    rows = [groups[t["paragraph"]] for t in ordered]
    return [r[k] for k in range(16) for r in rows if k < len(r)][:16]


def same_sites(drafts, base, alternative, registry=None, *, structural=False):
    """A selector with identical effective addresses adds no treatment on this panel."""
    from scripts.research_editor import choose

    for text in drafts:
        sites = slot_pool(text, registry)
        items = [text[i:j] for i, j in sites]
        extra = {}
        if structural:
            from scripts.research_a1_review import metadata
            extra["meta"] = metadata(text, sites)
        if choose(base, items, **extra)[:3] != choose(alternative, items, **extra)[:3]:
            return False
    return bool(drafts)


def enrollment(scenes, explore):
    """Bind the ordered revisions and actual model-visible inputs, not just their task aliases."""
    return digest(
        [
            [
                t,
                scenes[t]["book"],
                scenes[t]["revision"],
                project_inputs(scenes[t], supplied_outline=scenes[t].get("outline")),
            ]
            for t in explore
        ]
    )


def evidence(report):
    """Count only experimental arms. A relative numerical lead is a review request, never a win."""
    counts = Counter()
    leads = []
    for h in report["history"]:
        arm = h["arm"]
        if arm in CONTROLS:
            continue
        match = report["comparison"][arm]
        for k in (
            "assigned",
            "no_target",
            "complete_replies",
            "applied_edits",
            "literary",
            "fidelity",
            "uncertain",
            "skips",
            "constraints",
            "errors",
            "wins",
            "quality_wins",
            "losses",
            "malformed_or_truncated_replies",
            "degeneration",
        ):
            counts[k] += h.get(k, 0)
        for k in ("explicit_keep", "deliberate_keeps", "filter_keeps", "below_legacy_floor",
                  "reviewed_below_floor", "direct_gains", "direct_unknowns", "direct_losses",
                  "shared_failures", "avoided_unsafe", "rejected_edits", "rejected_bases",
                  "quote_review_cases", "readings", "split_pairs", "inconclusive", "inherited_cases",
                  "invalid_measurements", "selector_misses"):
            if k in h:
                counts[k] += h[k]
        for channel in ("complete", "diverse", "faithful"):
            counts["net_" + channel] += match.get("yield_net", {}).get(channel, 0)
        counts["procedural"] += int(match["research"])
        counts["retired_harm"] += int(h.get("retirement") == "retired_harm")
        counts["unmeasured"] += int(match["failed"])
        if (
            match["gain"] > 0
            and "transfer" not in match
            and not match.get("blocked")
            and not match["failed"]
            and not match["harm"]
            and h["literary"]
            and h["wins"]
            and h.get("qualified", h["wins"])
            and not any(h.get(k, 0) for k in BAD)
        ):
            leads.append(arm)
    return dict(counts=counts, leads=leads)


def useful_pair(history, inv, dom):
    """A discretionary merge needs two parents with some measured work and no known setback."""
    good = {h["arm"] for h in history if h["literary"] and not any(h.get(k, 0) for k in BAD)}
    return bool(good.intersection(inv) and good.intersection(dom))


def mechanism(recipe):
    """Conservatively ignore only code formatting and comments. Never execute proposed Python."""
    out = dict(recipe)
    for key in ("selector", "filter", "program"):
        source = out.get(key)
        if not source or not isinstance(source, str) or len(source) > 12000:
            continue
        try:
            out[key] = [
                (tok.type, "" if tok.type in (tokenize.INDENT, tokenize.NEWLINE) else tok.string)
                for tok in tokenize.generate_tokens(io.StringIO(source).readline)
                if tok.type not in (tokenize.COMMENT, tokenize.NL)
            ]
        except (ValueError, SyntaxError, tokenize.TokenError):
            pass  # Keep invalid programs distinct. The ordinary validator remains authoritative.
    return digest(out)


def non_gain(h, result):
    """Ignore absent opportunities and unreliable measurements when counting recurrence."""
    return (
        not result["research"]
        and not h.get("inherited_cases")
        and not h.get("inconclusive")
        and not h.get("errors")
        and not h.get("uncertain")
        and result["gain"] <= 0
        and bool(
            h["fidelity"]
            or h["literary"]
            or h["malformed_or_truncated_replies"]
            or h["echo_targets"]
            and not h["applied_edits"]
        )
    )


def filter_options(raw, base, exhausted, *, slots=False, drafts=(), registry=None, structural=False):
    """Remove repeated or out-of-profile choices. Preserve the original audit."""
    from scripts.research_editor import DOM, INV, EditorError

    try:
        response = json_reply(raw)
        options = response.get("proposals")
        if (
            not isinstance(options, dict)
            or not 1 <= len(options) <= 5
            or not set(options) <= set(INV + DOM)
        ):
            return raw, []
        kept = {}
        removed = []
        for lever, value in options.items():
            if slots and lever not in SLOT_LEVERS:
                removed.append(digest([lever, value]))
                continue
            many = lever == "paradigm" and isinstance(value, list)
            keep = []
            for v in value if many else [value]:
                target = mechanism(systems.switch(base, lever, v))
                redundant = target in exhausted or target == mechanism(base)
                if not redundant and slots and drafts and lever == "selector":
                    try:
                        redundant = (
                            not isinstance(v, str)
                            or not 0 < len(v.encode()) <= 3000
                            or same_sites(drafts, base["selector"], v, registry, structural=structural)
                        )
                    except EditorError as exc:
                        if exc.__cause__ is not None:
                            raise Pause("invalid") from exc
                        redundant = True  # out-of-range or malformed indices
                if redundant:
                    removed.append(target)
                else:
                    keep.append(v)
            if keep:
                kept[lever] = keep if many else keep[0]
        if removed:
            response["proposals"] = kept
            return json.dumps(response, sort_keys=True), removed
    except (KeyError, ValueError, TypeError):
        pass
    return raw, []


def boundary(reports, *, available, size):
    """First decisive boundary. No restart on proxy, proposal count or technical yield."""
    totals = Counter()
    invalid = degenerate = 0
    for i, r in enumerate(reports, 1):
        if any(h.get("control_regression") for h in r["history"]):
            return "control_regression", totals
        invalid += sum(h.get("invalid_measurements", 0) for h in r["history"])
        degenerate += sum(h.get("degeneration", 0) for h in r["history"])
        health = StopPolicy.DISCOVERY.decide("keep", degenerations=degenerate, invalid_measurements=invalid)
        if health.stop_campaign:
            return health.stop_campaign, totals
        state = evidence(r)
        totals.update(state["counts"])
        if state["leads"]:
            return "challenge", totals
        if r["next"].get("pending"):
            return "confirmation_unavailable", totals
        if i == LIMIT:
            if totals["assigned"] and totals["assigned"] == totals["no_target"]:
                return "no_opportunity", totals
            if not totals["literary"]:
                return ("measurement" if totals["errors"] else "no_review"), totals
            if not totals["losses"] and not totals["wins"]:
                return "indistinguishable", totals
            return "plateau", totals
    if (len(reports) + 1) * size > available:
        return "panel_exhausted", totals
    return None, totals


# A bounded exploration stop is terminal for this contract. No automatic reset on wall or quota.
HELP = {
    "judge_failure": (
        "Repeated invalid judge responses undermine measurement.",
        "Check the judge contract independently of editorial preference.",
        "Rehearse the parser offline before any new allowance.",
    ),
    "degeneration": (
        "Two degenerations triggered the campaign integrity limit.",
        "Inspect the output protocol and loop checks.",
        "Keep affected revisions withheld.",
    ),
    "unsuitable_input": (
        "The registered source or editing sites cannot support a required correction.",
        "Review the obligation, draft witness, locks and authorized editing region.",
        "Resolve the source or register suitable material under a new plan.",
    ),
    "transfer": (
        "The frozen edit earned a direct exploratory preference and preserved the restraint control.",
        "Inspect the changed passages and seek blind human calibration before replication.",
        "Close this pilot. No promotion or automatic follow-up.",
    ),
    "no_transfer": (
        "The frozen comparison did not establish both improvement and restraint.",
        "Inspect the long-scene comparison and the actual control outcome separately.",
        "Keep the inconclusive or adverse result. No replacement challenge.",
    ),
    "safety": (
        "The challenger failed a source-preservation check.",
        "Inspect the cited change before considering a different mechanism.",
        "Keep the method frozen and do not spend the challenge reserve.",
    ),
    "repeat": (
        "The proposal and its bounded repair produced no eligible new option.",
        "Review the excluded mechanisms and supply a new scope only if their failure context changed.",
        "Keep the recorded exclusions and test a materially different intervention.",
    ),
    "challenge": (
        "A matched candidate needs a disjoint adverse test.",
        "Inspect its actual changes and approve fresh challenge material only if useful.",
        "Freeze that recipe and challenge it against the same baseline.",
    ),
    "confirmation_unavailable": (
        "An existing branch needs confirmation, with no eligible reserve.",
        "Check the pending branch and supply independent eligible groups if warranted.",
        "Test the preserved branch without exposing spent groups.",
    ),
    "panel_exhausted": (
        "No unused full panel remains.",
        "Supply another independently cleared panel or close this question.",
        "Run only on the new groups.",
    ),
    "measurement": (
        "A required comparison was missing or could not be validated.",
        "Resolve invalid or missing evidence before paying for more writing.",
        "Validate the affected measurement with fixtures first.",
    ),
    "inconclusive": (
        "Valid reversed readings disagreed and no further screen remains.",
        "Report both readings and withhold any claim of improvement.",
        "Close this allowance. Seek independent evidence before repeating the comparison.",
    ),
    "no_review": (
        "No experimental work reached a literary comparison.",
        "Inspect the dominant attrition stage. Do not infer an editor loss.",
        "Retest one corrected mechanism on new material.",
    ),
    "no_opportunity": (
        "The tested selectors found no applicable sites.",
        "Check that the eligible drafts contain the intended opportunities.",
        "Compare a distinct selector against the current one on fresh data.",
    ),
    "indistinguishable": (
        "Reviewed changes yielded no material decision.",
        "Request independent blind readings of the strongest distinct changes.",
        "Use those readings to decide whether to change the method or the measurement.",
    ),
    "plateau": (
        "The exploration allowance yielded no clean relative lead.",
        "Close this direction unless new evidence supports a different mechanism.",
        "Bind a new falsifiable claim before any new run.",
    ),
    "delivery": (
        "An attempt or its accounting is unresolved.",
        "Reconcile the original receipt. Never redispatch it.",
        "Audit the ledger and stop if delivery remains ambiguous.",
    ),
    "budget": (
        "A hard resource limit was reached.",
        "Review the completed evidence. No automatic extension.",
        "Require a new bounded grant for any other question.",
    ),
    "quota": (
        "The service declined a request.",
        "Reconcile the charged refusal without resubmitting it.",
        "Close this allowance. Require a fresh grant for other work.",
    ),
    "wall": (
        "The fixed deadline has passed.",
        "Inspect the completed evidence and unfinished reservations.",
        "No automatic renewal.",
    ),
    "operator": (
        "An operator stop was observed.",
        "Retain the checkpoint and reconcile interrupted requests.",
        "No automatic restart.",
    ),
    "complete": (
        "The assigned screens are complete.",
        "Review results before any follow-up.",
        "No further work scheduled.",
    ),
}


def stop_record(reason, reports, usage):
    counts = Counter()
    for r in reports:
        counts.update(evidence(r)["counts"])
    why, recommendation, after = HELP.get(
        reason,
        (
            "The operator or a safety boundary ended this campaign.",
            "Resolve the recorded stop before considering a different run.",
            "Keep this campaign closed.",
        ),
    )
    request = {
        "challenge": "Review the changed passages in the listed receipts. Which, if any, justify a preauthorized adverse challenge?",
        "confirmation_unavailable": "Can a custodian supply at least two new independent, rights-cleared groups for the pending method?",
        "panel_exhausted": "Is there a new, approved development panel with no repeated work groups?",
        "indistinguishable": "Can two unprimed readers compare the distinct safe outputs directly against the draft?",
        "delivery": "Can the original dispatch receipt establish whether the pending attempt finished?",
    }.get(reason)
    if (reason in ("challenge", "transfer") and reports
            and reports[-1]["comparison"].get("challenger", {}).get("quote_reviews")):
        recommendation = (
            "Inspect the flagged excerpts, actual changes and attributed effects in the matched report. "
            "Withhold approval if inherited prose explains the preference."
        )
    return dict(
        request=request,
        objective="Find a safe, materially better fiction editor on matched development panels.",
        reason=reason,
        rounds=len(reports),
        tried=[r["lever"] for r in reports],
        reports=[r["receipt"] for r in reports],
        observed=dict(counts),
        leads=[
            {"round": r["round"], "arm": arm, "recipe": r["recipe_digests"][arm], "report": r["receipt"]}
            for r in reports
            for arm in evidence(r)["leads"]
        ],
        spent=usage,
        why=why,
        recommendation=recommendation,
        next_step=after,
        human_preference=None,
        independent_replication=False,
        promotion=False,
    )


class GuardedTransport(Transport):
    """Use with research_loop.run under the caller's campaign lock, after ordinary authorization.

    No CLI, provider override or new dispatch permission. The original API remains the default.
    """

    def __init__(self, root, contract, deadline, simulator=None):
        if (
            contract.get("autonomy") != VERSION
            or contract.get("slot_profile") not in (None, SLOTS)
            or contract.get("promotion") is not False
            or contract.get("judge") != story.JUDGE
            or type(contract.get("size")) is not int
            or not 2 <= contract["size"] <= 16
            or any(contract.get(k) for k in ("sprint", "watch", "study", "pilot"))
            or contract.get("first") != "auto"
            or contract.get("heldout") != "unavailable"
            or type(contract.get("rounds")) is not int
            or not 1 <= contract["rounds"] <= 12
            or contract.get("reserve") != digest([])
        ):
            raise ValueError("Explicit finite exploration with no confirmation required")
        self.boundary_file = local(root, "autonomy.json")
        self.stop_file = local(root, "STOP")
        self.parent_stop = local(root.parent, "STOP")
        self._open()
        saved = read_json(local(root, "loop.json"))
        if saved["contract"] != contract or deadline != saved["started"] + contract["wall"]:
            raise ValueError("Changed contract or clock")
        super().__init__(root, contract, deadline, simulator)
        status = local(root, "loop-status.json")
        self.prior = read_json(status) if status.exists() else {}
        if Counter(self.prior.get("usage", {})) - Counter(self.usage()):
            raise Pause("missing_ledger")
        self.screened = []
        self.retired = Counter()
        self.deferred = set()
        self.ready = False

    def _open(self):
        if self.stop_file.exists() or self.parent_stop.exists() or self.boundary_file.exists():
            raise Pause("closed")

    def _observe(self):
        from scripts import research_loop as loop

        while len(self.screened) < self.config["rounds"]:
            n = len(self.screened) + 1
            rd = local(self.root, f"round-{n:06}")
            if not (rd / "report.json").is_file():
                break
            item = read_json(local(rd, "report.json"))
            key = item.pop("receipt")
            if (
                digest(item) != key
                or item["round"] != n
                or item["confirmation"]
                or item["dispatch"]["in_flight_reservations"]
            ):
                raise ValueError("Invalid completed round")
            item["receipt"] = key

            def missing():
                raise ValueError("Missing completed snapshot")

            snapshot = loop.freeze(rd / "snapshot.json", missing)
            # A fresh question after one failed screen, not a permanent exclusion.
            self.deferred.clear()
            for h in item["history"]:
                a = h["arm"]
                if a in CONTROLS or a == "composed":
                    continue
                recipe = snapshot["arms"][a]
                if digest(recipe) != item["recipe_digests"][a]:
                    raise ValueError("Recipe binding changed")
                # Two tested non-gains per effective recipe. Missing opportunity,
                # a technical improvement and unjudged evidence are not losses.
                result = item["comparison"][a]
                if self.attributed and (
                    h.get("inconclusive") or h.get("selector_misses") or result["harm"]
                    or result["failed"] or not h.get("applied_edits")
                ):
                    self.deferred.add(mechanism(recipe))
                if not self.attributed and non_gain(h, result):
                    self.retired[mechanism(snapshot["arms"]["base"]), mechanism(recipe)] += 1
            self.screened.append(item)

    def _reason(self):
        self._observe()
        return boundary(self.screened, available=self.available, size=self.config["size"])[0]

    def check(self):
        if self.parent_stop.exists():
            raise Pause("operator")
        if self.boundary_file.exists():
            raise Pause("closed")
        if not self.ready:
            raise Pause("unbound")
        time_left = super().check()
        if self.round > len(self.screened) + 1:
            reason = self._reason()
            if reason:
                raise Pause(reason)
            if self.round != len(self.screened) + 1:
                raise Pause("invalid")
        return time_left

    def research(self, stage, prompt):
        # The host creates the structured request in research_branches.
        # Keep the model's raw response and log any separate host decision.
        self.check()
        rd = local(self.root, f"round-{self.round:06}")
        slots = self.config.get("slot_profile") == SLOTS
        if slots and stage in ("propose", "propose-repair"):
            from scripts import prose_experience as memory

            view = json.loads(prompt.splitlines()[-1])
            # Keep prior campaigns out of the proposal, even when the loop seeds a shared store.
            prior = memory._read_records(local(self.root, "memory"))
            if [digest(r) for r in prior] != [r["memory"] for r in self.screened]:
                raise Pause("invalid")
            view["lessons"] = self.index.check(memory.retrieve(None, "slots", records=prior))
            self._note(rd, "retrieved", dict(lesson_ids=[r["id"] for r in view["lessons"]]))
            instructions = SLOT_PROMPT
            if self.attributed:
                from scripts import research_a1_review as review
                view["instructions"] = review.instructions(view["instructions"])
                view["active"] = {"editor": view["active"]["editor"]}
                view.pop("research_branch", None)
                instructions = review.PROPOSE_TASK
            prompt = instructions + json.dumps(view, sort_keys=True)
        if stage == "compose":
            view = json.loads(prompt.splitlines()[-1])
            if not useful_pair(view["history"], view["INV"], view["DOM"]):
                self._note(rd, stage, dict(origin="host", attempts=0, why="no_measured_pair"))
                return json.dumps({"merge": []})  # local refusal of optional work
        if (
            stage == "propose-repair"
            and local(rd, "admission.json").exists()
            and "propose" in read_json(local(rd, "admission.json"))
        ):
            prompt = (
                "Exclude earlier ineffective or identical choices. Try a different intervention.\n"
                + prompt
            )
        original = super().research(stage, prompt)
        if stage in ("propose", "propose-repair"):
            base = json.loads(prompt.splitlines()[-1])["active"]["editor"]
            if slots:
                try:
                    parsed = json_reply(original)
                except ValueError:
                    return original
                self.index.check(parsed)
            offset = (self.round - 1) * self.config["size"]
            masked, removed = filter_options(
                original,
                base,
                {k for (parent, k), v in self.retired.items() if v >= 2 and parent == mechanism(base)}
                | self.deferred,
                slots=slots,
                structural=self.attributed,
                registry=self.config.get("slot_locks"),
                drafts=self.drafts[offset : offset + self.config["size"]] if slots else (),
            )
            if removed:
                self._note(
                    rd,
                    stage,
                    dict(origin="host", removed=removed, raw=digest(original), masked=digest(masked)),
                )
                # Filtering is a host policy, never a replacement for the exclusion check.
                if not slots:
                    self.index.check(json_reply(original))
                if stage == "propose-repair" and not json_reply(masked)["proposals"]:
                    raise Pause("repeat")
            if slots:
                try:
                    options = json_reply(masked).get("proposals")
                except ValueError:
                    return masked  # handled by the ordinary bounded repair path
                if isinstance(options, dict) and set(options) - SLOT_LEVERS:
                    raise Pause("invalid")
            return masked
        return original

    @staticmethod
    def _note(rd, stage, data):
        with transaction(rd, "admission", {}) as notes:
            if stage in notes and data != notes[stage]:
                raise Pause("invalid")
            notes[stage] = data

    def _close(self, reason):
        record = stop_record(reason, self.screened, self.usage())
        record.update(
            contract=digest(self.config), caps=self.config["caps"], wall_seconds=self.config["wall"]
        )
        with transaction(self.root, "autonomy", {}) as data:
            if data:
                raise Pause("closed")
            data.update(content=record, receipt=digest(record))
        self.stop_file.touch(exist_ok=True)
        return record

    def run(self, index, scenes, explore, started):
        """One existing continuous driver. The fixed budget, exposure list and clock survive restart."""
        from scripts import research_loop as loop

        self._open()
        cfg = self.config
        if (
            digest(cfg) != self.ledger.config["campaign"]
            or self.deadline != started + cfg["wall"]
            or digest(explore) != cfg["explore"]
            or enrollment(scenes, explore) != cfg["enrollment"]
            or len(explore) != len(set(explore))
            or len({scenes[t]["book"] for t in explore}) != len(explore)
            or len({digest(scenes[t]["ai_draft"]) for t in explore}) != len(explore)
            or any(
                not t.startswith("dev/") or scenes[t]["control"] or scenes[t]["unavailable"]
                for t in explore
            )
        ):
            raise ValueError("Changed contract or repeated discovery input")
        self.available = len(explore)
        self.index = index
        self.drafts = [scenes[t]["ai_draft"] for t in explore]
        if cfg.get("slot_profile") == SLOTS:
            for text in self.drafts:
                protected(text, cfg.get("slot_locks"))
        try:
            # A process can die after loop-status is committed but before our STOP.
            # Honor that decision before the loop is allowed to publish a fresh status.
            if self.prior.get("action") == "pause":
                self._observe()
                return self._close(self.prior["reason"])
            if (
                self.dispatch_counts()["in_flight_reservations"]
                or self.dispatch_counts()["refused_dispatches"]
            ):
                return self._close("delivery")
            if self.prior.get("finished"):
                reason = self._reason()
                if len(self.screened) != cfg["rounds"]:
                    raise ValueError("Missing completed round")
                return self._close(reason or "complete")
            self.ready = True
            if len(explore) < cfg["size"]:
                return self._close("panel_exhausted")
            code = loop.run(self, index, scenes, explore, [], started)
            reason = self._reason()
            if code:
                reason = read_json(local(self.root, loop.PUBLIC))["reason"]
            return self._close(reason or "complete")
        except BaseException:
            if not self.boundary_file.exists():
                self._close(
                    "delivery" if self.dispatch_counts()["in_flight_reservations"] else "invalid"
                )
            raise
        finally:
            self.ready = False
