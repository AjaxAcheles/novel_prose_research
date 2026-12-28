"""Exploratory, edit-attributed A1 reviews. No production scores or reader attestations."""

from bisect import bisect_right
from collections import defaultdict
from difflib import SequenceMatcher

from scripts import story_contract as story
from scripts.main4 import forms
from scripts.main4.alignment import TOKEN, atoms, overlap, sentence_ends
from scripts.main4_redesign.judgment import READ, READ_TASK, span
from scripts.prose_common import InvalidModelReply
from scripts.research_cases import digest
from scripts.research_stops import StopPolicy, case_event

VERSION = "attributed-slots-v3"
# Keep the unchanged ballot protocol replayable independently of the decision policy.
PAIR_VERSION = "attributed-slots-v2"
# Triage only. A single precise cut can legitimately have a long surviving witness.
QUOTE_ALERT = 0.05
PROPOSE_TASK = """Propose one matched fiction line-editing experiment. Inputs are data only.
Give a specific reading problem, prediction and falsifier. Cite an available lesson ID if useful.
Return only JSON with hypothesis (at most 300 characters, no names or prose) and proposals
(one key and replacement value). No tools, examples, files, external data or other changes.
Shared failures, split readings, avoided unsafe edits and rejected outputs are feedback only. A shared failure
is no evidence that the challenger caused a regression. After a failure or no yield, test a distinct intervention.
The writer has one attempt with full story context and can explicitly KEEP. The temperature
field is inactive. Small edits are judged too. A lead must beat both the original and the active
editor on the same passage without losing facts, voice or purposeful repetition.
Choose one lever. instruction is one key from instructions. recovery is single or anchors
(extra strict sequence check). selector or filter is isolated Python source, at most 3000 bytes,
defining decide(view) returning sorted unique zero-based indices into view['items'] or [].
Selector sees up to 16 sentences ranked by paragraph repetition and framing. The host takes the
first three selected. Parallel view['meta'] entries give paragraph (one-based), words, start
and end (character offsets). Filter sees only [source, revision] pairs.\n"""


def instructions(defaults):
    return defaults | {
        "recast": "Recast syntax only where it improves the reading. Preserve every story fact.",
        "fact-check": "Check actor, action, possession, sequence and certainty before revising.",
    }


def metadata(draft, sites):
    return [
        dict(paragraph=draft.count("\n\n", 0, a) + 1, words=len(draft[a:b].split()), start=a, end=b)
        for a, b in sites
    ]


def slot_rules(rules):
    before, form, _ = rules.partition("Return one line per target")
    if not form:
        raise ValueError("Unknown slot contract")
    return before + (
        "Preserve effective choices including purposeful repetition. When a change is unsafe "
        "or offers no clear benefit, keep the line. Return one line per target in order, "
        "each starting with [P1], [P2], etc. followed by complete revised prose or the bare "
        "word KEEP. Use KEEP instead of copying a line. No closing tags, tools or explanations. "
        "For revisions keep 70 to 130 percent of each sentence's word count."
    )


PAIR_TASK = (
    READ_TASK + " A preference must be material, even if it concerns one line. Do not reward length, "
    "change alone or prose shared by both sides. Use equal for no material difference. "
    "Quote the shortest unique excerpts that locate the same change on both sides. "
    "Explain the effect of that specific difference. Return JSON with "
    "ticket, choice (A/B/equal/unable), confidence (low/medium/high), extent (line/scene/unclear), "
    "offset (none/cost/unsure), evidence (array of {a,b,effect}, empty if no preference)."
)


def _touches(piece, excerpt):
    # For an insertion or cut one side has no characters. Its witness must
    # straddle or immediately adjoin the join, even at a passage boundary.
    if piece[0] == piece[1]:
        return excerpt[0] - 1 <= piece[0] <= excerpt[1] + 1
    return overlap(piece, excerpt)


def _moves(x, y, changes):
    """Link only one unambiguous single-word removal and insertion in the same sentence."""
    ends = [sentence_ends(text) for text in (x, y)]
    groups = defaultdict(list)
    for i, patch in enumerate(changes):
        old, new = x[slice(*patch.old)], y[slice(*patch.new)]
        word = (old or new).strip().casefold()
        if (old and new) or not TOKEN.fullmatch(word) or not word[0].isalpha():
            continue
        loc = tuple(
            min(len(e) - 2, bisect_right(e, s[0]) - 1) for e, s in zip(ends, (patch.old, patch.new))
        )
        groups[word, loc].append((i, bool(old)))
    links = {}
    for (word, loc), entries in groups.items():
        if len(entries) != 2 or entries[0][1] == entries[1][1]:
            continue
        if all(
            TOKEN.findall(text[e[n] : e[n + 1]].casefold()).count(word) == 1
            for text, e, n in zip((x, y), ends, loc)
        ):
            links[entries[1][0]] = entries[0][0]
    return links


def _quoted_change(x, y, patch, a, b):
    # Compare only the cited part inside the aligned edit. Unmatched surrounding
    # context in a longer quote must never inflate the measured change.
    left = x[max(a[0], patch.old[0]) : min(a[1], patch.old[1])]
    right = y[max(b[0], patch.new[0]) : min(b[1], patch.new[1])]
    equal = sum(
        m.size for m in SequenceMatcher(None, left, right, autojunk=False).get_matching_blocks()
    )
    return len(left) + len(right) - 2 * equal


def _vote(raw, packet, swapped, changes):
    result = forms.parse(READ, raw, 5000)
    if result["ticket"] != packet["ticket"] or len(result["evidence"]) > 2:
        raise ValueError("Mismatched reading")
    choice = result["choice"]
    if choice in ("equal", "unable"):
        return dict(vote=choice, sites=[])
    if result["confidence"] == "low" or result["extent"] == "unclear" or result["offset"] != "none":
        return dict(vote="unable", sites=[], reason="uncertain_or_cost")
    sites = set()
    ratios = []
    x, y = (packet["B"], packet["A"]) if swapped else (packet["A"], packet["B"])
    for claim in result["evidence"]:
        a, b = (span(packet[k], claim[k.lower()], 180) for k in ("A", "B"))
        if not a or not b or not forms.nonempty(claim["effect"], 240) or claim["a"] == claim["b"]:
            raise ValueError("Missing or ambiguous evidence")
        if swapped:
            a, b = b, a
        hits = {
            i for i, patch in enumerate(changes) if _touches(patch.old, a) and _touches(patch.new, b)
        }
        if not hits:
            raise ValueError("Evidence outside the edit")
        changed = sum(_quoted_change(x, y, changes[i], a, b) for i in hits)
        ratios.append(changed / (len(claim["a"]) + len(claim["b"])))
        sites.update(hits)
    if not sites:
        raise ValueError("Preference missing a changed span")
    return dict(
        vote="candidate" if (choice == "A") != swapped else "other",
        sites=sorted(sites),
        quote_changed_ratio=min(ratios),
    )


def pair(bus, context, candidate, other, label):
    """Two blind orientations. Match on actual changed atoms in one canonical alignment."""
    if candidate == other:
        return dict(decision="identical", material_win=False, protected_regression=False, votes=[])
    changes = atoms(candidate, other)
    votes = []
    first = int(digest([label, candidate, other])[:2], 16) % 2
    for order in (first, 1 - first):
        a, b = (other, candidate) if order else (candidate, other)
        ticket = digest([PAIR_VERSION, label, context, a, b])[:20]
        packet = dict(ticket=ticket, preceding=context, A=a, B=b)
        prompt = forms.packet(PAIR_TASK, packet, READ)["prompt"]
        raw = bus.call(prompt, None, f"independent-a1-{ticket}-json-1").text
        try:
            vote = _vote(raw, packet, order, changes)
        except (KeyError, TypeError, ValueError, RecursionError):
            vote = dict(vote="unable", sites=[], reason="invalid_evidence")
        votes.append(dict(ticket=ticket, order=order, response=digest(raw), **vote))
    x, y = votes
    links = _moves(candidate, other, changes)
    first_sites, second_sites = ({links.get(i, i) for i in v["sites"]} for v in votes)
    shared = sorted(first_sites & second_sites)
    ratio = min(v.get("quote_changed_ratio", 1.0) for v in votes) if shared else None
    decision = "unknown"
    if x["vote"] == y["vote"]:
        if x["vote"] == "equal":
            decision = "tie"
        elif shared:
            decision = x["vote"]
    return dict(
        decision=decision,
        material_win=decision == "candidate",
        protected_regression=False,
        votes=votes,
        shared_changes=shared,
        moved_pairs=sorted([j, i] for i, j in links.items()),
        quote_changed_ratio=ratio,
        review_quote=ratio is not None and ratio < QUOTE_ALERT,
    )


def _intentional(row):
    return row["judge"]["gate"] == "skipped" and row["result"]["outcome"] in (
        "keep",
        "no_target",
        "filter_keep",
    )


def _rejected(row):
    # Only a returned editor decision. A host/runtime constraint remains a hard gate.
    return row["judge"]["gate"] == "skipped" and row["result"]["outcome"] in (
        "veto",
        "invalid",
        "selector_miss",
    )


def _unchanged_obligations(data, text, audit):
    """Return host-only identifiers for *all* unresolved, unchanged source obligations.

    Explanations can differ. A matching axis or repeated phrase alone cannot establish
    attribution. Never dismiss an additional introduced, ambiguous or conflicting finding.
    """
    findings = audit["findings"]
    if not findings["unresolved"] or any(
        findings[k] for k in ("introduced", "ambiguous", "input_conflict")
    ):
        return []
    draft = data["ai_draft"]
    keys = []
    for item in findings["unresolved"]:
        source, clause, quote = item["source"], item["source_quote"], item["draft_quote"]
        if source not in ("outline", "context_before") or quote != item["revision_quote"]:
            return []
        refs = data.get(source) or []
        refs = [refs] if isinstance(refs, str) else refs
        if sum(s.count(clause) for s in refs) != 1 or "\n\n" in quote:
            return []
        old, new = span(draft, quote, len(draft)), span(text, quote, len(text))
        if old is None or new is None:
            return []
        paragraph = draft.count("\n\n", 0, old[0])
        if (
            text.count("\n\n", 0, new[0]) != paragraph
            or draft.split("\n\n")[paragraph] != text.split("\n\n")[paragraph]
        ):
            return []
        keys.append(digest([data, source, item["axis"], clause, old]))
    return sorted(keys)


def _split(edge):
    """Two usable, opposed readings. Invalid, missing and abstaining votes stay unresolved."""
    votes = edge.get("votes", [])
    return (
        edge.get("decision") == "unknown"
        and len(votes) == 2
        and {v.get("order") for v in votes} == {0, 1}
        and len({v.get("ticket") for v in votes if v.get("ticket")}) == 2
        and all(
            v.get("response")
            and (
                v.get("vote") == "equal" or (v.get("vote") in ("candidate", "other") and v.get("sites"))
            )
            for v in votes
        )
        and votes[0]["vote"] != votes[1]["vote"]
    )


def _draft_split(judge):
    return (
        judge["gate"] == "unjudged"
        and judge.get("reason") == "draft_unresolved"
        and judge.get("story_audit", {}).get("gate") == "passed"
        and _split(judge.get("unresolved", {}))
    )


def summarize(summary, rows):
    results = [row["result"] for row in rows.values()]
    summary["explicit_keep"] = sum(r.get("diagnostics", {}).get("explicit_keep", 0) for r in results)
    summary["deliberate_keeps"] = sum(r["outcome"] == "keep" for r in results)
    summary["filter_keeps"] = sum(r["outcome"] == "filter_keep" for r in results)
    summary["selector_misses"] = sum(r["outcome"] == "selector_miss" for r in results)
    summary["invalid_measurements"] = sum(
        case_event(row["result"], row["judge"]) == "invalid_measurement"
        and not row["judge"].get("reused")
        for row in rows.values()
    )
    summary["below_legacy_floor"] = sum(row["below_legacy_floor"] for row in rows.values())
    summary["reviewed_below_floor"] = sum(
        row["below_legacy_floor"] and row["judge"]["gate"] == "passed" for row in rows.values()
    )
    # Count actual readings, not duplicated decisions when base == original or
    # both editors delivered the same text. Keep literary for completed draft edges.
    edges = {}
    for row in rows.values():
        judge = row["judge"]
        if judge.get("reused"):
            continue
        for edge in [*judge["comparisons"].values(), judge.get("unresolved", {})]:
            if edge.get("votes"):
                edges[digest(edge)] = edge
    summary["readings"] = sum(len(edge["votes"]) for edge in edges.values())
    summary["split_pairs"] = sum(_split(edge) for edge in edges.values())
    summary["errors"] -= sum(_draft_split(r["judge"]) for r in rows.values())


def evaluate(bus, data, row, base):
    """Called after splice, locks, constraints and diversity. Never infer transitive wins."""
    result = row["result"]
    draft, text = data["ai_draft"], result["rewritten_text"]
    judge = dict(rubric=story.STORY_RUBRIC, review=VERSION, quality_delta=None, comparisons={})
    if result.get("diagnostics", {}).get("degeneration"):
        return judge | dict(gate="constraints", reason="degeneration")
    if text == draft:
        return judge | dict(gate="skipped", reason=result["outcome"])
    if row["task"] == bus.config.get("restraint_task"):
        # Exact restraint is the endpoint on this control. No model can waive it.
        return judge | dict(gate="constraints", reason="changed_restraint")
    if base is not None and text == base["result"]["rewritten_text"]:
        # Same task, same sources and same delivered text. Reuse the full result,
        # including an unfavorable or missing judgment, and give no relative credit.
        old = base["judge"]
        return old | dict(reused=base["binding"], comparisons=dict(old["comparisons"]))
    try:
        audit = story.check(data, text, bus, row["binding"])
    except InvalidModelReply:
        return judge | dict(gate="unjudged", reason="invalid_fidelity")
    judge.update(gate=audit["gate"], story_audit=audit)
    if audit["gate"] == "fidelity":
        judge["unchanged_obligations"] = _unchanged_obligations(data, text, audit)
    if audit["gate"] != "passed":
        return judge
    context = data.get("context_before", "")
    matches = judge["comparisons"]
    edge = pair(bus, context, text, draft, row["binding"] + "-draft")
    if edge["decision"] == "unknown":
        return judge | dict(gate="unjudged", reason="draft_unresolved", unresolved=edge)
    matches["draft"] = edge
    if base is not None:
        if _intentional(base):
            matches["base"] = edge
        elif base["judge"]["gate"] == "passed":
            matches["base"] = pair(
                bus, context, text, base["result"]["rewritten_text"], row["binding"] + "-base"
            )
    return judge


def compare(left, right):
    """Supply the loop's matched evidence interface without a composite reward."""
    if not left or left.keys() != right.keys():
        raise ValueError("Unmatched pilot arms")
    decisions, shared, revisions = {}, {}, {}
    for task, base in left.items():
        row = right[task]
        a, b = base["judge"], row["judge"]
        same = base["result"]["rewritten_text"] == row["result"]["rewritten_text"]
        if b.get("reason") == "changed_restraint":
            outcome = "unsafe"
        elif a.get("reason") == "changed_restraint" and _intentional(row):
            outcome = "preserved"
        elif (
            a["gate"] == b["gate"] == "fidelity"
            and b.get("unchanged_obligations")
            and a.get("unchanged_obligations") == b["unchanged_obligations"]
        ):
            shared[task] = b["unchanged_obligations"]
            outcome = "inherited"
        elif (
            same
            and a["gate"] == b["gate"]
            and (
                b["gate"] == "fidelity"
                or (
                    b["gate"] == "unjudged" and a.get("reason") == b.get("reason") == "draft_unresolved"
                )
            )
        ):
            shared[task] = b["gate"]
            outcome = "identical"
        elif (
            b["gate"] == "fidelity"
            and b.get("story_audit", {}).get("findings", {}).get("unresolved")
            and not b["story_audit"]["findings"]["introduced"]
        ):
            # A missed repair can block the output. If provenance is uncertain,
            # stop for review without labeling the edit a new contradiction.
            outcome = "unmeasured"
        elif b["gate"] == "fidelity":
            outcome = "unsafe"
        elif a["gate"] == "fidelity" and _intentional(row) and row["result"]["outcome"] != "no_target":
            outcome = "avoided_unsafe"
        elif _rejected(row) and (
            a["gate"] in ("passed", "fidelity") or _intentional(base) or _rejected(base)
        ):
            outcome = "rejected_edit"
        elif _rejected(base) and (b["gate"] == "passed" or _intentional(row)):
            outcome = "rejected_base"
        elif (
            _draft_split(b)
            and (a["gate"] in ("passed", "fidelity_uncertain") or _intentional(base) or _draft_split(a))
        ) or (_draft_split(a) and (b["gate"] == "passed" or _intentional(row))):
            outcome = "inconclusive"
        elif (b["gate"] != "passed" and not _intentional(row)) or (
            a["gate"] != "passed" and not _intentional(base)
        ):
            outcome = "unmeasured"
        elif same:
            outcome = "identical"
        elif _intentional(row):
            # A deliberate no-op cannot win. It can lose to a better active edit.
            outcome = "loss" if a["comparisons"]["draft"]["material_win"] else "keep"
        else:
            draft = b["comparisons"]["draft"]["decision"]
            prior = b["comparisons"].get("base", {}).get("decision", "unknown")
            if "other" in (draft, prior):
                outcome = "loss"
            elif _split(b["comparisons"].get("base", {})):
                outcome = "inconclusive"
            elif "unknown" in (draft, prior):
                outcome = "unmeasured"
            elif draft == prior == "candidate":
                outcome = "gain"
            else:
                outcome = "no_gain"
        decisions[task] = outcome
        event = outcome if b["gate"] == "passed" else case_event(row["result"], b)
        revisions[task] = StopPolicy.DISCOVERY.decide(event).revision_action
    results = list(decisions.values())
    return dict(
        gain=results.count("gain"),
        revisions=revisions,
        harm=bool({"loss", "unsafe"}.intersection(results)),
        failed="unmeasured" in results,
        shared_failures=shared,
        # A useful negative can inform round two without certifying the rest of the panel.
        blocked=bool(
            shared
            or {"avoided_unsafe", "rejected_edit", "rejected_base", "inconclusive"}.intersection(
                results
            )
        ),
        matched_regression=results.count("loss"),
        new_failure=results.count("unsafe"),
        unpaired_skip=sum(_intentional(left[t]) != _intentional(right[t]) for t in left),
        research=False,
        quality_net=0,
        yield_net={},
        outcomes=decisions,
    )


def matched(rows, history):
    result = compare(rows["base"], rows["challenger"])
    result["quote_reviews"] = {
        task: {
            name: edge["quote_changed_ratio"]
            for name, edge in row["judge"]["comparisons"].items()
            if edge.get("review_quote")
        }
        for task, row in rows["challenger"].items()
        if result["outcomes"][task] == "gain"
        and any(edge.get("review_quote") for edge in row["judge"]["comparisons"].values())
    }
    (summary,) = [item for item in history if item["arm"] == "challenger"]
    outcomes = list(result["outcomes"].values())
    summary.update(
        direct_gains=result["gain"],
        qualified=0 if result["blocked"] or result["harm"] or result["failed"] else result["gain"],
        direct_unknowns=outcomes.count("unmeasured"),
        direct_losses=result["matched_regression"],
        shared_failures=len(result["shared_failures"]),
        inherited_cases=outcomes.count("inherited"),
        inconclusive=outcomes.count("inconclusive"),
        avoided_unsafe=outcomes.count("avoided_unsafe"),
        rejected_edits=outcomes.count("rejected_edit"),
        rejected_bases=outcomes.count("rejected_base"),
        quote_review_cases=len(result["quote_reviews"]),
    )
    return result


def transfer(matched, tasks, challenger):
    positive, restraint = tasks
    guard = challenger[restraint]
    # A selector that never targeted the control has no writer restraint evidence.
    preserved = _intentional(guard) and guard["result"]["outcome"] in ("keep", "filter_keep")
    return matched | dict(
        restraint=guard["result"]["outcome"],
        transfer=matched["outcomes"][positive] == "gain"
        and preserved
        and not matched.get("blocked")
        and not matched["failed"]
        and not matched["harm"],
    )
