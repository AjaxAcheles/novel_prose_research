"""The host controls requests and splices. CPU editors can also return complete prose."""

from collections import Counter
import json
import re
import time
from functools import lru_cache

from sandbox.edit_policy import revision_copy, select_edits, source_id
from scripts import research_decision as decision
from scripts import research_policy as policy
from scripts import research_systems as systems
from scripts.evolution import _edit_ratio
from scripts.prose_common import read_json, write_json
from scripts.provisional_seed import revision
from scripts.research_cases import digest, local
from scripts.writer_providers import LIGHTNING

ALL = "def decide(view):\n    return list(range(len(view['items'])))"
BASE = dict(
    temperature=0.9,
    calls=1,
    writer=LIGHTNING,
    selection="baseline",
    validator="strict",
    instruction="recast",
    recovery="single",
    selector=ALL,
    filter=ALL,
)
INV = ("program", "selection", "validator", "recovery", "selector", "filter")
DOM = ("paradigm", "temperature", "calls", "writer", "instruction")
INSTRUCTIONS = decision.INSTRUCTIONS | {
    "concrete": "Use concrete verbs and varied clause rhythm. Protect every cause, motive and epistemic qualification.",
    "voice": "Bring the narration closer to its viewpoint. Preserve tense and keep every action and intention distinct.",
}


def check_recipe(recipe, writers, *, watch=False):
    budgets=systems.BUDGETS | {"fact_locked": (1,2)}
    if watch or writers == ["ollama/qwen3.5:9b"]:
        budgets.update(predicate=(1,), image=(1,), compress=(1,), proof=(2,))
    if (
        not isinstance(recipe, dict)
        or recipe.keys() not in (BASE.keys(), (BASE | systems.SUPPLEMENT).keys())
        or not isinstance(recipe.get("program", ""), str)
        or len(recipe.get("program", "").encode()) > 12000
        or not isinstance(recipe.get("paradigm", "slots"), str)
        or recipe.get("paradigm", "slots") not in budgets
        or type(recipe["temperature"]) not in (int, float)
        or not 0.2 <= recipe["temperature"] <= 0.9
        or type(recipe["calls"]) is not int
        or recipe["calls"] not in budgets[recipe.get("paradigm", "slots")]
        or recipe.get("paradigm") == "two_pass"
        and (recipe["temperature"] != 0.9 or recipe["recovery"] == "best-of-two")
        or recipe["writer"] not in writers
        or recipe["selection"] not in revision.SELECTIONS
        or recipe["validator"] not in ("strict", "spatial")
        or recipe["instruction"] not in INSTRUCTIONS
        or recipe["recovery"] not in ("single", "anchors", "best-of-two")
        or recipe["recovery"] == "best-of-two"
        and recipe["calls"] != 2
    ):
        raise ValueError("Unapproved recipe")
    for k in ("selector", "filter"):
        if not isinstance(recipe[k], str) or not 1 <= len(recipe[k].encode()) <= 3000:
            raise ValueError("Invalid editor")
    return recipe


class EditorError(ValueError):
    def __init__(self, calls, kind="invalid"):
        self.calls = calls
        self.kind = kind


def choose(source, items, calls=0, *, meta=None):
    if not items:
        return []
    import subprocess

    try:
        view = {"items": items}
        if meta is not None:
            view["meta"] = meta
        indices = policy.isolated(source, view)
    except (ValueError, subprocess.TimeoutExpired, TypeError) as exc:
        raise EditorError(calls) from exc
    if (
        not isinstance(indices, list)
        or not all(type(i) is int and 0 <= i < len(items) for i in indices)
        or indices != sorted(set(indices))
    ):
        raise EditorError(calls)
    return indices


@lru_cache(maxsize=1)
def _anchors():
    # The seed normally lives beside the host-supplied edit_policy module.
    from importlib.util import module_from_spec, spec_from_file_location

    from scripts.prose_checkpoint import SEED

    spec = spec_from_file_location("sandbox.seed_anchors", SEED / "mechanics.py")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.protected_sentence_anchors


def anchor_match(original, new, validator):
    # Load the unmodified seed validator alongside the shared edit policy.
    anchors = _anchors()
    if validator == "spatial":
        # Only the literal physical binding idiom. Numerical approximations remain protected.
        original = re.sub(r"\b(tied|wrapped|looped) around the (?=[a-z]+\b)", r"\1 on the ", original)
        new = re.sub(r"\b(tied|wrapped|looped) around the (?=[a-z]+\b)", r"\1 on the ", new)
    return anchors(original, new)


def compatible(original, new, validator):
    return 0.7 <= len(new.split()) / max(len(original.split()), 1) <= 1.3 and anchor_match(original, new, validator)


def risk(source, text):
    protected = r"\b(?:never|not|no|before|after|then|because|since|perhaps|maybe|might|could|would|must|ought|should|intends?|wants?|considers?|dreads?|stops?|expects?|obligation|without|against|toward|until|rather|than)\b"
    return re.findall(protected, source.lower()) != re.findall(protected, text.lower())


def request(inputs, targets, instruction, prior=None, *, allow_keep=False):
    draft = inputs["ai_draft"]
    payload = dict(
        ai_draft=draft,
        context_before=inputs.get("context_before"),
        outline=inputs.get("outline"),
        targets={f"P{i}": draft[a:b] for i, (a, b) in enumerate(targets, 1)},
    )
    rules, choices = revision.RULES, INSTRUCTIONS
    if allow_keep:
        from scripts import research_a1_review as review
        rules, choices = review.slot_rules(rules), review.instructions(choices)
    prefix = revision.VERSION + "\n" + rules + " " + choices[instruction]
    if prior is not None:
        prefix += " Rewrite the marked lines once more. Restore any missing motives, cause, actors and uncertainty in the prior prose. Output only corrected fiction lines."
        payload["prior_prose"] = prior
    return prefix + "\n\n" + json.dumps(payload, ensure_ascii=False), sum(
        len(s.split()) for s in payload["targets"].values()
    )


def execute(bus, task, inputs, recipe):
    check_recipe(recipe, bus.config["writers"], watch=bool(bus.config.get("watch")))
    if bus.config.get("watch"):
        if recipe.get("paradigm") in ("predicate", "image", "compress", "proof"):
            from scripts import research_bounded
            return research_bounded.execute(bus, task, inputs, recipe)
        if recipe.get("paradigm") == "fact_locked":
            from scripts import research_fact
            return research_fact.execute(bus, task, inputs, recipe)
    if recipe.get("paradigm") in ("predicate", "image", "compress", "proof"):
        from scripts import research_bounded
        if bus.config.get("study") != "rd-v4" or not bus.config.get("ollama"):
            raise ValueError("Bounded edits require the local study")
        return research_bounded.execute(bus, task, inputs, recipe)
    if recipe.get("paradigm")=="fact_locked":
        from scripts import research_fact
        if bus.config.get("study") not in ("rd-v3", "rd-v4") or not bus.config.get("ollama"):
            raise ValueError("Locked edits require the local study")
        return research_fact.execute(bus,task,inputs,recipe)
    if (bus.config.get("version") == "sealed-loop-v3" and not recipe.get("program")
            and recipe.get("paradigm") in ("hybrid","algorithmic","classifier")):
        from scripts.research_v3 import execute_cpu
        return execute_cpu(bus,task,inputs,recipe)
    return (
        systems.execute(bus, task, inputs, systems.SUPPLEMENT | recipe)
        if "paradigm" in recipe
        else execute_slots(bus, task, inputs, recipe)
    )


def execute_slots(bus, task, inputs, recipe, *, ranked=None, original_draft=None):
    import subprocess

    draft = inputs["ai_draft"]
    start = time.monotonic()
    # A hybrid must be able to discover weak sentences outside the seed regex.
    selection = recipe["selection"]
    pilot = (
        bus.config.get("autonomy") == "exploration-boundary-1"
        and bus.config.get("slot_profile") == "ranked-three-v1"
        and recipe.get("paradigm") == "slots"
        and ranked is None
    )
    attributed = getattr(bus, "attributed", False) is True
    if attributed and not pilot:
        raise ValueError("Attributed review requires ranked slots")
    if recipe.get("paradigm") == "hybrid" and selection == "baseline":
        selection = "broad"
    if pilot:
        from scripts.research_autonomy import locks_intact, slot_pool

        if selection != "baseline" or recipe.get("program") or recipe["calls"] != 1:
            raise ValueError("Out-of-profile selector")
        selection = bus.config["slot_profile"]
        original = slot_pool(draft, bus.config.get("slot_locks"))
    else:
        original = ranked if ranked is not None else revision.request(**inputs, selection=selection)[0]
    selection_args = {}
    if attributed:
        from scripts.research_a1_review import metadata
        selection_args["meta"] = metadata(draft, original)
    selected = choose(recipe["selector"], [draft[a:b] for a, b in original], **selection_args)
    if ranked is None and (recipe.get("paradigm") == "hybrid" or recipe.get("program")):
        try:
            rank = systems.program(
                recipe, inputs, "rank", items=[draft[slice(*original[i])] for i in selected]
            )
            selected = [selected[i] for i in rank]
        except (ValueError, OSError, TypeError, subprocess.TimeoutExpired) as exc:
            raise EditorError(0) from exc
    targets = [original[i] for i in selected]
    if len(targets) > 16 or len(set(targets)) != len(targets):
        raise EditorError(0)
    missed = False
    if pilot:
        # Let the selector inspect every eligible site before bounding the writer.
        targets = sorted(targets[:3])
        if attributed:
            required = [tuple(site) for site in bus.config.get("required_sites", {}).get(task, [])]
            if not set(required) <= set(original):
                from scripts.research_transport import Pause
                raise Pause("unsuitable_input")
            if not set(required) <= set(targets):
                missed = True
                targets = []
    elapsed = time.monotonic() - start
    replies = []
    attempts = []
    explicit = 0
    keep_indices = set()
    degenerate = False
    for n in range(recipe["calls"] if targets else 0):
        prompt, count = request(inputs, targets, recipe["instruction"], replies[-1] if replies else None,
                                **({"allow_keep": True} if attributed else {}))
        answer = bus.write(task, recipe, prompt, count, n)
        if attributed:
            degenerate = systems.degeneration(answer) and not any(
                systems.degeneration(draft[a:b]) for a, b in targets
            )
        if bus.config.get("sprint") or attributed:
            from scripts.research_sprint import slot_keeps
            parsed, count_kept = slot_keeps(answer,draft,targets)
            explicit += count_kept
        else:
            parsed = answer
        status, parts = revision.parse(parsed, targets)
        attempts.append(dict(index=n, prompt=digest(prompt), response=digest(answer), status=status,
                             attempted_chars=len(answer), attempted_words=len(answer.split())))
        if status != "complete" or any(len(x) > 1300 for x in parts):
            if status=="complete":attempts[-1]["status"]="oversize"
            break
        if attributed and explicit:
            # Only honor explicit markers in a completely valid, ordered envelope.
            lines = [s.strip() for s in answer.splitlines() if s.strip()]
            keep_indices = {i for i, line in enumerate(lines)
                            if re.fullmatch(rf"\[P{i + 1}\]\s+KEEP", line)}
            if len(keep_indices) != explicit:
                raise EditorError(len(attempts))
        replies.append(parts)
        if bus.config.get("sprint") and not any(
            not revision_copy(draft,a,b,x) and compatible(draft[a:b],x,recipe["validator"])
            for (a,b),x in zip(targets,parts)
        ):
            break
    veto = Counter()
    stats = dict(
        echo_targets=0,
        cross_span_copy=0,
        formatting=0,
        complete_replies=len(replies),
        malformed_or_truncated_replies=len(attempts) - len(replies),
    )
    if pilot:
        stats.update(pool_size=len(original), requested=len(selected), selection=selection)
    rejected = []
    options = []
    edits = []
    raw = []
    start = time.monotonic()
    for i, (a, b) in enumerate(targets):
        if not replies:
            break
        if i in keep_indices:
            continue
        text = draft[a:b]
        raw.append(dict(start=a, end=b, text=replies[-1][i]))
        candidates = list(enumerate(replies, 1))
        if recipe["recovery"] != "best-of-two":
            candidates = candidates[-1:] if len(replies) == recipe["calls"] or bus.config.get("sprint") else []
        for index, parts in reversed(candidates):
            part = parts[i]
            reasons = []
            reason = revision_copy(draft, a, b, part)
            if reason:
                stats["echo_targets" if reason == "exact_echo" else reason] += 1
                reasons.append(reason)
            if not 0.7 <= len(part.split()) / max(1,len(text.split())) <= 1.3:
                reasons.append("length")
            if not anchor_match(text, part, recipe["validator"]):
                reasons.append("anchors")
            if recipe["recovery"] != "single" and risk(text, part):
                reasons.append("protected_sequence")
            if reasons:
                veto.update(r for r in reasons if r != reason)
                rejected.append(dict(target=i+1, call=index, reasons=reasons))
                continue
            options.append(
                dict(
                    start=a,
                    end=b,
                    text=part,
                    source_id=source_id(draft, a, b),
                    weakness=0.8,
                    gain=0.8,
                    risk=0.1,
                    origin="writer",
                    call_index=index,
                )
            )
            break
    for i in choose(
        recipe["filter"], [[draft[e["start"] : e["end"]], e["text"]] for e in options], len(attempts)
    ):
        edits.append(options[i])
    output = select_edits(draft, edits, policy="revision")
    rewritten = output["rewritten_text"]
    if pilot and not locks_intact(
        draft, rewritten, bus.config.get("slot_locks")
    ):
        raise EditorError(len(attempts), "protected_text")

    def splice(items):
        body = draft
        for e in reversed(items):
            body = body[: e["start"]] + e["text"] + body[e["end"] :]
        return body

    if splice(output["applied"]) != rewritten:
        raise ValueError("Splice mismatch")
    if len(edits) < len(options):
        veto["candidate_filter"] += len(options) - len(edits)
    if len(output["applied"]) < len(edits):
        veto["host_policy"] += len(edits) - len(output["applied"])
    ids = {a:i+1 for i,(a,_) in enumerate(targets)}
    for choice in options:
        if choice not in edits:
            rejected.append(dict(target=ids[choice["start"]], call=choice["call_index"], reasons=["candidate_filter"]))
    for choice in output["alternatives"]:
        if choice["status"]=="rejected":
            rejected.append(dict(target=ids[choice["start"]], call=choice["call_index"], reasons=["host_policy",choice["reason"]]))
    stats.update(validator_vetoes=dict(veto), target_vetoes=rejected,
                 rejected_targets=len({r["target"] for r in rejected} - {ids[e["start"]] for e in output["applied"]}),
                 attempted_words=sum(a["attempted_words"] for a in attempts),
                 attempted_chars=sum(a["attempted_chars"] for a in attempts),
                 writer_accepted_targets=len(output["applied"]))
    if bus.config.get("sprint"):
        stats.update(explicit_keep=explicit,echo_targets=max(0,stats["echo_targets"]-explicit))
    if attributed:
        stats.update(explicit_keep=len(keep_indices), kept_targets=[i + 1 for i in sorted(keep_indices)])
        stats["applied_sites"] = [[e["start"], e["end"]] for e in output["applied"]]
        stats["degeneration"] = int(degenerate or any(
            systems.degeneration(e["text"]) and not systems.degeneration(draft[e["start"]:e["end"]])
            for e in output["applied"]
        ))
    # Preserve exact sealed-loop-v1 result shapes for historical offline replay.
    extra = {} if bus.config.get("version") == "sealed-loop-v1" else {"diagnostics": stats}
    return dict(
        **extra,
        rewritten_text=rewritten,
        attempts=attempts,
        llm_calls=len(attempts),
        local_cpu_seconds=elapsed + time.monotonic() - start,
        raw_edit=_edit_ratio(original_draft or draft, splice(raw)),
        retained_edit=_edit_ratio(original_draft or draft, rewritten),
        selected=len(targets),
        accepted=len(output["applied"]),
        coverage=sum(b - a for a, b in targets) / len(draft),
        edit_stats=output["edit_stats"],
        outcome=(
            "selector_miss"
            if missed
            else "no_target"
            if not targets
            else "invalid"
            if len(replies) < len(attempts)
            else "rewrite"
            if rewritten != draft
            else "keep"
            if attributed and len(keep_indices) == len(targets)
            else "filter_keep"
            if attributed and not edits and options and len(options) + len(keep_indices) == len(targets)
            else "veto"
        ),
    )


def control_check(scene):
    """Protected scenes use the host's empty proposal set. Never pass them to an editor or model."""
    if not scene["control"] or not scene["unavailable"]:
        raise ValueError("Invalid local control")
    text = scene["ai_draft"]
    check = select_edits(text, [], policy="revision")
    if check["rewritten_text"] != text or check["applied"]:
        raise ValueError("Control regression")
    return dict(status="local_abstention", calls=0)


def evaluate_arm(bus, folder, arm, recipe, scenes, panel, identity, progress, *, baseline=None):
    from scripts import evaluate_prose as evaluator
    from scripts import story_contract as story
    from scripts import wqrm_shadow
    from scripts.diversity import audit_corpus
    from scripts.prose_common import InvalidModelReply
    from scripts.research_cases import project_inputs
    from scripts.research_transport import Pause

    bus.arm = arm
    attributed = getattr(bus, "attributed", False) is True
    if attributed:
        from scripts import research_a1_review as review
        from scripts.research_stops import StopPolicy, case_event
        if arm not in ("base", "challenger") or (arm == "base") != (baseline is None):
            raise ValueError("Expected a single matched pair")
    root = folder / arm
    rows = {}
    corpus = []
    rating_root = bus.authority if bus.config.get("sprint") else bus.root
    judge = None if attributed else evaluator.bind_ratings(bus, rating_root / "ratings/dev", identity)
    for task in panel:
        bus.check()
        scene = scenes[task]
        data = project_inputs(scene, supplied_outline=scene.get("outline"))
        path = local(root, "rollouts/" + task + ".json")
        binding = digest([identity, task, data, recipe, arm, bus.round])
        if attributed and baseline is not None:
            binding = digest([binding, review.VERSION, digest(baseline[task])])
        if path.exists():
            item = read_json(path)
            if item.pop("receipt") != digest(item) or item["binding"] != binding:
                raise ValueError("Changed rollout")
            result = item["result"]
        else:
            try:
                result = execute(bus, task, data, recipe)
            except EditorError as exc:
                if attributed and exc.kind == "protected_text":
                    raise Pause("protected_text") from exc
                result = dict(
                    rewritten_text=data["ai_draft"],
                    runtime_error="terminal_length" if exc.kind=="terminal_length" else "isolated editor rejected",
                    outcome=exc.kind,
                    retained_edit=0,
                    raw_edit=0,
                    llm_calls=exc.calls,
                    local_cpu_seconds=0,
                )
            if bus.config.get("sprint") or bus.config.get("watch"):
                from scripts.research_contracts import attribute
                attribute(result)
            item = dict(binding=binding, result=result)
            write_json(path, item | dict(receipt=digest(item)))
        if (bus.config.get("study") == "rd-v4" or bus.config.get("watch")) and result["local_cpu_seconds"] >= 60:
            raise Pause("cpu")
        rows[task] = dict(
            task=task,
            result=result,
            recipe=digest(recipe),
            edit_ratio=result["retained_edit"],
            shadow_code=story.shadow_id(),
            binding=binding,
        )
        if attributed and result.get("diagnostics", {}).get("degeneration"):
            bus.degenerations = getattr(bus, "degenerations", 0) + 1
            reason = StopPolicy.DISCOVERY.decide("degeneration", degenerations=bus.degenerations).stop_campaign
            if reason:
                raise Pause(reason)
        elif not evaluator.constraints(data, result):
            corpus.append(
                dict(
                    scene_id=task,
                    book_id=scene["book"],
                    draft=data["ai_draft"],
                    rewrite=result["rewritten_text"],
                    quality_tier=scene["tier"],
                    context=data.get("context_before", ""),
                )
            )
    audit = audit_corpus(corpus)
    for task, row in rows.items():
        bus.check()
        path = local(root, "evaluations/" + task + ".json")
        data = project_inputs(scenes[task], supplied_outline=scenes[task].get("outline"))
        result = row["result"]
        if path.exists():
            old = read_json(path)
            if (
                old.pop("receipt") != digest(old)
                or old["binding"] != row["binding"]
                or old["result"] != result
            ):
                raise ValueError("Changed evaluation")
            row.update(old)
        else:
            if attributed:
                row["below_legacy_floor"] = 0 < row["edit_ratio"] < story.MIN_EDIT
            else:
                wqrm_shadow.observe(row, data)
            j = dict(rubric=story.STORY_RUBRIC, quality_delta=None, comparisons={})
            if attributed and result.get("diagnostics", {}).get("degeneration"):
                j.update(gate="constraints", reason="degeneration")
            elif evaluator.constraints(data, result):
                j.update(gate="constraints")
            elif not audit["passed"]:
                j.update(gate="diversity")
            elif attributed:
                j = review.evaluate(bus, data, row, None if baseline is None else baseline[task])
            elif row["edit_ratio"] < story.MIN_EDIT:
                j.update(
                    gate="skipped", reason=result["outcome"] if not row["edit_ratio"] else "minimum_edit"
                )
            else:
                try:
                    evaluate = evaluator.evaluate
                    if bus.config.get("sprint"):
                        from scripts.research_sprint import evaluate
                    j = evaluate(
                        data,
                        result,
                        None,
                        judge,
                        label=row["binding"],
                        seed=0,
                        story=True,
                        include_gold=False,
                        calibration="",
                    )
                except InvalidModelReply:
                    j.update(gate="unjudged", reason="invalid_judge")
            row.update(judge=j, diversity=audit)
            if bus.config.get("quality") and not attributed:
                from scripts import research_signals as quality

                row["quality"] = quality.evaluate(row, scenes[task])
            if bus.config.get("study") == "rd-v4" or bus.config.get("watch"):
                from scripts import research_markers
                row["markers"] = research_markers.compare(data["ai_draft"], result["rewritten_text"])
            write_json(path, row | dict(receipt=digest(row)))
        if attributed:
            event = case_event(result, row["judge"])
            if event == "invalid_measurement" and not row["judge"].get("reused"):
                bus.invalid_measurements = getattr(bus, "invalid_measurements", 0) + 1
            reason = StopPolicy.DISCOVERY.decide(
                event, invalid_measurements=getattr(bus, "invalid_measurements", 0)
            ).stop_campaign
            if reason:
                raise Pause(reason)
        progress(row)
    return rows
