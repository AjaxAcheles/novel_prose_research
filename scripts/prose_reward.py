"""Calibrated baseline-relative quality and efficiency eligibility."""
from collections import Counter
from statistics import mean

PAIRWISE_VERSION = "grounded-craft-v3"
RUBRIC_VERSION = "independent-x2-v4"
STORY_RUBRIC = "story-independent-x2-v5"
TIE_THRESHOLD = .35
PRIMARY = ("immersion", "specificity", "characterization", "voice")
DIMENSIONS = {"immersion": .25, "characterization": .20, "voice": .20,
              "specificity": .15, "momentum": .10, "rhythm": .10}
TIER_WEIGHTS = {"poor": .50, "mediocre": .30, "strong": .20}
QUALITY_FLOORS = {"poor": .25, "mediocre": .10, "strong": 0.0}
# Provisional policy values on the new continuous scale. These need review
# against development-only reader evidence before automatic promotion.
MATERIAL_AXIS = 1.0
SUBSTANTIAL_GAIN = .20
SECONDARY = {"momentum", "rhythm"}


def craft_result(votes):
    """Resolve A/B orientation before testing for an independently meaningful gain."""
    axes = {name: mean(v["dimensions"][name] * (1 if v["candidate_side"] == "A" else -1)
                       for v in votes) for name in DIMENSIONS}
    delta = sum(axes[k] * w for k, w in DIMENSIONS.items()) / 2
    return _craft(axes, delta, PAIRWISE_VERSION, 0.)


def independent_result(candidate, reference):
    """Inputs are per-axis means of two 1–7 ratings. Keep raw score units."""
    axes = {k: candidate[k] - reference[k] for k in DIMENSIONS}
    delta = sum(round(100 * weight) * axes[k] for k, weight in DIMENSIONS.items()) / 100
    score = .5 if abs(delta) <= TIE_THRESHOLD else float(delta > 0)
    return _craft(axes, delta, RUBRIC_VERSION, TIE_THRESHOLD) | {
        "score": score, "decision": {0.: "other", .5: "Tie", 1.: "candidate"}[score],
        "tie_threshold": TIE_THRESHOLD,
    }


def _craft(axes, delta, rubric, threshold):
    primary_gains = [name for name in PRIMARY if axes[name] >= MATERIAL_AXIS]
    losses = [name for name, value in axes.items() if value <= -MATERIAL_AXIS]
    protected = [name for name in ("characterization", "voice") if axes[name] <= -MATERIAL_AXIS]
    # Minor secondary costs can accompany a substantial primary improvement.
    # A primary loss or a major secondary loss requires further work.
    tradeoff = not losses or (
        bool(primary_gains) and delta >= SUBSTANTIAL_GAIN
        and set(losses) <= SECONDARY
        and all(axes[name] >= -1 for name in losses)
    )
    material_win = bool(primary_gains) and delta > threshold and tradeoff and not protected
    return {
        "rubric": rubric, "delta": delta, "craft": axes,
        "wins": primary_gains if material_win else [], "losses": losses,
        "material_win": material_win, "tradeoff_acceptable": tradeoff,
        "protected_regression": bool(protected), "protected_losses": protected,
    }


def call_bonus(calls):
    return {0: .20, 1: .15, 2: 0.0}.get(calls, 0.0)


def cohort_reward(rows):
    """Score new comparisons continuously. Preserve historical rubric calculations."""
    versions = {v for row in rows for v in (
        row.get("rubric"), row["judge"].get("rubric"),
        row["judge"].get("comparisons", {}).get("draft", {}).get("rubric")) if v}
    if len(versions) > 1:
        raise ValueError("Incompatible literary rubrics in one cohort")
    if versions & {PAIRWISE_VERSION, RUBRIC_VERSION, STORY_RUBRIC}:
        return _current_cohort(rows, versions.pop())
    return _legacy_cohort(rows)


def _current_cohort(rows, rubric):
    groups = {tier: [] for tier in TIER_WEIGHTS}
    material = {tier: [] for tier in TIER_WEIGHTS}
    protected = unacceptable = incomplete = strong_losses = voice_losses = 0
    outcomes, gains, regressions = Counter(), Counter(), Counter()
    for row in rows:
        tier = row["quality_tier"]
        verdict = row["judge"]
        gate = verdict["gate"]
        comparison = verdict.get("comparisons", {}).get("draft", {})
        win = False
        if gate in ("skipped", "unjudged", "input_conflict", "control_unavailable", "repair_only"):
            incomplete += 1
            outcomes[gate] += 1
            continue
        if gate == "passed" and verdict.get("abstained"):
            value, outcome = 0., "abstention"
        elif gate == "passed" and comparison.get("delta") is not None:
            value = comparison["delta"]
            win = comparison.get("material_win", False)
            losses = comparison.get("losses", [])
            protected += bool(comparison.get("protected_regression"))
            unacceptable += not comparison.get("tradeoff_acceptable", True)
            voice_losses += "voice" in losses
            if tier == "strong" and (value < 0 or losses):
                strong_losses += 1
            gains.update(comparison.get("wins", []))
            regressions.update(losses)
            outcome = ("win" if win else "tie" if comparison.get("decision") == "Tie"
                       else "loss" if value < 0 else "tie")
        elif gate == "noop" and row.get("edit_ratio") == 0:
            value, outcome = 0., "abstention"
        else:
            # Failed or incomplete scenes cannot inflate the cohort average.
            value, outcome = -1., gate if gate != "passed" else "incomplete"
            incomplete += (gate not in ("fidelity", "diversity", "noop", "constraints")
                           or bool(row["result"].get("runtime_error"))
                           or bool(row["result"].get("budget_exceeded")))
            strong_losses += tier == "strong"
        outcomes[outcome] += 1
        groups[tier].append(value)
        material[tier].append(win)

    means = {tier: mean(values) for tier, values in groups.items() if values}
    weights = sum(TIER_WEIGHTS[tier] for tier in means)
    score = sum(TIER_WEIGHTS[tier] * value for tier, value in means.items()) / weights if weights else 0.
    material_rates = {tier: mean(values) for tier, values in material.items() if tier != "strong" and values}
    eligible = (
        score > 0 and any(any(material[tier]) for tier in ("poor", "mediocre"))
        and not (protected or unacceptable or strong_losses or incomplete)
    )
    return {
        "rubric": rubric, "quality": score, "quality_by_tier": means,
        "quality_eligible": eligible, "outcomes": dict(outcomes), "gains": dict(gains),
        "regressions": dict(regressions), "strong_control_losses": strong_losses,
        "severe_voice_losses": voice_losses, "protected_regressions": protected,
        "unacceptable_tradeoffs": unacceptable, "incomplete": incomplete,
        "material_win_rate_by_tier": material_rates, "efficiency_bonus": 0.0,
        "ranking_score": score,
    }


def _legacy_cohort(rows):
    groups = {tier: [] for tier in TIER_WEIGHTS}
    voice_losses = 0
    outcomes, gains, regressions = Counter(), Counter(), Counter()
    for row in rows:
        tier = row["quality_tier"]
        verdict = row["judge"]
        value = -1.0
        if verdict["gate"] == "passed":
            comparison = verdict["comparisons"]["draft"]
            value = comparison["delta"]
            outcome = "abstention" if verdict.get("abstained") else "win" if value > 0 else "loss" if value < 0 else "tie"
            outcomes[outcome] += 1
            gains.update(comparison.get("wins", []))
            regressions.update(comparison.get("losses", []))
            # The blind judge rates A minus B. Normalize before combining swapped votes.
            voice = [vote["dimensions"]["voice"] * (1 if vote["candidate_side"] == "A" else -1)
                     for vote in comparison.get("votes", [])]
            if voice and mean(voice) <= -1.5:
                voice_losses += 1
        elif verdict["gate"] == "noop" and row.get("edit_ratio") == 0:
            # An identical control can't have lost quality. It earned no benefit either.
            value = 0.0
            outcomes["abstention"] += 1
        else:
            outcomes[verdict["gate"]] += 1
        groups[tier].append(value)
    means = {tier: mean(values) for tier, values in groups.items() if values}
    weights = sum(TIER_WEIGHTS[tier] for tier in means)
    score = sum(TIER_WEIGHTS[tier] * value for tier, value in means.items()) / weights
    material = {tier: mean(value >= threshold for value in groups[tier])
                for tier, threshold in (("poor", .35), ("mediocre", .20)) if groups[tier]}
    strong_losses = sum(value < 0 for value in groups["strong"])
    eligible = (voice_losses == 0 and not strong_losses
                and all(value >= QUALITY_FLOORS[tier] for tier, value in means.items())
                and all(value >= {"poor": .50, "mediocre": 1 / 3}[tier] for tier, value in material.items()))
    bonus = mean(call_bonus(row["result"]["llm_calls"]) for row in rows) if eligible and score > 0 else 0.0
    return {"quality": score, "quality_by_tier": means, "quality_eligible": eligible,
            "outcomes": dict(outcomes), "gains": dict(gains), "regressions": dict(regressions),
            "strong_control_losses": strong_losses, "severe_voice_losses": voice_losses, "material_win_rate_by_tier": material,
            "efficiency_bonus": bonus, "ranking_score": score + bonus}
