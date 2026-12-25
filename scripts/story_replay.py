"""Exit 2: audit private development archives without opening a provider or a model."""
from collections import Counter

from sandbox.edit_policy import revision_copy, select_edits, source_id
from scripts import research_diagnostics, research_schedule, story_contract as story
from scripts.candidate_isolation import _verify_splices
from scripts.prose_experience import _allowed_tasks
from scripts.provisional_seed import revision
from scripts.research_cases import digest
from scripts.revision_runner import inputs_for
from scripts.phase3_gate import approved_requests, Gate


def replay(adapter, memory_digest):
    allowed = _allowed_tasks(adapter)
    results, errors = Counter(), Counter()

    def archived_error(row):
        # Categories from the original judge only. Never infer new labels from its rationale.
        for issue in row["issues"]:
            label = issue.removeprefix("Uncertain: ").partition(":")[0]
            if label not in ("actor", "quantity", "dialogue", "event", "viewpoint", "causality",
                             "order", "knowledge", "intent"):
                raise ValueError("Unrecognized archived issue category")
            errors[label] += 1

    def span_check(draft, target, text):
        a, b = target
        reason = revision_copy(draft, a, b, text)
        if reason not in ("exact_echo", "cross_span_copy"):
            raise ValueError("Missed archived copy")
        edit = dict(start=a, end=b, source_id=source_id(draft, a, b), text=text)
        selected = select_edits(draft, [edit], policy="revision")
        if selected["rewritten_text"] != draft or selected["edit_stats"]["accepted"]:
            raise ValueError("Unwarranted edit credit")
        _verify_splices(draft, dict(text=draft, applied=selected["applied"]), 0, edit_policy="revision")
        results[reason] += 1

    old = research_diagnostics.read_history(adapter, allowed, span_check=span_check, archived_error=archived_error)
    if results != {"exact_echo": 12, "cross_span_copy": 6} or len(old["judgments"]) != 3:
        raise ValueError("Replay population drift")
    panel = sorted(allowed)
    adapter.input_options = {task: {"context": True} for task in panel}
    adapter.memory_digest = memory_digest
    adapter.judge_model = story.JUDGE
    adapter.phase3_gate = Gate(approved_requests(adapter, panel, revision=True), panel, revision=True)
    coverage = Counter()
    for task in panel:
        for selection in revision.SELECTIONS:
            coverage[selection] += bool(revision.request(**inputs_for(adapter, task), selection=selection)[0])
    identity = story.evaluation_id(adapter.catalog())
    trial = digest([story.trial_id(identity, inputs_for(adapter, task), "seed", [task, revision.VERSION, .9],
                                   memory_digest) for task in panel])
    return dict(evaluation_identity=identity, trial_identity=trial, live_validated=False,
                shadow_code=story.shadow_id(),
                b2=dict(original_rubric="independent-x2-v4", original_fidelity_failures=old["counts"]["fidelity_rejected"],
                        original_issue_counts=dict(errors), new_ratings=0),
                b3=dict(**results, retained_edits=0, literary_credit=0),
                targetable_scenes=dict(coverage), weak_scenes=len(panel),
                schedule=research_schedule.revision_schedule(slots=20, writer_cap=0))
