"""Prospective negative and restart tests on the settled proof, with no worker calls."""

from copy import deepcopy

from harness2.benchmarks.novel_prose import NovelProseAdapter

from scripts.main4_redesign import cycle, host
from scripts.main4_redesign.common import check, data, freeze, require


def refused(fn):
    try:
        fn()
    except ValueError as exc:
        return str(exc)
    raise AssertionError("Missing scope gate")


def practice():
    adapter = NovelProseAdapter(rewrite_research=True)
    require(adapter.editorial_research_hooks() is None, "Hooks enabled without consent")
    return adapter, adapter.editorial_research_hooks(experimental_failure_memory=True)


def execute(verify=False):
    check()
    adapter, port = practice()
    inputs, rows, _ = cycle.panel()
    summary, events = port.observe(1, "base", rows, inputs)
    original, _ = port.lesson(events)
    replay = port.retrieval(original, persist=False)
    fail = {}
    false_input = deepcopy(inputs)
    false_input[next(iter(inputs))]["ai_draft"] = "Outside panel."
    fail["off_panel"] = refused(lambda: port.observe(1, "base", rows, false_input))
    fake = deepcopy(events)
    fake[0]["inferred"] = "posture"
    fail["diagnosis_change"] = refused(lambda: port.lesson(fake))
    counterfeit = deepcopy(original)
    counterfeit["lessons"][0]["component"] = "candidate.posture"
    fail["substituted"] = refused(lambda: port.retrieval(counterfeit))
    fail["unpublished"] = refused(
        lambda: port.design(summary, [{"component": "candidate.posture"}])
    )
    fail["stale_snapshot"] = refused(lambda: port.design(summary, replay))
    fail["republish"] = refused(lambda: port.retrieval(original, persist=True))
    fail["withheld_on_closed"] = refused(lambda: port.design(summary, []))
    kind = host.validate_lesson(replay)
    fail["worker"] = refused(
        lambda: port.select({"choice": kind, "program": host.program(kind)}, [])
    )
    adapter._catalog = {"synthetic": "enrolled"}
    fail["reenrolled"] = refused(lambda: port.next_research(events))
    _, second = practice()
    _, new_events = second.observe(1, "base", rows, inputs)
    candidate, _ = second.next_research(new_events)
    following = host.validate_lesson(candidate["lessons"])
    require(
        kind != following and following == data("memory/cycle.json")["decision"]["next_type"],
        "Restart drift",
    )
    out = {
        "negative_tests": fail,
        "with_old_positive_only": kind,
        "with_negative_memory_after_restart": following,
        "automatic_rules": 0,
        "attempts": 0,
    }
    freeze("memory/boundary-stress.json", out, verify)
    return out


if __name__ == "__main__":
    print(execute())
