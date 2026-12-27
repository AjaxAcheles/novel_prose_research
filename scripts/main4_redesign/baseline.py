"""No datasets or service. Compare the exact existing code and settings on an artificial preflight."""

from types import SimpleNamespace

from harness2.benchmarks.novel_prose import NovelProseAdapter

from scripts import (
    research_branches,
    research_evidence,
    research_loop,
    research_schedule,
)
from scripts.main4.forms import route_contract
from scripts.main4_redesign.common import check, freeze, require
from scripts.research_cases import digest


def snapshot():
    check()
    adapter = NovelProseAdapter(rewrite_research=True)
    args = SimpleNamespace(
        max_writer_calls=1,
        max_judge_calls=1,
        max_proposer_calls=1,
        free_writer=[],
        daily_writer_calls=1,
        screen_size=None,
        offline_loop=True,
        campaign_id="static-main4-configuration",
        wall_seconds=1,
        interval_seconds=0,
        until_budget=False,
        rounds=1,
        first_lever=None,
    )
    # config() requires nonzero values to describe a configuration. No transport or
    # reservation is instantiated; the actual experiment budget remains zero.
    cfg = research_loop.config(args, {"synthetic": "no-data"})
    require(adapter.catalog() == {} and adapter._scenes == {}, "Not a clean development adapter")
    return {
        "dry_descriptor": digest(cfg),
        "code": cfg["code"],
        "initial": digest(research_branches.initial("offline")),
        "observations": digest(research_evidence.diagnostics({})),
        "slots": research_schedule.revision_schedule(slots=5, writer_cap=0),
        "adapter_keys": sorted(vars(adapter)),
        "catalog": adapter.catalog(),
        "route": route_contract(),
    }


if __name__ == "__main__":
    freeze("memory/defaults.json", snapshot())
    print(snapshot()["dry_descriptor"])
