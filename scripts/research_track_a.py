"""Host-only Track A mechanical screen on unique LAMP exploration groups. No judging."""

from statistics import mean
from types import SimpleNamespace

from scripts.research_data import panel, pairs
from scripts.research_split import BASE
from scripts import research_editor as ed, research_systems as systems
from scripts.research_signals import signals
from scripts.prose_common import write_json
from scripts.evolution import _edit_ratio
from scripts.wqrm_shadow import SHADOW


def run():
    scenes, explore, _ = panel("lamp")
    references = {r["id"]: r["after"] for r in pairs("explore", "lamp")}
    bus = SimpleNamespace(config=dict(writers=[ed.LIGHTNING]))
    rows = []
    for task in explore:
        scene = scenes[task]
        a = scene["ai_draft"]
        ref = references[scene["revision"]]
        for method in ("algorithmic", "classifier"):
            recipe = systems.switch(ed.BASE | systems.SUPPLEMENT, "paradigm", method)
            result = ed.execute(bus, task, dict(ai_draft=a), recipe)
            b = result["rewritten_text"]
            w = SHADOW.score(a, b)
            if w["status"] != "ok" or result["llm_calls"] or result["local_cpu_seconds"] >= 60:
                raise ValueError("Missing signal or exceeded candidate budget")
            metrics = signals(a, b, genre=scene["genre"])
            rows.append(
                dict(
                    role="explore",
                    id=scene["revision"],
                    method=method,
                    ratio=result["retained_edit"],
                    wqrm_delta=w["delta"],
                    reference_distance_reduction=_edit_ratio(a, ref) - _edit_ratio(b, ref),
                    antislop_delta=metrics["antislop_delta"],
                    style_delta=metrics["style_continuity_delta"],
                    seconds=result["local_cpu_seconds"],
                    judge="unjudged",
                    calls=0,
                )
            )
    summary = {}
    for method in ("algorithmic", "classifier"):
        group = [r for r in rows if r["method"] == method]
        summary[method] = dict(
            n=len(group),
            changes=sum(r["ratio"] > 0 for r in group),
            substantial=sum(r["ratio"] >= 0.03 for r in group),
            max_s=max(r["seconds"] for r in group),
            **{
                k: mean(r[k] for r in group)
                for k in (
                    "ratio",
                    "reference_distance_reduction",
                    "wqrm_delta",
                    "antislop_delta",
                    "style_delta",
                )
            },
        )
    print(summary)
    dest = BASE / "track-a-02.json"
    if dest.exists():
        raise ValueError("Archived Track A screen")
    write_json(dest, dict(rows=rows, summary=summary))


if __name__ == "__main__":
    run()
