"""Pinned high-marker exploration and one shared quota across all rd-v3 campaigns."""

from datetime import datetime, timezone

from scripts import research_evidence as evidence
from scripts.prose_common import read_json
from scripts.research_cases import digest, local
from scripts.research_ledger import transaction
from scripts.research_signals import features
from scripts.research_split import BASE

ROOT = BASE.parent / "rd-v3"
PANEL_PIN = "158e54cc29d246b7d8eda0941d6aa53fd502c26afdfee64861b3b73257f637d9"
LIMITS = {"writer": 60, "codex": 80}


def panel(scenes, eligible):
    rows = read_json(local(ROOT, "panel.json"))
    if digest(rows) != PANEL_PIN:
        raise ValueError("Panel registry drift")
    ordered = []
    for row in rows:
        if row["source"] != "lamp":
            continue
        t = "dev/edit-" + row["component"]
        if (
            t not in eligible
            or row["density"] < 20
            or features(scenes[t]["ai_draft"])["slop"] != row["density"]
        ):
            raise ValueError("Not a high-marker exploration task")
        if not row["previous"]:
            ordered.append(t)
    return ordered


def bind(cfg, cycle):
    if cycle=="pilot":
        from scripts.research_pilot_local import bind as bind_pilot
        return bind_pilot(cfg,ROOT)
    if (
        cfg["campaign"] != f"rd3-cycle-{cycle:02d}"
        or cfg["rounds"] != 1
        or cfg["caps"] != {"writer": 10, "judge": 26, "research": 2}
        or cfg["writers"] != ["ollama/qwen3.5:9b"]
        or cycle not in (1, 2)
    ):
        raise ValueError("Unknown design or budget")
    cfg.update(
        study="rd-v3",
        cycle=cycle,
        design={1: "sentence", 2: "frames"}[cycle],
        panel_pin=PANEL_PIN,
    )
    cfg["identity"] = digest([cfg["identity"], PANEL_PIN, cfg["design"], cycle])


def reserve(folder, campaign, key, resource, *, limits=None):
    """Lock a session-wide ledger with dated entries. Count before any inference."""
    from scripts.research_transport import Pause

    if limits is None:
        limits = LIMITS
    kind = "writer" if resource == "writer" else "codex"
    with transaction(folder, "session", dict(limits=limits, attempts={})) as state:
        if state["limits"] != limits:
            raise ValueError("Changed session caps")
        attempts = state["attempts"]
        if key in attempts:
            raise Pause("delivery")
        if sum(a["kind"] == kind for a in attempts.values()) >= limits[kind]:
            raise Pause("budget")
        attempts[key] = dict(
            campaign=campaign,
            kind=kind,
            resource=resource,
            utc=datetime.now(timezone.utc).isoformat(),
        )


def import_verified(store, index):
    path = BASE.parent / "rd-v2/live-screen/_procedures/verified.json"
    entries = read_json(path)["entries"]
    evidence.verify(entries, index)
    for entry in entries:
        evidence.publish(store, index, entry["payload"])


def screen(base, config):
    from scripts.research_editor import check_recipe
    from scripts.research_systems import switch

    locked = base | dict(paradigm="fact_locked", temperature=0.65)
    arms = dict(
        base=base,
        algorithmic=switch(base, "paradigm", "algorithmic"),
        whole_passage=switch(base, "paradigm", "whole_passage"),
        challenger=locked,
        repair=locked | dict(calls=2),
    )
    return {k: check_recipe(v, config["writers"]) for k, v in arms.items()}
