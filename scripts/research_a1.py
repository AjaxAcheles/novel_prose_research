"""Bounded A1 amendment. Building the proposal confers no call authority."""

import hashlib
import json
import re
import time
from pathlib import Path

from scripts import research_a1_review as review
from scripts import research_autonomy as guard
from scripts import research_editor as editor
from scripts import research_input_review as inputs
from scripts import research_loop as loop
from scripts import story_contract as story
from scripts.prose_common import ROOT, InvalidModelReply, read_json, write_json
from scripts.research_cases import digest, local, project_inputs
from scripts.research_ledger import transaction
from scripts.research_stops import StopPolicy
from scripts.research_transport import Pause
from scripts.sealed_exclusion import PIN, Exclusion

SOURCE = "e213d0240ca31fea0c2814ae8891bff18bda27e5453c09a0d9409b973dddbfe9"
CAMPAIGN = "autonomy-prose-a1-mini-01"
MODEL = "codex_cli/gpt-6.2-sol"
PANELS = (("E01", "P02"), ("E04", "P03"), ("E05", "Wglass"))
# Per positive input: two fidelity checks and all three pairs in both orders.
# Glass is an exact restraint control. No reader or fidelity calls on that input.
SCREEN = dict(writer=4, judge=16, research=2)
CAPS = dict(
    discovery=dict(writer=8, judge=32, research=6), challenge=dict(writer=4, judge=8, research=0)
)


def _bound_files():
    base = local(ROOT, "runs/rewrite-research")
    raw = local(base, "autonomy-readiness-01/design/pilot.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE or story.JUDGE != MODEL:
        raise ValueError("Unrecognized A1 source or Sol model")
    old = json.loads(raw)
    scenes = {"control": old["identity_control"]}
    prompts = {}
    for name, spec in old["member_file_pins"].items():
        folder = local(base, spec["study"])

        text = _source(folder, spec, "draft")
        locks = [text[a:b] for a, b in spec["protected"]]
        requirements = []
        if name.startswith("E"):
            desc = read_json(local(folder, "controlled/scenes/" + name[1:] + "/contract.json"))
            requirements = list(desc["requirements"])
            locks = desc["locks"]
        requirements.append(
            "Preserve these exact words in their original order: "
            + json.dumps(locks, ensure_ascii=False)
        )
        inputs = dict(
            ai_draft=text, context_before=_source(folder, spec, "preceding"), outline=requirements
        )
        if digest(inputs) != spec["source_binding"]:
            raise ValueError("Changed source projection")
        pool = guard.slot_pool(text, {digest(text): spec["protected"]})
        if digest(pool) != spec["pool_hash"]:
            raise ValueError("Changed candidate sites")
        initial, _ = editor.request(inputs, sorted(pool[:3]), "recast", allow_keep=True)
        prompts[name] = digest(initial)
        scenes[spec["task"]] = dict(
            **inputs,
            unavailable=False,
            control=False,
            book=digest(["A1", name]),
            revision=digest(inputs),
            tier="poor",
        )
    return old, scenes, prompts


def _source(folder, spec, k):
    content = local(folder, spec[k]).read_bytes()
    if hashlib.sha256(content).hexdigest() != spec[k + "_file_hash"]:
        raise ValueError("Changed synthetic input")
    return content.decode().removesuffix("\n")


def proposal(*, source_reviews=None):
    """Read only the six previously registered synthetic settings. No providers."""
    old, scenes, prompts = _bound_files()
    panels = old["discovery_panels"] + [old["challenge"]["panel"]]
    if panels != [[old["member_file_pins"][k]["task"] for k in pair] for pair in PANELS]:
        raise ValueError("Changed enrollment order")
    files = (
        "main4/alignment.py",
        "main4/forms.py",
        "main4/common.py",
        "main4_redesign/judgment.py",
        "main4_redesign/common.py",
        "main4/nomination.py",
    )
    code = digest([loop.code_digest(), [local(Path(__file__).parent, k).read_text() for k in files]])
    plan = dict(
        name=CAMPAIGN,
        profile=review.VERSION,
        prior=SOURCE,
        code=code,
        prompts=prompts,
        panels=panels,
        enrollment=guard.enrollment(scenes, [t for panel in panels for t in panel]),
        locks={spec["task"]: spec["protected"] for spec in old["member_file_pins"].values()},
        evaluation=story.evaluation_id(old["discovery"]["enrollment"]),
        roles={k: [MODEL, "medium"] for k in SCREEN},
        caps=CAPS,
        wall_seconds=dict(discovery=2400, challenge=1200, total=3600),
        ceiling=sum(sum(c.values()) for c in CAPS.values()),
        historical_floor="report only",
        quote_review_below=review.QUOTE_ALERT,
        wqrm="off",
        writer_temperature=None,
        promotion=False,
        independent_confirmation=False,
        dispatchable=False,
        authorized_calls=0,
    )
    plan["suitability"] = inputs.panel(scenes, plan["locks"], source_reviews)
    return plan, scenes


def _phase(plan, scenes, phase, offline, frozen):
    first, second, challenge = plan["panels"]
    tasks = first + second if phase == "discovery" else challenge
    locks = {digest(scenes[t]["ai_draft"]): plan["locks"][t] for t in tasks}
    config = dict(
        version=loop.VERSION,
        review_profile=review.VERSION,
        slot_profile=guard.SLOTS,
        autonomy=guard.VERSION,
        campaign=CAMPAIGN + "-" + phase,
        promotion=False,
        quality=None,
        writers=[MODEL],
        judge=MODEL,
        rubric=story.STORY_RUBRIC,
        offline=offline,
        rounds=len(tasks) // 2,
        size=2,
        interval=0,
        first="auto",
        slot_locks=locks,
        required_sites={t: plan["suitability"][t]["required_sites"] for t in tasks},
        index=PIN,
        code=plan["code"],
        track="synthetic-a1",
        enrollment=guard.enrollment(scenes, tasks),
        explore=digest(tasks),
        reserve=digest([]),
        heldout="unavailable",
        wall=plan["wall_seconds"][phase],
        daily=12,
        caps=CAPS[phase],
        identity=digest([plan, phase, frozen]),
        restraint_task=tasks[-1] if frozen else None,
    )
    return config, tasks


def screen_stop(report, boundary, frozen=False):
    """Pure decision shared by the live supervisor and counterfactual replay."""
    # An editorial outcome can block a lead. The campaign stops only at a
    # registered boundary or on a system fault, even if *every* revision failed.
    if boundary not in (None, "panel_exhausted", "challenge", "confirmation_unavailable"):
        return boundary
    matched = report["comparison"]["challenger"]
    if any(h.get("control_regression") for h in report["history"]):
        return "control_regression"
    health = StopPolicy.DISCOVERY.decide(
        "keep",
        degenerations=sum(h.get("degeneration", 0) for h in report["history"]),
        invalid_measurements=sum(h.get("invalid_measurements", 0) for h in report["history"]),
    )
    if health.stop_campaign:
        return health.stop_campaign
    if frozen:
        return "transfer" if matched["transfer"] else "no_transfer"
    if boundary != "panel_exhausted":
        return boundary
    if not any(h["applied_edits"] for h in report["history"]):
        return "no_review"
    if matched["failed"] and "unmeasured" in matched["outcomes"].values():
        return "measurement"
    if boundary == "panel_exhausted" and "inconclusive" in matched["outcomes"].values():
        return "inconclusive"
    return boundary


class _Pilot(guard.GuardedTransport):
    """Same loop and ledger, scoped to one challenger and a fixed transfer pair."""

    attributed = True

    def __init__(self, root, plan, scenes, simulator, checkpoint, frozen=None):
        self.frozen = frozen
        self.checkpoint = checkpoint
        phase = "challenge" if frozen else "discovery"
        cfg, self.tasks = _phase(plan, scenes, phase, simulator is not None, frozen)
        self.sources = {
            t: project_inputs(scenes[t], supplied_outline=scenes[t]["outline"]) for t in self.tasks
        }
        self.started = time.time()
        if simulator is None:
            binding = read_json(local(root, "binding.json"))
            if (
                binding.get("approved_plan") != digest(plan)
                or binding.get("offline") is not False
                or root != local(ROOT, "runs/rewrite-research/" + CAMPAIGN)
            ):
                raise ValueError("Unbound live pilot")
        self.total_deadline = (
            read_json(local(root, "binding.json"))["started"] + plan["wall_seconds"]["total"]
        )
        folder = local(root, phase)
        folder.mkdir(mode=0o700)
        write_json(folder / "loop.json", dict(contract=cfg, started=self.started))
        super().__init__(folder, cfg, self.started + cfg["wall"], simulator)

    def check(self):
        if (self.root.parent.parent / "STOP").exists():
            raise Pause("operator")
        remaining = min(super().check(), int(min(self.deadline, self.total_deadline) - time.time()))
        if remaining < 1:
            raise Pause("wall")
        return remaining

    def request(self, resource, stage, model, settings, payload, index=0):
        if model != MODEL or resource not in SCREEN:
            raise Pause("route")
        if resource == "writer" and (not re.fullmatch(r"prose-[a-f0-9]{64}", stage) or index != 0):
            raise Pause("route")
        if resource == "judge" and (
            not re.fullmatch(r"(rating|fidelity)-[a-f0-9]{64}", stage) or index != 1
        ):
            raise Pause("route")
        if resource == "research":
            if self.frozen or stage not in ("propose", "propose-repair", "reflect", "reflect-repair"):
                raise Pause("invalid")
            # Leave one reflection after this proposal. The next screen
            # needs a proposal and a reflection even if it uses no repairs.
            left = self.config["caps"]["research"] - self.usage().get("research", 0)
            need = 1 + int(stage.startswith("propose")) + 2 * (self.config["rounds"] - self.round)
            if left < need:
                raise Pause("budget")
        return super().request(resource, stage, model, settings, payload, index)

    def write(self, task, recipe, prompt, words, index):
        """Check the complete projected prompt against this panel's registered source."""
        panel = self.tasks[2 * (self.round - 1) : 2 * self.round]
        if task not in panel or recipe != self.pair.get(self.arm):
            raise Pause("route")
        data = self.sources[task]
        draft = data["ai_draft"]
        targets = json.loads(prompt.split("\n\n", 1)[1])["targets"]
        allowed = guard.slot_pool(draft, self.config["slot_locks"])
        # Sentences may repeat. Resolve in source order, never by generated offsets.
        sites = []
        for value in targets.values():
            site = next(
                (
                    (a, b)
                    for a, b in sorted(allowed)
                    if (not sites or a >= sites[-1][1]) and draft[a:b] == value
                ),
                None,
            )
            if site is None:
                raise Pause("route")
            sites.append(site)
        if not 1 <= len(sites) <= 3 or editor.request(
            data, sites, recipe["instruction"], allow_keep=True
        ) != (prompt, words):
            raise Pause("route")
        return super().write(task, recipe, prompt, words, index)

    def call(self, prompt, context, label):
        # Each vote or source check gets one attempt. A malformed reply is
        # missing evidence, never license to borrow from the next comparison.
        if not label.endswith("-json-1"):
            raise InvalidModelReply("No A1 judgment retries")
        return super().call(prompt, context, label)

    def check_pair(self, arms, active):
        if set(arms) != {"base", "challenger"} or arms["base"] != active:
            raise Pause("invalid")
        changed = {k for k, v in arms["challenger"].items() if active.get(k) != v}
        if len(changed) != 1 or not changed <= guard.SLOT_LEVERS:
            raise Pause("invalid")
        if self.frozen and arms != self.frozen["arms"]:
            raise Pause("invalid")
        self.pair = arms
        available = self.usage()
        # Reserve the full pair and its reflection before either writer starts.
        needed = CAPS["challenge"] if self.frozen else SCREEN | dict(research=1)
        if any(available.get(k, 0) + n > self.config["caps"][k] for k, n in needed.items()):
            raise Pause("budget")

    def _reason(self):
        reason = super()._reason()
        if not self.screened:
            return reason
        report = self.screened[-1]
        reason = screen_stop(report, reason, bool(self.frozen))
        if reason is None:
            spent = self.usage()
            if any(spent.get(k, 0) + n > self.config["caps"][k] for k, n in SCREEN.items()):
                return "budget"
            if self.checkpoint("second_screen", report["receipt"]) is not True:
                return "operator"
        return reason


def _freeze_lead(bus, result):
    if result["reason"] != "challenge" or len(result["leads"]) != 1:
        raise ValueError("Expected one frozen lead")
    lead = result["leads"][0]
    rd = local(bus.root, f"round-{lead['round']:06}")
    report = read_json(local(rd, "report.json"))
    snapshot = read_json(local(rd, "snapshot.json"))
    arms = snapshot["content"]["arms"]
    if (
        report.pop("receipt") != lead["report"]
        or digest(report) != lead["report"]
        or digest(snapshot["content"]) != snapshot["receipt"]
        or {k: digest(v) for k, v in arms.items()} != report["recipe_digests"]
        or guard.evidence(report)["leads"] != ["challenger"]
    ):
        raise ValueError("Unverified challenge comparator")
    return dict(arms=arms, lever=report["lever"], receipt=lead["report"])


def conduct(root, *, checkpoint, simulator=None, approved_plan=None, source_reviews=None):
    """One supervised invocation under a trusted caller's separate, explicit grant.

    The digest binds that caller's grant to a particular plan. It is not proof of
    consent. There is deliberately no CLI flag, environment switch or auto-resume.
    """
    plan, scenes = proposal(source_reviews=source_reviews)
    offline = simulator is not None
    if not callable(checkpoint):
        raise TypeError("Supervisor required")
    if offline:
        if approved_plan is not None or not callable(simulator) or not simulator:
            raise ValueError("Mixed authorization")
    elif approved_plan != digest(plan) or root != local(ROOT, "runs/rewrite-research/" + CAMPAIGN):
        raise ValueError("Separate live approval required")
    checks = plan["suitability"]
    if set(checks) != {t for p in plan["panels"] for t in p} or not all(
        item["ready"] is True for item in checks.values()
    ):
        raise Pause("unsuitable_input")
    if (root.parent / "STOP").exists() or root.is_symlink():
        raise Pause("operator")
    # Exclusive creation makes the common clock and all subcaps single-use,
    # including after an interruption. Never reopen or remove a prior STOP.
    root.mkdir(mode=0o700)
    try:
        with transaction(root, "binding", {}) as binding:
            binding.update(
                started=time.time(),
                offline=offline,
                approved_plan=approved_plan,
                plan=digest(plan),
                caps=plan["caps"],
            )
        index = Exclusion()
        reviews = {}

        def supervise(stage, receipt):
            if stage not in reviews:
                reviews[stage] = dict(receipt=receipt, proceed=checkpoint(stage, receipt) is True)
                write_json(local(root, "checkpoints.json"), reviews)
            if reviews[stage]["receipt"] != receipt:
                raise ValueError("Changed review checkpoint")
            return reviews[stage]["proceed"]

        results = {}
        frozen = None
        for phase in ("discovery", "challenge"):
            bus = _Pilot(root, plan, scenes, simulator, supervise, frozen)
            panel = {k: scenes[k] for k in ["control", *bus.tasks]}
            result = bus.run(index, panel, bus.tasks, bus.started)
            results[phase] = result
            if phase == "challenge" or result["reason"] != "challenge":
                break
            frozen = _freeze_lead(bus, result)
            alerts = bus.screened[-1]["comparison"]["challenger"]["quote_reviews"]
            if not supervise("challenge_quote_review" if alerts else "challenge", frozen["receipt"]):
                break
            if time.time() >= bus.total_deadline or (root / "STOP").exists():
                break
        spent = {k: sum(r["spent"].get(k, 0) for r in results.values()) for k in SCREEN}
        summary = dict(
            results=results,
            checkpoints=reviews,
            spent=spent,
            offline=offline,
            promotion=False,
            human_preference=None,
            independent_replication=False,
            plan=digest(plan),
        )
        write_json(local(root, "closeout.json"), dict(content=summary, receipt=digest(summary)))
        return summary
    finally:
        local(root, "STOP").touch(exist_ok=True)


if __name__ == "__main__":
    # Plan inspection only, including when unexpected arguments are supplied.
    candidate, _ = proposal()
    print(json.dumps(dict(plan=candidate, binding=digest(candidate)), indent=2, sort_keys=True))
