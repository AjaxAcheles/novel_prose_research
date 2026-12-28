"""One sealed, budgeted and restartable rewriting campaign. Never touches promotion."""

import fcntl
import json
import re
import signal
import time
from pathlib import Path

from scripts import prose_experience as memory
from scripts import research_branches as branches
from scripts import research_cases as cases
from scripts import research_evidence as evidence
from scripts import research_signals as quality
from scripts import research_editor as editor
from scripts import research_v3 as v3
from scripts import research_rd3 as rd3
from scripts import research_rd4 as rd4
from scripts import research_pilot_local as pilot
from scripts import research_rehearsal as sim
from scripts import story_contract as story
from scripts import writer_providers as providers
from scripts.candidate_isolation import probe_isolation
from scripts.prose_common import read_json, write_json
from scripts.research_cases import digest, local
from scripts.research_ledger import Pending, Refused, transaction
from scripts.research_transport import Pause, Transport
from scripts.sealed_exclusion import PIN, Exclusion

VERSION = "sealed-loop-v2"
PUBLIC = "loop-status.json"


def registry(adapter):
    """Only explicitly registered new dev pins with prior independent clearance qualify."""
    root = adapter.root
    path = local(root, "runs/rewrite-research/_history/confirmation.json")
    used = cases.prior_exposure(root, adapter._scenes)
    fresh = []
    if path.exists():
        registry = read_json(path)
        for t, proof in registry.items():
            scene = adapter._scenes[t]
            if (
                not t.startswith("dev/confirm-")
                or scene["unavailable"]
                or t in used
                or proof != {"pin": scene["revision"], "clearance": "independent-new-book-v1", "unused": True}
            ):
                raise ValueError("Invalid confirmation registration")
            fresh.append(t)
    inventory = cases.inventory(adapter._scenes, used, verified_unused=fresh)
    if len({inventory[t]["book"] for t in fresh}) != len(fresh):
        raise ValueError("Require independent confirmation books")
    other = {r["book"] for t, r in inventory.items() if t not in fresh}
    if any(inventory[t]["overlaps"] or inventory[t]["book"] in other for t in fresh):
        raise ValueError("Overlapping confirmation pool")
    panels = cases.reserve_panels(inventory)
    return adapter._scenes, panels["exploration"], panels["confirmation"]


def code_digest():
    code = Path(__file__).parent
    files = [
        *code.glob("research*.py"),
        *code.glob("provisional_seed/*.py"),
        *(
            code / name
            for name in (
                "writer_providers.py",
                "sealed_exclusion.py",
                "prose_experience.py",
                "evolution.py",
                "matched_fixtures.json",
            )
        ),
    ]
    return digest({str(p.relative_to(code)): p.read_text() for p in files})


def config(args, dev):
    caps = dict(writer=args.max_writer_calls, judge=args.max_judge_calls, research=args.max_proposer_calls)
    tag = getattr(args, "local_ollama_model", None)
    writers = ["ollama/" + tag] if tag else args.free_writer or [providers.LIGHTNING]
    daily = args.local_daily_writer_calls if tag else args.daily_writer_calls
    size = args.screen_size if args.screen_size is not None else (2 if args.offline_loop else 5)
    if (
        not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", args.campaign_id or "")
        or not all(
            type(n) is int and n > 0 for n in [*caps.values(), daily, args.wall_seconds]
        )
        or args.interval_seconds < 0
        or not 2 <= size <= 16
        or args.offline_loop
        and size != 2
        or len(set(writers)) != len(writers)
        or (not tag and not set(writers) <= set(providers.RESEARCH_WRITERS)
            and not (getattr(args, "watch", False) and len(writers)==1 and writers[0] in providers.CLINE_FREE))
    ):
        raise ValueError(
            "Require campaign ID, explicit positive run/day/wall caps, valid writers and screen size"
        )
    return dict(
        version=VERSION,
        rubric=story.STORY_RUBRIC,
        identity=digest(
            [
                story.evaluation_id(dev),
                quality.VERSION,
                quality.PROFILE_PIN,
                quality.PIN,
                getattr(args, "edit_source", None),
                story.shadow_id(),
            ]
        ),
        quality=quality.VERSION,
        campaign=args.campaign_id,
        track=getattr(args, "edit_source", None) or "dev",
        offline=args.offline_loop,
        rounds=None if args.until_budget else args.rounds,
        daily=daily,
        caps=caps,
        wall=args.wall_seconds,
        size=size,
        writers=writers,
        judge=story.JUDGE,
        first=args.first_lever or "auto",
        interval=args.interval_seconds,
        index=PIN,
        code=code_digest(),
        heldout="unavailable",
        promotion=False,
    )


def claim(folder, root, confirmation):
    with transaction(root, "exposure", {}) as records:
        available = [t for t in confirmation if t not in records or records[t] == folder]
        if len(available) < 2:
            return []
        result = available[: min(4, len(available))]
        records.update(dict.fromkeys(result, folder))
        return result


def reflect(bus, index, folder, store, history, plan, action, reason):
    citations = []
    for h in history:
        obs = dict(
            h,
            lever=plan["lever"],
            decision=action,
            reason=reason,
            rubric=story.STORY_RUBRIC,
            changes=plan["changes"][h["arm"]],
        )
        citations.append(dict(id=digest(obs)[:20], observation=obs, family=h.get("paradigm", "hybrid")))
    record = memory._record(folder, citations, [], status="pending")
    pending = memory._store_record(store, record)
    if pending["status"] == "complete":
        return pending
    bus.arm = "memory"
    bus.publish()
    prompt = """Reflect on all screened branches, even if every editor failed or abstained. Separate procedural gains from confirmed literary gains. Never convert a skipped comparison to a tie.
Treat skipped and uncertain as unjudged. Do not attribute bundled effects. Return a JSON array of
{component,cue,lesson,confidence (high/medium/low),verdict (helped/hurt/no observed effect/confounded),
citations (list of exact evidence IDs)}. Generic lessons only, no source text or names.\n"""
    if getattr(bus, "attributed", False) is True:
        prompt += (
            "These are exploratory AI readings. Wins compare to the draft. Direct gains also "
            "beat the active editor on the same input. Separate deliberate KEEP from copying, "
            "invalid replies, filter decisions and lack of opportunity. Readings count delivered votes. "
            "Literary counts completed draft comparisons. A split is inconclusive. An inherited case "
            "blocks credit without demonstrating harm by the challenger. Only an explicit retirement "
            "field establishes which arm was retired. Local harm rejects a revision. A selector miss "
            "or no opportunity supplies no evidence of prose quality. "
            "Recommend a specific falsifiable adjustment, or describe the missing evidence.\n"
        )
    if getattr(bus, "config", {}).get("watch"):
        prompt += (
            "No fresh confirmation. Distinguish complete exact echoes, malformed envelopes, rejected "
            "changes, CPU-only changes and ineligible outputs. qualified counts require all gates. "
            "A craft or proxy win by itself is insufficient. Include a concrete next mechanism to test.\n"
        )
    for attempt in range(2):
        raw = bus.research(
            "reflect" if not attempt else "reflect-repair",
            prompt + json.dumps(index.check(citations), sort_keys=True),
        )
        try:
            lessons = index.check(memory._valid_reflection(raw, citations))
            break
        except (ValueError, TypeError, KeyError):
            if attempt:
                raise Pause("invalid") from None
            prompt += "Retry. Use only listed citations and short generic JSON fields.\n"
    return memory._store_record(store, record | dict(status="complete", lessons=lessons))


def freeze(path, create):
    if path.is_symlink():
        raise ValueError("Invalid linked checkpoint")
    if path.exists():
        record = read_json(path)
        if record["receipt"] != digest(record["content"]):
            raise ValueError("Changed loop snapshot")
        return record["content"]
    value = create()
    write_json(path, dict(receipt=digest(value), content=value))
    return value


def run(bus, index, scenes, explore, reserve, started):
    root = bus.root
    store = local(root, "memory")
    cfg = bus.config
    attributed = getattr(bus, "attributed", False) is True
    if attributed:
        from scripts import research_a1_review as review
        if reserve or cfg.get("review_profile") != review.VERSION:
            raise ValueError("Attributed review is exploration only")
    bounded = cfg.get("study") == rd4.STUDY
    watch = cfg.get("watch")
    shared = local(root.parent, "_offline_procedures" if bus.simulator else "_procedures")
    if watch:
        from scripts import research_watch as continuous
    if cfg.get("sprint"):
        if reserve or bus.simulator or cfg["sprint"]!="codex-sprint-01":
            raise ValueError("Isolated exploration only")
    elif not attributed:
        evidence.seed(shared, index)
    if cfg["version"] == v3.VERSION and not cfg.get("sprint") and not attributed:
        v3.import_lessons(shared, index)
        if cfg.get("study") or watch:
            rd3.import_verified(shared,index)
        if bounded or watch:
            rd4.import_lessons(shared, index)
        if watch:
            continuous.import_lessons(shared, index)
    global_store = root if bus.simulator else bus.daily_folder
    status = dict(
        version=cfg["version"],
        offline=cfg["offline"],
        round=0,
        action="start",
        reason="ready",
        lever="none",
        counts={},
        caps=cfg["caps"],
        started=int(started),
        experience_delta=0,
    )

    def publish():
        records = memory._read_records(store)
        exposed = local(global_store, "exposure.json")
        used = read_json(exposed) if not attributed and exposed.exists() else {}
        free = sum(t not in used for t in reserve)
        mode = "confirmation_enabled" if free >= 2 or status.get("confirming") else "exploration_mode"
        write_json(
            root / PUBLIC,
            status
            | dict(
                elapsed=int(time.time() - started),
                usage=bus.usage(),
                dispatch=bus.dispatch_counts(),
                pending=sum(r["status"] == "pending" for r in records),
                mode=mode,
                remaining=free,
            ),
        )

    bus.publish = publish

    def progress(row):
        j = row["judge"]
        key = "literary" if j["comparisons"] else j["gate"]
        counts = status["counts"]
        counts[key] = counts.get(key, 0) + 1
        publish()

    def step(n, state):
        folder = local(root, f"round-{n:06d}")
        for name in (
            "base",
            "challenger",
            "incumbent",
            "monitor",
            "probe",
            "composed",
            "algorithmic",
            "classifier",
            "hybrid",
            "two_pass",
        ):
            for sub in ("rollouts/dev", "evaluations/dev"):
                local(folder, name + "/" + sub)
        store.mkdir(exist_ok=True)
        bus.arm = "design"
        bus.round = n
        status.update(
            round=n,
            counts={},
            experience_delta=0,
            action="design",
            lever="none",
            reason="ready",
            confirming=False,
        )
        publish()
        bus.check()

        def panel():
            if state["pending"] and reserve:
                reserved = claim(cfg["campaign"] + "/" + folder.name, global_store, reserve)
                if reserved:
                    return dict(tasks=reserved, confirmation=True)
            start = (n - 1) * cfg["size"] % len(explore)
            return dict(tasks=(explore + explore)[start : start + cfg["size"]], confirmation=False)

        sample = freeze(folder / "panel.json", panel)
        confirm = sample["confirmation"]
        status["confirming"] = confirm
        tasks = sample["tasks"]
        expected = explore[(n-1)*cfg["size"]:n*cfg["size"]]
        if (bounded or attributed) and (tasks != expected or confirm or reserve):
            raise ValueError("Unapproved exploration pair")
        eligible = reserve if confirm else explore
        if confirm:
            claims = read_json(local(global_store, "exposure.json"))
            if any(claims.get(t) != cfg["campaign"] + "/" + folder.name for t in tasks):
                raise ValueError("Lost confirmation reservation")
        if not set(tasks) <= set(eligible) or len(set(tasks)) != len(tasks) or len(tasks) < 2:
            raise ValueError("Unregistered panel")

        def read_lessons():
            family = state["active"]["editor"].get("paradigm", "hybrid")
            if cfg.get("study"): family="fact_locked"
            recent = memory.retrieve(store, family)
            if cfg.get("pilot") and n>1:
                last=memory._read_records(store)[-1:]
                recent=memory.retrieve(store,family,records=last)+recent
            carried = [] if attributed else evidence.retrieve(shared, index, family)
            if watch:
                recent = continuous.recent(shared, index, family)
            return index.check(list({l["hash"]: l for l in recent + carried}.values()))

        if watch:
            bus.samples = (scenes,tasks)
            bus.previews = {}

        def design():
            if attributed and bus.frozen:
                frozen = bus.frozen
                return dict(arms=frozen["arms"], plan=dict(lever=frozen["lever"], source=frozen["receipt"]),
                            lessons=[], parent=digest(state), panel=digest(sample))
            # Another campaign can publish while a proposal is waiting on quota.
            lessons = index.check(freeze(folder / "lessons.json", read_lessons))
            if confirm:
                arms = dict(base=state["active"]["editor"], challenger=state["pending"]["editor"])
                if "comparator" in state["pending"]:
                    arms["incumbent"] = state["pending"]["comparator"]
                plan = dict(
                    lever="confirmation",
                    branch=state["pending"],
                    hypothesis="Independent matched replication",
                )
            elif bounded:
                counts = rd4.opportunity(scenes, tasks)
                arms, plan = rd4.propose(bus, index, state, lessons, counts)
                plan["targetable_inputs"] = counts
            elif cfg.get("pilot"):
                counts=pilot.opportunities(scenes,tasks)
                arms,plan=branches.propose(bus,index,state,lessons,opportunity=counts)
                plan["targetable_inputs"]=counts
            else:
                arms, plan = branches.propose(bus, index, state, lessons)
            if watch and watch["phase"] == "high_portfolio":
                from scripts.research_systems import BUDGETS, switch
                for paradigm in BUDGETS:
                    recipe = switch(arms["base"], "paradigm", paradigm)
                    if recipe not in arms.values():
                        arms[paradigm] = recipe
            if state["previous"]:
                arms["monitor"] = state["previous"]["editor"]
            return dict(arms=arms, plan=plan, lessons=lessons, parent=digest(state), panel=digest(sample))

        snapshot = freeze(folder / "snapshot.json", design)
        if snapshot["parent"] != digest(state) or snapshot["panel"] != digest(sample):
            raise ValueError("Changed matched settings")
        if bounded:
            rd4.validate_snapshot(snapshot, tasks, expected, scenes)
        arms, plan = snapshot["arms"], snapshot["plan"]
        if attributed:
            bus.check_pair(arms, state["active"]["editor"])
        if watch:
            from scripts.research_contracts import check_program
            if not all(check_program(bus,recipe) for recipe in arms.values()):
                raise Pause("no_applicable_program")
        status.update(action="screen", lever=plan["lever"])
        status["temperature"] = None if attributed else [arms[a]["temperature"] for a in ("base", "challenger")]
        status["calls"] = [arms[a]["calls"] for a in ("base", "challenger")]
        publish()
        rows, history, controls = {}, [], {}
        control = sorted(k for k, v in scenes.items() if v["control"])[0]

        def screen(a):
            controls[a] = editor.control_check(scenes[control])
            extra = {"baseline": rows["base"]} if attributed and a == "challenger" else {}
            rows[a] = editor.evaluate_arm(bus, folder, a, arms[a], scenes, tasks, cfg["identity"], progress, **extra)
            if cfg.get("autonomy") and any(r.get("control_regression") for r in rows[a].values()):
                raise Pause("control_regression")
            summary = branches.summarize(watch["sequence"] if watch else n, a, rows[a])
            if attributed:
                review.summarize(summary, rows[a])
            if watch:
                continuous.diagnostics(summary, rows[a])
            if bounded or watch:
                rd4.augment(summary, rows[a])
            summary.update(
                freeze(folder / a / "dispatch.json", bus.dispatch_counts), paradigm=arms[a]["paradigm"]
            )
            summary["changes"] = {
                k: (digest(v)[:12] if k in ("selector", "filter", "program") else v)
                for k, v in arms[a].items()
                if arms["base"][k] != v
            }
            if cfg.get("pilot"):
                if a=="challenger":
                    summary["proposed_change"]=plan["choice"]
                if sum(h["degeneration"] for h in history)+summary["degeneration"]>=2:
                    local(root,"STOP").touch(exist_ok=True)
                    raise Pause("degeneration")
            history.append(summary)

        for a in (("base", "challenger") if attributed else arms):
            screen(a)
        provenance = None
        if cfg.get("autonomy") and not confirm:
            provenance = {t: (scenes[t]["book"], digest(scenes[t]["ai_draft"])) for t in tasks}
        if not confirm and not attributed:
            bus.arm = "design"
            merged = freeze(folder / "composition.json", lambda: branches.compose(bus, index, arms, history))
            if (
                merged
                and branches.direction(
                    arms["base"], {k: v for k, v in merged.items() if v != arms["base"][k]}
                )
                not in state["retired"] + state.get("paused", [])
            ):
                arms["composed"] = merged
                screen("composed")
        if bounded:
            new, action, reason, results = rd4.advance(state, arms, rows, plan, history)
            status["plateau"] = new["plateau"]
            status["shortlist"] = len(new["shortlist"])
        elif attributed and bus.frozen:
            new, action, reason = state, "keep", "challenge_complete"
            results = {"challenger": review.transfer(review.matched(rows, history), tasks, rows["challenger"])}
        elif attributed:
            new, action, reason, results = branches.advance(
                state, arms, rows, plan, history, attributed=True, provenance=provenance
            )
        else:
            view = continuous.selection(rows) if watch else rows
            new, action, reason, results = branches.advance(
                state, arms, view, plan, history, confirm, provenance=provenance
            )
        status.update(action="reflect", reason=reason)
        changes = {
            a: {
                k: (digest(v)[:12] if k in ("selector", "filter", "program") else v)
                for k, v in recipe.items()
                if arms["base"][k] != v
            }
            for a, recipe in arms.items()
        }
        if attributed and bus.frozen:
            record = memory._store_record(store, memory._record(folder, [], []))
        else:
            record = reflect(bus, index, folder, store, history, plan | dict(changes=changes), action, reason)
        status.update(action=action, experience_delta=len(record["lessons"]), confirming=False)
        report = dict(
            round=n,
            controls=controls,
            history=history,
            comparison=results,
            action=action,
            reason=reason,
            confirmation=confirm,
            recipe_digests={a: digest(e) for a, e in arms.items()},
            parent=digest(state),
            memory=digest(record),
            next=new,
            usage=bus.usage(),
            dispatch=bus.dispatch_counts(),
            counts=status["counts"],
            lever=plan["lever"],
            temperature=status["temperature"],
            calls=status["calls"],
            lessons=status["experience_delta"],
        )
        with transaction(folder, "report", {}) as disk:
            if disk:
                raise ValueError("Duplicate round")
            disk.update(report, receipt=digest(report))
        if not attributed:
            evidence.remember(shared, index, record, report)
        publish()
        return new

    n = 1
    initializer = rd4.initial if bounded else pilot.initial if cfg.get("pilot") else branches.initial
    state = initializer(cfg["writers"][0])
    if watch:
        state = watch["initial"]
    try:
        while cfg["rounds"] is None or n <= cfg["rounds"]:
            completed = local(root, f"round-{n:06d}/report.json")
            if completed.exists():
                report = read_json(completed)
                if report.pop("receipt") != digest(report) or report["parent"] != digest(state):
                    raise ValueError("Checkpoint chain changed")
                saved_records = memory._read_records(store)
                if len(saved_records) < n or digest(saved_records[n - 1]) != report["memory"]:
                    raise ValueError("Changed checkpoint experience")
                if not attributed:
                    evidence.remember(shared, index, saved_records[n - 1], report)
                state = report["next"]
                status.update(
                    round=n,
                    counts=report["counts"],
                    action=report["action"],
                    reason=report["reason"],
                    lever=report["lever"],
                    temperature=report["temperature"],
                    calls=report["calls"],
                    experience_delta=report["lessons"],
                )
            else:
                if (
                    any(bus.usage().get(k, 0) >= cap for k, cap in cfg["caps"].items()
                        if not (attributed and bus.frozen and k == "research" and cap == 0))
                    and not (completed.parent / "panel.json").exists()
                ):
                    raise Pause("budget")
                if bounded:
                    bus.check()
                    rd4.preflight(bus, n)
                    if n > 1:
                        rd4.boundary(root, n-1, state)
                elif cfg.get("pilot") and n>1:
                    pilot.boundary(root,n-1)
                state = step(n, state)
                if cfg.get("pilot"):
                    if bounded:
                        rd4.boundary(root, n, state)
                    else:
                        pilot.boundary(root,n)
                    if n<cfg["rounds"]:
                        status["checkpoint"]=n
                        publish()
                        return 0
                if (cfg["rounds"] is None or n < cfg["rounds"]) and not bus.simulator:
                    until = time.time() + cfg["interval"]
                    while time.time() < until:
                        bus.check()
                        time.sleep(min(1, max(0, until - time.time())))
            n += 1
        status["finished"] = True
        publish()
        return 0
    except (Pause, Refused, Pending, providers.ChargeReported, KeyboardInterrupt) as exc:
        reason = (
            str(exc)
            if isinstance(exc, Pause)
            else "quota"
            if isinstance(exc, Refused)
            else "charge"
            if isinstance(exc, providers.ChargeReported)
            else "operator"
            if isinstance(exc, KeyboardInterrupt)
            else "delivery"
        )
        cooldown = (
            0 if bus.simulator else {"quota": 900, "route": 300, "codex": 300, "delivery": 300}.get(reason, 0)
        )
        status.update(action="pause", reason=reason, retry_after=int(time.time() + cooldown))
        publish()
        return 2
    except Exception:
        status.update(action="pause", reason="invalid")
        publish()
        raise


def campaign(adapter, args, dev):
    if not adapter.rewrite_research or dev != adapter.catalog() or not dev:
        raise ValueError("Sealed development only")
    index = Exclusion()
    from scripts import research_data as data
    from scripts.research_access import require_probe

    metadata = data.verify_release()
    quality.profile()
    source = getattr(args, "edit_source", None)
    if args.offline_loop and source:
        raise ValueError("Simulation cannot claim real confirmations")
    tag = getattr(args, "local_ollama_model", None)
    if source:
        scenes, explore, reserve = data.panel(source, explore_only=True) if tag else data.panel(source)
        if args.first_lever == "portfolio":
            # Explicitly stratify the opening screen on baseline opportunity only.
            # Preserve the remainder, and never reorder confirmation by targetability.
            explore.sort(key=lambda t: not editor.revision.request(**cases.project_inputs(scenes[t]))[0])
    elif args.offline_loop:
        scenes, explore, reserve = sim.fixtures(positive_control=getattr(args, "rd_v2", False))
    else:
        scenes, explore, reserve = registry(adapter)
        by_id = {r["book_id"]: r for r in metadata["inventory"] if r["split"] == "benchmark_dev"}
        scenes = {
            k: dict(v, **{axis: by_id.get(v["book"], {}).get(axis, "") for axis in ("genre", "era")})
            for k, v in scenes.items()
        }
    registered = len(reserve)
    # Track A confirmation consumes whole components, including other exports.
    # Preserve the historical registry counts but never reassign spent groups.
    spent = source and (v3.BASE / "track-a/exposed.lock").exists()
    if spent:
        reserve = []
        scenes = {k: row for k, row in scenes.items() if k in explore or row["control"]}
    if tag:
        if not spent or not args.rd_v2 or source != "lamp" or args.free_writer or args.daily_writer_calls is not None:
            raise ValueError("Invalid local-only campaign")
        registered = read_json(v3.BASE/"track-a/confirmation/summary.json")["combined"]["lamp"]["n"]
    cfg = config(args, dev if not args.offline_loop else {t: s["revision"] for t, s in scenes.items()})
    if not args.offline_loop and not source:
        # Favor targetable assignments, retaining the rest for coverage experiments.
        explore.sort(key=lambda t: not editor.revision.request(**cases.project_inputs(scenes[t]))[0])
        if cfg["size"] == 5:
            from scripts.live_matched import panel

            adapter.exploration, adapter.input_options = frozenset(explore), {}
            weak, _, _ = panel(adapter)
            explore = weak + [t for t in explore if t not in weak]
    cycle=getattr(args,"fact_locked_cycle",None)
    if cycle:
        if not tag or not args.rd_v2 or reserve:raise ValueError("Local exploration only")
        if cycle == "bounded":
            explore, cfg["session_started"] = rd4.verify(args.bounded_pilot, scenes, explore)
            cfg["study_lock"] = args.bounded_pilot
        else:
            explore=rd3.panel(scenes,explore)
        if cycle=="pilot":
            explore=pilot.ordered(explore,scenes)
            if args.rounds*args.screen_size>len(explore):
                raise ValueError("Pilot needs disjoint exploration panels")
    if len(explore) < cfg["size"]:
        raise ValueError("Insufficient exploration panel")
    cfg.update(explore=digest(explore), reserve=digest(reserve))
    root = local(adapter.root, "runs/novel_prose/rewrite-research/" + args.campaign_id)
    if getattr(args,"rd_v2",False):
        v3.bind(cfg, registered, tag=tag, cycle=cycle)
        if root.exists():
            raise ValueError("Campaign ID used in historical namespace")
        study_root = rd4.ROOT if cycle == "bounded" else rd3.ROOT
        root = (local(study_root, "campaigns/"+args.campaign_id) if cycle else
                v3.root_for(args.campaign_id,cfg["offline"]))
    if args.resume != root.exists():
        raise ValueError("Use --resume only for an existing campaign")
    if args.resume and (
        not local(root, "loop.json").is_file() or read_json(root / "loop.json")["contract"] != cfg
    ):
        raise ValueError("Campaign binding changed")
    if args.dry_run:
        receipt=dict(config=cfg,available=len(explore),registered=registered,remaining=len(reserve))
        if cfg["version"]==v3.VERSION:
            portfolio=({"base":rd4.initial(cfg["writers"][0])["active"]["editor"]} if cycle == "bounded"
                       else {"base":pilot.initial(cfg["writers"][0])["active"]["editor"]} if cfg.get("pilot")
                       else rd3.screen(branches.initial(cfg["writers"][0])["active"]["editor"],cfg)
                       if cycle else v3.portfolio(cfg))
            receipt["branches"]={k:dict(calls=r["calls"],temperature=r["temperature"],writer=r["writer"])
                                 for k,r in portfolio.items()}
            if cycle:receipt["tasks"]=explore[:cfg["size"]*cfg["rounds"]]
            if cycle == "bounded":
                receipt.update(options=rd4.bounded.METHODS, session_caps=rd4.LIMITS)
            elif cfg.get("pilot"):receipt["options"]=pilot.options(portfolio["base"])
            receipt["output"]=str(root.relative_to(adapter.root))
        print(json.dumps(receipt))
        return 0
    if tag:
        from scripts.research_ollama import verify
        verify(cfg["ollama"])
    elif not args.offline_loop:
        for writer in cfg["writers"]:
            require_probe(writer)
        holds = local(v3.authority(root,cfg), "writer-holds.json")
        if holds.exists() and set(read_json(holds)).intersection(cfg["writers"]):
            raise ValueError("Unavailable writer in allowlist")
        if cfg["version"]==v3.VERSION:
            v3.live_gate(cfg,args.resume)
    probe_isolation()
    root.mkdir(mode=0o700, parents=True, exist_ok=args.resume)
    with local(root, "campaign.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with transaction(root, "loop", {}) as saved:
            if not saved and not args.resume:
                saved.update(contract=cfg, started=cfg.get("session_started", time.time()))
            if saved.get("contract") != cfg:
                raise ValueError("Changed loop contract")
            if cycle == "bounded" and saved["started"] != cfg["session_started"]:
                raise ValueError("Session clock drift")
        if (
            args.resume
            and not (root / "attempts" / "reservations.json").exists()
            and (root / PUBLIC).exists()
            and any(read_json(root / PUBLIC)["usage"].values())
        ):
            raise ValueError("Missing ledger")
        if (root / PUBLIC).is_file() and read_json(root / PUBLIC).get("retry_after", 0) > time.time():
            raise ValueError("Research backoff is active")
        fake = sim.Simulation(root, positive_control=cfg["version"] == v3.VERSION) if args.offline_loop else None
        bus = Transport(root, cfg, saved["started"] + cfg["wall"], fake)
        if fake:
            fake.bus = bus

        def stop(*_):
            bus.stopping = True

        def deadline(*_):
            raise Pause("wall")

        old = signal.signal(signal.SIGTERM, stop)
        previous = signal.signal(signal.SIGALRM, deadline)
        try:
            if bus.deadline > time.time():
                signal.setitimer(signal.ITIMER_REAL, max(0.01, bus.deadline - time.time()))
            result = run(bus, index, scenes, explore, reserve, saved["started"])
            print(json.dumps(read_json(root / PUBLIC), sort_keys=True))
            return result
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous)
            signal.signal(signal.SIGTERM, old)
