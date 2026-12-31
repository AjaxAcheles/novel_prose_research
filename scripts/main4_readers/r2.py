"""One bounded R2 study. The same single-dispatch ledger runs live, replay and synthetic tests."""

from __future__ import annotations

import argparse
import importlib.util
import os
import signal
import subprocess
import sys
import time
from collections import Counter
from functools import lru_cache
from pathlib import Path

from scripts.datasets.local_research.view import private, token
from scripts.main4.common import ROOT, encode, require
from scripts.main4_e2a import route
from scripts.main4_e2a.common import strict, write
from scripts.main4_readers import panel_v2, reading_v2, screen_v2
from scripts.main4_w1 import wire
from scripts.research_cases import digest
from scripts.research_ledger import Ledger, Pending
from scripts.research_split import sha as filehash

AREA = panel_v2.AREA
LIVE = AREA / "live"
RR = ROOT / "runs/rewrite-research"
REPORT = RR / "main4-r2-01"
HELPER = AREA.parent / "main4-c1-live-01/c1.py"
HELPER_PIN = "3632d29eebd3bf879e85e9fa1784c72a1c2e514e2e5d03a0db6e77753d10136f"
CAPS = {"judge": 40, "repair": 0, "writer": 0, "research": 0}
MODEL = "codex_cli/gpt-6.2-sol"
WALL = 2400


def save(path, data):
    write(path.name, {"content": data, "receipt": digest(data)}, base=path.parent)


def load(path):
    require(
        path.resolve() == path
        and path.stat().st_uid == os.getuid()
        and not path.stat().st_mode & 0o077,
        "Insecure record",
    )
    return strict(path.read_bytes())


def unpack(path):
    obj = load(path)
    require(obj["receipt"] == digest(obj["content"]), "Receipt drift")
    return obj["content"]


@lru_cache(maxsize=1)
def transport():
    # Only the previously verified private session, proof and blocking review helpers.
    require(HELPER.resolve() == HELPER and filehash(HELPER) == HELPER_PIN, "Adapter drift")
    spec = importlib.util.spec_from_file_location("isolated_transport", HELPER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def environment():
    require(
        os.environ.get("HARNESS2_NO_DOTENV") == "1"
        and sys.dont_write_bytecode
        and __debug__
        and Path.cwd() == ROOT,
        "Research environment",
    )
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    require(
        not subprocess.check_output(
            ["git", "diff", "--name-only", "HEAD", "--", "scripts", "sandbox", "harness2"]
        ),
        "Source drift",
    )
    require(
        filehash(HELPER) == HELPER_PIN and (panel_v2.HISTORY / "STOP").is_file(),
        "Recheck prior isolation",
    )
    sig = wire.signature()
    require(
        sig["command_digest"] == "4988b6db1ffad18e82a3d6020c33012ee1d737706c09f1f60d8ac687e1c68044"
        and sig["binary_sha256"]
        == "046cfe6da4cb02263537141873d63f8a7b457062aabc4a47d99a08c37ccec51b"
        and sig["automatic_retries"] == 0
        and not sig["start_options"]["allowProviderModelFallback"]
        and sig["model_turns_per_job"] == 1
        and route.MODEL == "gpt-6.2-sol"
        and route.EFFORT == "medium",
        "Route",
    )
    return dict(
        commit=head,
        route=token(sig),
        adapter=HELPER_PIN,
        registration=filehash(REPORT / "REGISTER.md"),
    )


def capacity(packets):
    meta = strict((Path.home() / ".codex/models_cache.json").read_bytes())
    m = [x for x in meta["models"] if x["slug"] == route.MODEL]
    require(
        meta["client_version"] == route.VERSION
        and len(m) == 1
        and any(t["effort"] == route.EFFORT for t in m[0]["supported_reasoning_levels"]),
        "Route metadata",
    )
    usable = m[0]["context_window"] * m[0]["effective_context_window_percent"] // 100
    largest = max(
        wire.size(dict(id=16, method="turn/start", params=wire.user_turn("x" * 36, p)))
        for p in packets
    )
    require(largest + 6400 + 2 * wire.OVERHEAD < wire.WINDOW <= usable, "Capacity")
    return dict(usable_context=usable, max_request_bytes=largest, answer_bytes=6400)


def contract(host, *, fixture):
    return dict(
        study="R2",
        binding=token(host),
        fixture=fixture,
        wall=WALL,
        caps=CAPS,
        model=MODEL,
        effort="medium",
        role="literary",
        retries=0,
        promotion=False,
        reader=reading_v2.VERSION,
    )


def freeze():
    private(AREA.parent)
    require(not os.path.lexists(AREA), "Study already exists")
    host, packets, cohort, stats = panel_v2.build()
    host.update(environment=environment(), capacity=capacity(packets))
    binding = token(host)
    require(
        screen_v2.reconcile(host, packets, [], binding)["decision"] == "incomplete", "Empty screen"
    )
    AREA.mkdir(mode=0o700)
    for i, p in enumerate(packets, 1):
        write(f"packets/{i:02d}/input.json", encode(p), base=AREA)
    save(AREA / "host.json", host)
    save(AREA / "cohort.json", cohort)
    save(AREA / "summary.json", stats | dict(binding=binding))
    save(AREA / "grant.json", contract(host, fixture=False))
    return binding


def preflight(binding, *, regenerate=False):
    private(AREA)
    h = unpack(AREA / "host.json")
    require(
        token(h) == binding
        and h["environment"] == environment()
        and h["prior"] == panel_v2.R1
        and h["cap"] == 40
        and h["dyads"] == 10
        and h["short_dyads"] == 9
        and h["long_dyads"] == 1
        and h["model"] == route.MODEL
        and h["effort"] == route.EFFORT
        and h["wall_seconds"] == WALL
        and not h["repairs"]
        and h["roles"] == dict(literary=40, writer=0, research=0, fidelity=0, repair=0),
        "Frozen plan",
    )
    packets = []
    for i, req in enumerate(h["requests"], 1):
        path = AREA / f"packets/{i:02d}/input.json"
        require(filehash(path) == req, "Packet drift")
        packets.append(load(path))
    cohort = unpack(AREA / "cohort.json")
    require(
        token(cohort) == h["cohort"]
        and len(cohort) == 20
        and h["capacity"] == capacity(packets)
        and unpack(AREA / "grant.json") == contract(h, fixture=False),
        "Grant drift",
    )
    require(
        max(benchmark_count(cohort, k) for k in screen_v2.SHORTCUTS) == h["reference"],
        "Shortcut drift",
    )
    require(
        Counter((c["yes"], c["first"]) for c in h["keys"])
        == Counter({(y, o): 5 for y in (True, False) for o in (0, 1)}),
        "Imbalance",
    )
    screen_v2.validate(h, packets, binding)
    if regenerate:
        a, b, c, d = panel_v2.build()
        require(
            a | {"environment": h["environment"], "capacity": h["capacity"]} == h
            and b == packets
            and c == cohort
            and d | {"binding": binding} == unpack(AREA / "summary.json"),
            "Reproduction failed",
        )
    return h, packets


def benchmark_count(rows, k):
    return sum(r["scores"][k] == (1 if r["yes"] else -1) for r in rows)


def slot(config, n, packet):
    require(1 <= n <= 40 and config["caps"] == CAPS, "R2 budget")
    task = digest([config["binding"], n, token(packet)])
    settings = {"effort": "medium", "instrument": reading_v2.VERSION}
    request = [digest(config), task, "R2", MODEL, settings, digest(packet), 0, "judge"]
    return task, settings, digest([request, "base"]), digest(["base", task, "R2", 0, "judge"])


def proof(log, p, raw):
    transport().proof(log, p, raw)
    s, d, t = log["session"], log["delivery"], log["timeline"]
    require(
        s["effective"]["web_search"] == "disabled"
        and s["effective"]["model_reasoning_effort"] == "medium"
        and s["effective"]["model_provider"] == "openai"
        and s["effective"]["approval_policy"] == "never"
        and s["version"] == route.VERSION
        and s["catalog_medium"]
        and s["quota_available"]
        and all(s["quota_available"].values())
        and not s["environments"]
        and s["disabled"] == list(route.DISABLE)
        and s["isolated_dynamic_only"]
        and d["kinds"]["agentMessage"] == d["kinds"]["userMessage"] == 1
        and set(d["kinds"]) <= {"agentMessage", "userMessage", "reasoning"}
        and d["events"]["turn/started"] == d["events"]["turn/completed"] == 1
        and t["phase"] == "closing",
        "Session integrity",
    )
    return s["thread_hash"], d["turn_hash"]


def checkpoint(inventory, assessment):
    return dict(count=2, inventory=digest(inventory), score=digest(assessment))


def replay(root, h, packets, config, *, terminal=False):
    """From fsynced physical reservations, verify each turn and then grade the contiguous prefix."""
    private(root)
    require(config == contract(h, fixture=config["fixture"]), "Plan mismatch")
    start = unpack(root / "start.json")
    require(
        start["config"] == config and start["deadline"] == start["utc"] + WALL, "Clock mismatch"
    )
    base = root / "attempts"
    book = base / "reservations.json"
    ledger = load(book) if book.is_file() else None
    attempts = ledger["attempts"] if ledger else {}
    if ledger:
        require(
            ledger["config"] == dict(campaign=digest(config), caps=CAPS, per_arm=CAPS)
            and not ledger.get("unsent")
            and len(attempts) == len(ledger["slots"]) <= 40,
            "Ledger mismatch",
        )
    verified = {k for k, a in attempts.items() if a["status"] == "verified"}
    require(
        verified == {p.stem for p in base.glob("?" * 64 + ".json")}, "Lost or spurious delivery"
    )
    answers = []
    inventory = []
    threads = set()
    turns = set()
    last = start["utc"]
    for n, (key, a) in enumerate(attempts.items(), 1):
        p = packets[n - 1]
        _, _, expected, sl = slot(config, n, p)
        require(
            key == expected
            and a["resource"] == "judge"
            and ledger["slots"][sl] == dict(key=key, logical=key, arm="base", resource="judge"),
            "Slot mismatch",
        )
        handle = root / f"call-{n:02d}.json"
        if key not in verified:
            require(
                terminal and n == len(attempts) and a["status"] == "pending", "Unresolved delivery"
            )
            if handle.exists():
                last_log = unpack(handle)
                require(
                    last_log["ordinal"] == n
                    and last_log["key"] == key
                    and last_log["request"] == token(p),
                    "Uncertain receipt",
                )
            break
        rec = load(base / (key + ".json"))
        log = unpack(handle)
        raw = rec["response"]
        require(
            a["audit"] == digest(rec)
            and rec["key"] == key
            and rec["checksum"] == digest(raw) == log["answer"]
            and log["ordinal"] == n
            and log["key"] == key
            and log["request"] == token(p)
            and log["status"] == "returned"
            and last <= log["began"] <= log["ended"] <= start["deadline"],
            "Receipt mismatch",
        )
        last = log["ended"]
        session, turn = (str(n), str(n)) if config["fixture"] else proof(log, p, raw)
        require(session not in threads and turn not in turns, "Reused delivery")
        threads.add(session)
        turns.add(turn)
        answers.append(dict(request=log["request"], session=session, response=raw))
        inventory.append(
            dict(
                ordinal=n,
                record=digest(rec),
                log=digest(log),
                thread=session,
                turn=turn,
                seconds=round(last - log["began"], 4),
                usage=(log.get("delivery", {}).get("usage") or {}).get("usage"),
            )
        )
    require(len(verified) <= len(list(root.glob("call-*.json"))) <= len(attempts), "Receipt count")
    assessment = screen_v2.reconcile(h, packets, answers, config["binding"])
    if len(attempts) > 2:
        gate = unpack(root / "first-pair.json")
        decision = unpack(root / "review.json")
        initial = screen_v2.reconcile(h, packets, answers[:2], config["binding"])
        require(
            not initial["stop"]
            and gate == checkpoint(inventory[:2], initial)
            and decision["proceed"] is True
            and decision["binding"] == digest(gate)
            and unpack(root / "call-02.json")["ended"]
            <= decision["at"]
            <= unpack(root / "call-03.json")["began"],
            "Unverified first pair",
        )
    return dict(
        charged=len(attempts),
        verified=len(verified),
        pending=len(attempts) - len(verified),
        inventory=inventory,
        assessment=assessment,
    )


class Stop(RuntimeError):
    pass


def emit(obj):
    print(encode(obj), flush=True)


def execute(
    root, h, packets, *, fixture=None, review=None, clock=time.time, monotonic=time.monotonic
):
    """Single-use only. Fixture callbacks cannot acquire a live session."""
    private(root.parent)
    simulated = fixture is not None
    cfg = contract(h, fixture=simulated)
    screen_v2.validate(h, packets, cfg["binding"])
    if not simulated:
        require(
            root == LIVE
            and review is None
            and clock is time.time
            and monotonic is time.monotonic
            and sys.stdin.isatty()
            and sys.stdout.isatty()
            and (h, packets) == preflight(cfg["binding"], regenerate=True),
            "Live scope",
        )
        review = transport().review
    else:
        require(root != LIVE and callable(review) and callable(fixture), "Offline rehearsal only")

    def operator():
        roots = (root, root.parent) if simulated else (root, AREA, AREA.parent, RR, REPORT)
        return any(os.path.lexists(d / "STOP") for d in roots)

    require(not os.path.lexists(root) and not operator(), "Closed or already started")
    root.mkdir(mode=0o700)
    t0 = monotonic()
    start = clock()
    limit = t0 + WALL - 12

    def stopped():
        return operator() or monotonic() >= limit or clock() >= start + WALL - 12

    def ready():
        if operator():
            raise Stop("operator")
        if stopped() or monotonic() < t0 or clock() < start:
            raise Stop("wall")

    why = "interrupted"
    spent = 0
    try:
        save(root / "start.json", dict(config=cfg, utc=start, monotonic=t0, deadline=start + WALL))
        ledger = Ledger(root / "attempts", digest(cfg), CAPS, CAPS)
        old = replay(root, h, packets, cfg)
        for n, p in enumerate(packets, 1):
            ready()
            require(
                old["verified"] == old["charged"] == n - 1 and not old["assessment"]["stop"],
                "Prior health",
            )
            require(
                token(p) == h["requests"][n - 1] and token(h) == cfg["binding"], "Projection drift"
            )
            if not simulated:
                require(
                    h["environment"] == environment()
                    and filehash(AREA / f"packets/{n:02d}/input.json") == token(p)
                    and unpack(AREA / "grant.json") == cfg
                    and unpack(AREA / "host.json") == h,
                    "Frozen path drift",
                )
            if n > 2:
                require(unpack(root / "review.json")["proceed"] is True, "Checkpoint")
            task, settings, key, sl = slot(cfg, n, p)
            handle = root / f"call-{n:02d}.json"

            def send():
                # The shared ledger has already committed and synced the pending reservation.
                nonlocal spent
                spent = n
                book = load(ledger.root / "reservations.json")
                require(
                    len(book["attempts"]) == n
                    and list(book["attempts"])[-1] == key
                    and book["attempts"][key] == dict(resource="judge", status="pending")
                    and book["slots"][sl]
                    == dict(key=key, logical=key, arm="base", resource="judge")
                    and all(
                        a["status"] == "verified" for k, a in book["attempts"].items() if k != key
                    )
                    and not handle.exists(),
                    "Precharge mismatch",
                )
                log = dict(ordinal=n, key=key, request=token(p), began=clock())
                try:
                    ready()
                    if simulated:
                        raw = fixture(n, p)
                    else:
                        raw = transport().isolated(p, limit, stopped, log)
                        proof(log, p, raw)
                    if not isinstance(raw, str) or not raw.strip():
                        raise Pending("Empty delivery")
                    log.update(status="returned", answer=digest(raw))
                    return raw
                except BaseException as exc:
                    log.update(status="unsettled", exception=type(exc).__name__)
                    raise
                finally:
                    log["ended"] = clock()
                    save(handle, log)

            ledger.call(
                "base",
                task,
                "R2",
                MODEL,
                settings,
                p,
                0,
                "judge",
                send,
                lambda raw: digest(raw) == unpack(handle)["answer"],
            )
            now = replay(root, h, packets, cfg)
            require(
                now["charged"] == now["verified"] == n
                and now["inventory"][:-1] == old["inventory"],
                "Accounting",
            )
            current = now["assessment"]
            previous = old["assessment"]
            require(
                previous["diagnostics"] == current["diagnostics"][: len(previous["diagnostics"])]
                and all(current["failed_at"][k] == v for k, v in previous["failed_at"].items()),
                "Score drift",
            )
            old = now
            if current["first_failure"] and not previous["first_failure"]:
                save(
                    root / "qualification-failed.json",
                    dict(attempt=n, reasons=current["failed_at"], assessment=digest(current)),
                )
            if not simulated:
                emit(
                    dict(
                        attempt=n,
                        pairs=n // 2,
                        invalid=current["counts"]["invalid"],
                        loops=current["counts"]["loops"],
                        failures=current["failed_at"],
                        stop=current["stop"],
                        time_left=int(limit - monotonic()),
                    )
                )
            if current["stop"]:
                why = current["stop"]
                break
            ready()
            if n == 2:
                snap = checkpoint(now["inventory"], current)
                save(root / "first-pair.json", snap)
                ok = review("R2-first", digest(snap), stopped, limit) is True
                save(root / "review.json", dict(proceed=ok, binding=digest(snap), at=clock()))
                ready()
                if not ok:
                    raise Stop("declined")
                require(replay(root, h, packets, cfg) == now, "Smoke drift")
        else:
            why = "diagnostic_complete"
    except BaseException as exc:
        if isinstance(exc, Stop):
            why = str(exc)
        elif isinstance(exc, KeyboardInterrupt) or operator():
            why = "operator"
        elif stopped():
            why = "wall"
        elif isinstance(exc, wire.r.Failure):
            why = (
                str(exc)
                if str(exc)
                in ("quota", "timeout", "retry_signal", "tool_or_extra_item", "unresolved_notice")
                else "delivery"
            )
        elif isinstance(exc, (OSError, Pending, TimeoutError)):
            why = "delivery"
        else:
            why = "integrity"
        if not simulated:
            emit(dict(halt=why, kind=type(exc).__name__))
    finally:
        if not (root / "STOP").exists():
            write("STOP", dict(reason=why, at=clock()), base=root)
        try:
            final = replay(root, h, packets, cfg, terminal=True)
            require(final["charged"] >= spent, "Lost reservation")
            spent = final["charged"]
            save(root / "results.json", final)
            decision = final["assessment"]["decision"] if why == "diagnostic_complete" else "hold"
            status = dict(
                verified=final["verified"],
                pending=final["pending"],
                result=digest(final),
                decision=decision,
            )
        except Exception:
            why = "accounting"
            status = dict(verified=None, pending=None, result=None, decision="hold")
            if (root / "attempts/reservations.json").is_file():
                spent = max(spent, len(load(root / "attempts/reservations.json")["attempts"]))
        end = clock()
        summary = dict(
            binding=cfg["binding"],
            reason=why,
            charged=spent,
            unused_closed=40 - spent,
            remaining=0,
            elapsed=round(monotonic() - t0, 4),
            ended=end,
            fixture=simulated,
            promotion=False,
            **status,
        )
        save(root / "closeout.json", summary)
    return summary


def inspect_first(binding):
    h, packets = preflight(binding)
    r = replay(LIVE, h, packets, contract(h, fixture=False))
    a = r["assessment"]
    require(
        r["charged"] == r["verified"] == 2
        and not r["pending"]
        and not a["stop"]
        and not (LIVE / "STOP").exists()
        and not (LIVE / "review.json").exists()
        and unpack(LIVE / "first-pair.json") == checkpoint(r["inventory"], a),
        "Checkpoint mismatch",
    )
    return dict(
        verified=2,
        distinct_threads=True,
        pending=0,
        model=MODEL,
        effort="medium",
        reversed=True,
        measurement=a["diagnostics"][0],
        sessions=[
            {
                k: s[k]
                for k in (
                    "display",
                    "problem",
                    "confidence",
                    "severity",
                    "loop",
                    "evidence_count",
                    "quote_fraction",
                )
            }
            for s in a["sessions"]
        ],
        usage=[x["usage"] for x in r["inventory"]],
        elapsed=time.time() - unpack(LIVE / "start.json")["utc"],
    )


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["freeze", "verify", "live", "inspect"])
    cli.add_argument("binding", nargs="?")
    args = cli.parse_args()
    if args.action == "freeze":
        require(args.binding is None, "Fresh freeze only")
        emit(dict(binding=freeze(), live_attempts=0))
    elif args.action == "inspect":
        emit(inspect_first(args.binding))
    elif args.action == "verify":
        host, ps = preflight(args.binding, regenerate=True)
        emit(
            dict(packets=len(ps), baseline=host["reference"], capacity=host["capacity"], attempts=0)
        )
    else:
        require(args.binding and not os.path.lexists(LIVE), "One-shot run")
        signal.signal(signal.SIGTERM, signal.default_int_handler)
        signal.signal(signal.SIGHUP, signal.default_int_handler)
        emit(execute(LIVE, *preflight(args.binding)))
