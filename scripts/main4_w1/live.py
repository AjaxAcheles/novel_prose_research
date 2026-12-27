"""One bounded W1.1 campaign. Approval never grants a second use of a position."""

import argparse
import re
import select
import sys
import time

from scripts.main4_e2a.common import exclusive, stamp
from scripts.main4_w1 import journal, scope, wire
from scripts.main4_w1 import registry as g


def seal(reg):
    g.require(
        not (g.RUN / "STOP").exists()
        and not (g.RUN.parent / "STOP").exists()
        and not (g.RUN / "state/grant.id").exists()
        and not list((g.RUN / "receipts").iterdir()),
        "Existing campaign",
    )
    for pos in (1, 8):
        journal.check_test(reg, g.read(f"checks/isolated-fixture-{pos}.json"), pos)
    tests = g.local(g.RUN, "checks/preflight-tests.log").read_text()
    g.require(
        "OK" in tests and "FAILED" not in tests and "skipped=" not in tests, "No verified rehearsal"
    )
    scope.reference(reg)
    sig = wire.signature()
    capacity = wire.capacity(reg)
    t = wire.Timeline()
    with wire.live_client(t, lambda: (g.RUN / "STOP").exists()) as cli:
        session = wire.barrier(cli, online=True)
        journal.validate_session(session)
        g.require(cli.turn_requests == 0 and t.verified, "No verified barrier")
    g.store(
        "state/preflight.json",
        {"at": stamp(), "session": session, "events": t.state(), "writer_calls": 0},
    )
    g.store("state/capacity.json", capacity)
    cfg = journal.contract(reg, sig)
    g.store("state/grant.json", cfg)
    g.store("state/grant.id", g.digest(cfg) + "\n")
    g.require(journal.verified(reg) == cfg, "Invalid freeze")
    return g.digest(cfg)


def send(log, issue):
    n = log.count
    reg = log.reg
    g.require(
        log.phase == "issued"
        and log.root == g.RUN
        and log.head == issue == journal.load(reg).head
        and not log.stopped(),
        "No unspent issue",
    )
    g.store(f"state/use/{n:02}.json", {"issue": issue, "at": stamp()})
    t = wire.Timeline()
    proof = {"started": stamp(), "submitted": 0}
    started = time.monotonic()
    client = None
    try:
        g.require(wire.signature() == log.cfg["route"], "Runtime drift")
        with wire.live_client(t, log.stopped, grant=(n, issue)) as client:
            ctx = wire.barrier(client, online=True)
            proof["session"] = ctx
            journal.validate_session(ctx)
            g.require(
                ctx["thread_hash"] not in log.used
                and not log.stopped()
                and ctx["thread_hash"] != g.read("state/preflight.json")["session"]["thread_hash"],
                "Prior session or stopped",
            )
            p = reg.fetch(n)
            g.require(
                g.digest(p) == log.cfg["bindings"][n - 1]["packet"]
                and log.head == journal.load(reg).head,
                "Payload changed",
            )
            delivery = wire.transact(client, p, proof)
            proof.update(delivery=delivery, status="received")
    except wire.r.Failure as ex:
        proof["status"] = (
            str(ex) if re.fullmatch("[A-Za-z0-9_/-]{1,110}", str(ex)) else "client_failure"
        )
    except (KeyboardInterrupt, SystemExit):
        proof["status"] = "operator_stop"
    except Exception as ex:
        proof["status"] = "rejected_" + type(ex).__name__
        proof["exception_digest"] = g.sha(str(ex))
    proof["submitted"] = client.turn_requests if client is not None else 0
    proof.update(finished=stamp(), elapsed=time.monotonic() - started, timeline=t.state())
    return proof


def summary(log):
    return {
        "charged": log.count,
        "settled": len(log.results),
        "reviewed": len(log.reviews),
        "phase": log.phase,
        "reason": log.reason,
        "head": log.head,
    }


def display(log):
    n = log.count
    print(g.encode(summary(log)), flush=True)
    if n not in log.results:
        return
    x = log.results[n]["content"]
    p = x["proof"]
    print(
        "TRACE",
        p["status"],
        p.get("timeline", {}).get("phase"),
        [(r.get("decision"), r.get("hints")) for r in p.get("timeline", {}).get("notices", [])],
        flush=True,
    )
    if "delivery" not in p:
        return
    raw = p["delivery"]["raw"]
    print("UNTRUSTED WRITER DATA", g.encode(raw), flush=True)
    if x["validation"]["ok"]:
        v = x["validation"]
        w = log.reg.works[g.ORDER[n - 1][0]]
        idx = v["position"]
        print("BIND", v["proposal"], flush=True)
        if idx is not None:
            print("SOURCE WINDOW", g.encode(w.paragraphs[max(0, idx - 2) : idx + 1]), flush=True)
        print("DUTIES", g.encode(w.intent["commitments"]), flush=True)


def confirm(log):
    if log.count % 2 == 0:
        keys = (log.count - 1, log.count)
        g.require(
            all(
                log.reviews[i]["content"]["decision"]["status"] in ("identity", "review_pass")
                for i in keys
            )
            and len({log.results[i]["content"]["proof"]["session"]["thread_hash"] for i in keys})
            == 2,
            "Pair integrity",
        )
        print("PAIR COMPLETE", log.count // 2, flush=True)
    print("AWAIT NEXT", log.head, flush=True)
    return sys.stdin.readline(240).strip() == "NEXT " + log.head and not log.stopped()


def supervise(reg, key):
    g.require(sys.stdin.isatty(), "Reviewed console only")
    with exclusive(g.RUN):
        log = journal.load(reg)
        g.require(
            log.phase in ("reserved", "review") and key == log.head and not log.stopped(),
            "Unavailable position",
        )
        while True:
            if log.phase == "reserved":
                issue = log.issue(log.head)
                proof = send(log, issue)
                log.settle(proof)
                if log.phase == "terminal":
                    log.close()
            log = journal.load(reg)
            display(log)
            if log.phase == "closed":
                break
            g.require(log.phase == "review", "No unsupervised release")
            print("AWAIT LOCAL SOURCE REVIEW", log.count, flush=True)
            while not log.stopped() and not select.select([sys.stdin], [], [], 3)[0]:
                pass
            line = sys.stdin.readline(4096) if not log.stopped() else ""
            if not line or line.strip() == "STOP":
                log.close("operator_stop")
                break
            try:
                g.require(len(line) < 4000 and line.endswith("\n"), "Review record invalid")
                log.adjudicate(g.strict(line))
            except (ValueError, KeyError, TypeError) as exc:
                print("REVIEW REJECTED · NO NEW ATTEMPT", type(exc).__name__, flush=True)
                log = journal.load(reg)
                continue
            log = journal.load(reg)
            if log.phase == "terminal":
                log.close()
                break
            if log.stopped() or not confirm(log):
                log.close("operator_stop")
                break
            g.require(journal.load(reg).head == log.head, "Concurrent mutation")
            log.reserve()
        print("STOP", g.encode(summary(log)), flush=True)


def operate():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action", choices=("preflight", "reserve", "supervise", "deny", "stop", "abandon", "status")
    )
    parser.add_argument("--head")
    args = parser.parse_args()
    reg = g.Registry()
    if args.action == "supervise":
        supervise(reg, args.head)
        return
    with exclusive(g.RUN):
        if args.action == "preflight":
            print("LOCK", seal(reg))
            return
        log = journal.load(reg)
        if args.action != "status":
            g.require(log.head == args.head, "Stale request")
        if args.action == "reserve":
            log.reserve()
        elif args.action == "deny":
            g.require(log.phase == "reserved", "No outer authorization outstanding")
            log.abandon("outer_denial")
        elif args.action == "abandon":
            g.require(log.phase in ("issued", "reserved"), "Settled position")
            log.abandon("submission_unknown" if log.phase == "issued" else "abandoned")
        elif args.action == "stop":
            log.close("operator_stop")
        print(g.encode(summary(log)))


if __name__ == "__main__":
    operate()
