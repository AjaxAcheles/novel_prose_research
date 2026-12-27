"""Exact E2a launch and supervision. A fresh approval never changes an existing STOP."""

import argparse
import select
import sys

from scripts.main4_e2a import book, route, transport
from scripts.main4_e2a.common import (
    HERE,
    Registry,
    digest,
    encode,
    exclusive,
    historical,
    j,
    local,
    read,
    require,
    stamp,
    strict,
    write,
)


def seal(reg):
    historical()
    require(
        not (HERE / "STOP").exists()
        and not (HERE / "state/contract.id").exists()
        and not (HERE / "state/log").exists(),
        "Do not reseal a started or closed study",
    )
    lock = route.route_signature()
    cap = route.fit(reg)
    with route.startup(connected=True) as session:
        _, verified = route.begin(session)
        require("turn/started" not in session.methods, "Unexpected preflight turn")
    write("state/capacity.json", cap)
    write(
        "state/preflight.json",
        {
            "at": stamp(),
            "session": verified,
            "turns": 0,
            "role_prompt": False,
            "model_submissions": 0,
        },
    )
    contract = book.contract(reg, lock)
    write("state/contract.json", contract)
    write("state/contract.id", digest(contract) + "\n")
    require(book.verified(reg) == contract, "Freeze failed")
    return digest(contract)


def load(reg):
    policy = book.verified(reg)
    return book.Journal(HERE, reg, policy).load()


def summary(log):
    return {
        "spent": log.n,
        "settled": len(log.receipts),
        "reviewed": len(log.reviews),
        "phase": log.phase,
        "reason": log.termination,
        "head": log.head,
        "settings": len(log.units),
    }


def check_markers(log):
    require(log.root == HERE, "Wrong root")
    folder = local(HERE, "state/issued")
    expected = {
        f"{event['payload']['position']:02}.json": event["id"]
        for event in log.events
        if event["kind"] == "launch"
    }
    actual = (
        {f.name: read("state/issued/" + f.name)["launch"] for f in folder.iterdir()}
        if folder.exists()
        else {}
    )
    require(actual == expected, "Incomplete or excess issued attempts")


def run_one(log, token):
    require(
        log.root == HERE and log.phase == "reserved" and log.head == token and not log.stopped(),
        "Not an available ticket",
    )
    check_markers(log)
    receipt = log.launch(token)
    write(f"state/issued/{log.n:02}.json", {"position": log.n, "launch": receipt})
    proof = transport.send_once(log, receipt)
    log.receipt(proof)
    if log.phase == "terminal":
        log.close()


def present(log):
    x = log.receipts[log.n]["payload"]
    out = x["proof"]
    print(encode(summary(log)), flush=True)
    if out.get("delivery"):
        raw = out["delivery"]["raw"]
        packet = log.reg.fetch(log.n)
        print("FORM", log.n, "BIND", j.token(packet, raw), flush=True)
        print("RESPONSE", encode(raw), flush=True)
        # No hidden source direction, prior score or role identifier in the review queue.
        print(
            "CHECK",
            encode(
                {
                    k: v
                    for k, v in x["validation"].items()
                    if k in ("ok", "error", "spans", "overlap")
                }
            ),
            flush=True,
        )
    else:
        print("STOP", out["status"], flush=True)


def check_input(log):
    print("AWAIT LOCAL AI ADJUDICATION", log.n, flush=True)
    while True:
        if log.stopped():
            return None
        if select.select([sys.stdin], [], [], 3)[0]:
            break
    line = sys.stdin.readline(4096)
    if not line or line.strip() == "STOP":
        return None
    require(len(line) < 4000 and line.endswith("\n"), "Bad review envelope")
    return strict(line)


def supervise(reg, entry):
    require(sys.stdin.isatty(), "Interactive adjudication only")
    with exclusive():
        log = load(reg)
        require(
            log.phase in ("reserved", "review") and log.head == entry and not log.stopped(),
            "Not a fresh boundary",
        )
        while True:
            if log.phase == "reserved":
                run_one(log, log.head)
            log = load(reg)
            check_markers(log)
            present(log)
            if log.phase == "closed":
                break
            require(log.phase == "review", "No automatic advance")
            review = check_input(log)
            if review is None:
                log.close("operator_stop")
                break
            try:
                log.decide(review)
            except (ValueError, KeyError, TypeError):
                # Invalid supervisor input cannot consume a new role. Preserve the
                # original answer for resumption at the exact same review gate.
                print("INVALID LOCAL REVIEW · NO DISPATCH", flush=True)
                log = load(reg)
                continue
            log = load(reg)
            if log.phase == "terminal":
                log.close()
                break
            if log.stopped():
                log.close("operator_stop")
                break
            # The end-to-end smoke must be reconstructed and explicitly released.
            if log.n % 4 == 0:
                print("SETTING SETTLED", log.n // 4, encode(log.units[-1]), flush=True)
                print("AWAIT NEXT", log.head, flush=True)
                if sys.stdin.readline(256).strip() != "NEXT " + log.head or log.stopped():
                    log.close("operator_stop")
                    break
            require(log.phase == "ready", "Interlock failure")
            log.reserve()
        print("CLOSED", encode(summary(log)), flush=True)


def operate():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action",
        choices=("preflight", "reserve", "supervise", "status", "outer-denial", "abandon", "stop"),
    )
    parser.add_argument("--head")
    args = parser.parse_args()
    reg = Registry()
    if args.action == "supervise":
        supervise(reg, args.head)
        return
    with exclusive():
        if args.action == "preflight":
            print("Sealed", seal(reg))
            return
        log = load(reg)
        if args.action != "status":
            require(args.head == log.head, "Stale operator request")
        if args.action == "reserve":
            check_markers(log)
            log.reserve()
        elif args.action == "outer-denial":
            require(log.phase == "reserved", "No pending approval")
            log.failed("denied_before_process")
        elif args.action == "abandon":
            require(log.phase in ("reserved", "launched"), "No interrupted run")
            if log.phase == "launched":
                now = stamp()
                log.receipt(
                    {
                        "status": "interrupted_unknown_delivery",
                        "time": now,
                        "end": now,
                        "wall": 0,
                        "rpc_submissions": 0,
                        "unknown_submission": True,
                    }
                )
                log.close()
            else:
                log.failed("abandoned_reservation")
        elif args.action == "stop":
            log.close("operator_stop")
        print(encode(summary(log)))


if __name__ == "__main__":
    operate()
