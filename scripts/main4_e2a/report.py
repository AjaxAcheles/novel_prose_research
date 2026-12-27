"""Read-only endpoint reconstruction for the closed E2a study. No transport, no vote imputation."""

import csv
import io
import json
from datetime import datetime

from scripts.main4_e2a import book, measure
from scripts.main4_e2a.common import (
    CAP,
    HERE,
    MANIFEST,
    ORDER,
    ROOT,
    Registry,
    digest,
    local,
    read,
    require,
    sha,
    write,
)
from scripts.main4_redesign import grant

CONTRACT = "cfd56224b8f4424a7f7874b73f77800aba335c70849116bcb4765fdff0f77485"
TERMINAL = "faba0145e2056952015290b7854f143d3dd94019ced27a883176f26d90646d9b"


def artifact(name, obj, verify):
    raw = (
        obj
        if type(obj) is str
        else json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    f = local(HERE, name)
    if verify or f.exists():
        require(f.read_bytes() == raw.encode(), "Mismatch in " + name)
    else:
        write(name, raw)
    return sha(raw)


def csv_text(rows):
    stream = io.StringIO()
    out = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    out.writeheader()
    out.writerows(rows)
    return stream.getvalue()


def reconcile():
    for line in local(HERE, "state/settled.sha256").read_text().splitlines():
        expected, name = line.split("  ", 1)
        require(
            local(ROOT, name).is_relative_to(HERE)
            and sha(local(ROOT, name).read_bytes()) == expected,
            "Settlement changed",
        )
    reg = Registry()
    policy = book.verified(reg)
    require(digest(policy) == CONTRACT, "Not the authorized grant")
    log = book.Journal(HERE, reg, policy).load()
    stop = read("STOP")
    require(
        log.phase == "closed"
        and log.head == TERMINAL
        and log.n == len(log.receipts)
        and stop == {"reason": log.termination, "charged": log.n, "head": log.head},
        "Not reconciled",
    )
    require(
        [r["kind"] for r in log.events] == ["reserve", "launch", "receipt", "stop"],
        "Unexpected event sequence",
    )
    markers = {}
    for path in ("issued", "claims"):
        folder = local(HERE, "state/" + path)
        markers[path] = {f.name: read("state/" + path + "/" + f.name) for f in folder.iterdir()}
    require(set(markers["issued"]) == set(markers["claims"]) == {"01.json"}, "Issued ticket count")
    launch = log.events[1]
    require(
        markers["issued"]["01.json"] == {"launch": launch["id"], "position": 1}
        and all(
            markers["claims"]["01.json"][k] == v for k, v in markers["issued"]["01.json"].items()
        ),
        "Different consumed ticket",
    )
    claim = markers["claims"]["01.json"]["claimed_at"]
    receipt = log.receipts[1]
    act = receipt["payload"]["proof"]
    require(
        launch["at"]
        <= claim
        <= act["time"]
        <= act["submitted_at"]
        <= act["end"]
        <= receipt["at"]
        <= log.events[-1]["at"]
        and act["status"] == log.termination == "event_warning"
        and act["rpc_submissions"] == 1
        and act["input_echo_expected"] == reg.request(1)["prompt"]
        and "delivery" not in act
        and not log.reviews,
        "Inconsistent terminal result",
    )
    pre = read("state/preflight.json")
    session = act["session"]
    require(
        pre["turns"] == pre["model_submissions"] == 0
        and pre["role_prompt"] is False
        and pre["session"]["thread_hash"] != session["thread_hash"]
        and {k: v for k, v in session.items() if k != "thread_hash"}
        == {k: v for k, v in pre["session"].items() if k != "thread_hash"}
        and session["model"]
        == session["thread_model"]
        == policy["routing"]["model"]
        == "gpt-6.2-sol"
        and session["effort"] == session["thread_effort"] == "medium"
        and not session["turns_before"]
        and session["ephemeral"]
        and session["isolated_dynamic_only"]
        and not session["dynamic_tools"]
        and not session["network_for_tools"]
        and not session["provider_fallback"]
        and not session["instruction_sources"]
        and all(session["quota_available"].values()),
        "Nonmatching session",
    )
    cap = read("state/capacity.json")
    require(
        cap["maximum_fit_units"] <= cap["usable"]
        and len(cap["cases"]) == CAP
        and max(x["form_witness_bytes"] for x in cap["cases"]) <= cap["largest_previous_visible"],
        "Invalid fit",
    )
    return reg, log


def results(reg, log):
    # Populate actual responses *only*. No fixture is used in the scoring inbox.
    computed = measure.evaluate(reg, log.inbox)
    frozen = grant.score(log.inbox)
    require(
        computed["rows"] == frozen["rows"] and computed["summary"] == frozen["summary"],
        "Grant score mismatch",
    )
    require(
        not log.inbox and all(v["credit"] == "unknown" for v in computed["rows"].values()),
        "Unexpected evidence",
    )
    assignments = []
    for n, task in enumerate(reg.ordered, 1):
        side = reg.side(n)
        label = side
        if not side:
            from scripts.main4 import forms

            screen = forms.projected(reg.packets[n - 1])
            label = "B first" if screen["A"] == reg.cases[task["source"]][2]["B"] else "C first"
        a = log.receipts.get(n)
        assignments.append(
            {
                "position": n,
                "setting": task["source"],
                "role": task["role"],
                "local_mapping": label,
                "status": a["payload"]["proof"]["status"] if a else "not attempted after stop",
                "charged": int(a is not None),
                "usable_result": 0,
                "adjudicated": 0,
                "preference": "unmeasured",
                "packet_sha256": task["packet_digest"],
                "receipt": a["id"] if a else "",
            }
        )
    settings = []
    for i, sid in enumerate(ORDER):
        tasks = assignments[4 * i : 4 * i + 4]
        c, s, v = reg.cases[sid]
        status = (
            "warning on strict source check" if any(r["charged"] for r in tasks) else "not reached"
        )
        settings.append(
            {
                "setting": sid,
                "topic": c.issue,
                "group": grant.FAMILIES[sid],
                "source_paragraph": s.targets[0],
                "positions": f"{4 * i + 1}–{4 * i + 4}",
                "charged": sum(t["charged"] for t in tasks),
                "exposure": status,
                "B_minus_C_words": len(v["B"].split()) - len(v["C"].split()),
                "scripted_intervention": c.status,
                "source_result": "unobserved",
                "permission_use": "unestablished",
                "order_agreement": "unobserved",
                "strict_preference": "unobserved",
                "flexible_preference": "unobserved",
                "effect": "unobserved",
                "primary": "unresolved",
                "delivery": "no verified edit",
            }
        )
    act = log.receipts[1]["payload"]["proof"]
    ledger = {
        "study": log.policy["campaign"],
        "manifest": MANIFEST,
        "contract": CONTRACT,
        "head": log.head,
        "event_ids": [e["id"] for e in log.events],
        "last_reason": log.termination,
        "closed": True,
        "route": book.ROUTE[0],
        "effort": book.ROUTE[1],
        "model_verified_at_empty_thread": True,
        "backend_confirmation": None,
        "input_echo_received_in_receipt": False,
        "provider_processing": None,
        "billable_tokens": None,
        "authorized": CAP,
        "reservations": log.n,
        "settled": len(log.receipts),
        "pending": 0,
        "rpc_submissions": act["rpc_submissions"],
        "research_attempts": log.n,
        "source_attempts": 1,
        "reading_attempts": 0,
        "writing_attempts": 0,
        "provider_retries_requested": 0,
        "further_calls": 0,
        "Terra": 0,
        "V": 0,
        "Ollama": 0,
        "training": 0,
        "paid_API": 0,
        "download": 0,
        "automatic_promotion": False,
        "unused_void": CAP - log.n,
        "remaining_authority": 0,
        "valid_responses": 0,
        "usable_reviews": len(log.reviews),
        "role_adjudications": 0,
        "human_votes": 0,
        "personal_files_opened": 0,
        "live_wall_s": act["wall"],
        "submission_to_end_ms": round(
            1000
            * (
                datetime.fromisoformat(act["end"]) - datetime.fromisoformat(act["submitted_at"])
            ).total_seconds(),
            3,
        ),
    }
    return {"ledger": ledger, "assignments": assignments, "settings": settings, "result": computed}


def execute(verify=False):
    reg, log = reconcile()
    report = results(reg, log)
    for name, obj in report.items():
        artifact("results/" + name + ".json", obj, verify)
        if name in ("assignments", "settings"):
            artifact("results/" + name + ".csv", csv_text(obj), verify)
    return report


if __name__ == "__main__":
    out = execute()
    print(out["ledger"])
    print(out["result"]["bounds"])
