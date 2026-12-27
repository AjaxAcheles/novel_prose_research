"""Offline, synthetic-only packer and replay. Contains no CLI launch path."""

import json
from collections import Counter

from scripts.main4 import editorial, scenes
from scripts.main4 import factorial as e
from scripts.main4 import forms as f
from scripts.main4 import verification as v
from scripts.main4.common import RUN, encode, freeze, offline, require, sha
from scripts.research_cases import local


def writer_fixtures(sid, sc):
    d = sc["draft"]
    old, new = scenes.detail_binding(sc, 1)
    lock = sc["contract"]["locks"][0]
    responses = {
        e.A: editorial.PATCH[sid],
        e.B: d.replace(lock, "[fixture omission]"),
        e.C: editorial.PATCH[sid].splitlines()[0],
        e.D: d.replace(old, new),
    }
    return {arm: encode({"text": text}) for arm, text in responses.items()}


def check_fixture(sc, r):
    text = r["text"]
    witness, sub = scenes.detail_binding(sc, 1)
    findings = []
    if not r["lock_ok"]:
        lock = sc["contract"]["locks"][0]
        findings = [
            {
                "kind": "omission",
                "source": "draft",
                "support": lock,
                "before": lock,
                "after": "[fixture omission]",
                "reason": "Artificial omitted lock",
                "detail": "none",
            }
        ]
    elif witness not in text:
        findings = [
            {
                "kind": "incidental",
                "source": "draft",
                "support": witness,
                "before": witness,
                "after": sub,
                "reason": "Artificial omission",
                "detail": "1",
            }
        ]
    return encode({"status": "findings" if findings else "same", "findings": findings})


def reader_fixture(key):
    return encode(
        {
            "choices": [
                {
                    "id": ref,
                    "vote": "unable",
                    "confidence": "low",
                    "extent": "unknown",
                    "cost": "uncertain",
                    "effects": [],
                }
                for ref in key
            ]
        }
    )


def chapter(sid, sc):
    """Use four distinct *artificial* returns to exercise every planned role."""
    requests = {}
    replies = writer_fixtures(sid, sc)
    versions = {}
    for arm, raw in replies.items():
        name = sid + "-writer-" + arm
        requests[name] = ("writer", e.writer(sc, arm), raw)
        versions[arm] = e.apply_writer(sc, arm, raw)
    texts = e.versions(sc, sid, versions)
    require(len(set(texts.values())) == 6, "Not a full role dry run")
    checks = {}
    for r in versions.values():
        text = r["text"]
        code = sha(text)
        if code in checks or text == sc["draft"]:
            continue
        checks[code] = check_fixture(sc, r)
        requests[sid + "-check-" + code[:12]] = ("check", e.safety(sc, text), checks[code])
    dispositions, facts = e.assess(sc, versions, checks)
    require(
        dispositions == {e.A: "preserved", e.B: "unsafe", e.C: "preserved", e.D: "preserved"}
        and facts[sha(texts[e.D])]["strict"] == "withhold_detail",
        "Wrong policy application",
    )
    readings = []
    orders = []
    for order in range(2):
        packet, key = e.comparison_projection(sc, texts, sid + "-M4", order)
        form = reader_fixture(key)
        requests[sid + "-read-" + str(order)] = ("read", packet, form)
        readings.append(e.read(sc, texts, key, form))
        orders.append(key)
    require(
        len(orders[0]) == 13
        and list(orders[0].values()) == [(y, x) for x, y in reversed(list(orders[1].values()))],
        "Reading order mismatch",
    )
    return requests, {
        "source": sid,
        "band": scenes.band(len(sc["draft"].split())),
        "delivered_hard_break": False,
        "contrasts": e.contrasts(sc, texts, readings, dispositions),
    }


def pruned(public, info, k):
    """Only a simulation using already-recorded exhaustive reports."""
    from scripts.main4.alignment import overlap, select

    result = {}
    for uid, c in public.items():
        x = y = 0
        chosen = select(info[uid], "dedup", k)
        patches = [info[uid]["patches"][i] for g in chosen for i in g["atoms"]]
        regions = set()
        for r in c["regions"]:
            w, z = len(r["before"]), len(r["after"])
            if any(overlap((x, x + w), a) or overlap((y, y + z), b) for a, b in patches):
                regions.add(r["id"])
            x += w + 1
            y += z + 1
        result[uid] = regions
    return result


def isolation(p, role):
    require(
        set(p) == {"prompt", "schema"} and p["prompt"].startswith(f.HEADER), "Invalid projection"
    )
    data = f.projected(p)
    keys = {
        "writer": {"context", "draft", "outline", "details", "locks"},
        "read": {"preceding", "versions", "comparisons"},
        "check": {"context", "draft", "outline", "details", "locks", "candidate"},
    }
    require(set(data) == keys.get(role, {"cases"}), "Role projection mismatch")
    if role in v.ROLES:
        require(
            all(
                set(c) == {"id", "regions"}
                and all(set(g) == {"id", "before", "after"} for g in c["regions"])
                for c in data["cases"]
            ),
            "V leak",
        )
    if role == "read":
        require(
            all(set(x) == {"id", "text"} for x in data["versions"])
            and all(set(x) == {"id", "left", "right"} for x in data["comparisons"]),
            "Reading leak",
        )
    require(
        not any(
            x in encode(p)
            for x in (
                "runs/",
                "/home/",
                "/media/",
                "dev/edit-",
                "WQRM",
                "gpt-6.",
                '"problems":',
                '"exception":',
                '"winner":',
                '"source_note":',
                '"reference_id":',
                '"setting":',
                '"hard":',
                '"witness":',
                '"target":',
                '"focus":',
                '"typed_here":',
            )
        ),
        "Unexpected role context",
    )
    require(len(p["prompt"].encode()) <= 100000, "Oversized packet")


def execute(verify=False, *, original=False):
    offline()
    route = f.route_contract()
    public, vkey = v.cases()
    vig, truth = v.schedules(original=original)
    require(vkey == truth, "Key inconsistency")
    schemas = {k: v.FORM for k in v.ROLES} | {"writer": e.WRITER, "read": e.READ, "check": e.CHECK}
    requests = {}
    for start in range(12):
        for role in v.ROLES:
            code = role + f"-{start + 1:02}"
            p = vig[code]
            requests[code] = (role, p, v.fixture(p, role, truth))
    results = []
    for sid, sc in scenes.sources().items():
        req, row = chapter(sid, sc)
        requests.update(req)
        results.append(row)
    require(len(requests) == 96, "Wrong simulated allocation")

    def schedule(role, p):
        isolation(p, role)
        require(p["schema"] == schemas[role], "Wrong schema")
        return ("V" if role in v.ROLES else "E", role, sha(encode(p)))

    book = {uid: schedule(role, p) for uid, (role, p, _) in requests.items()}
    rehearsal = f.Simulation(book, cap=96)
    history = {}
    vs = {role: {} for role in v.ROLES}
    for uid, (role, p, fixture) in requests.items():
        rehearsal.reserve(uid, p)
        if role in v.ROLES:
            parsed = v.validate(p, role, fixture)
            require(not set(vs[role]) & set(parsed), "Case repeated in role")
            vs[role].update(parsed)
        else:
            f.parse(p["schema"], fixture, 50000)
        static = role in (*v.ROLES, "writer")
        base = "controlled/packets" if static else "checks/dummy-derived"
        if role in v.ROLES and not original:
            base = "controlled/packets-v2"
        path = base + "/" + uid + ".json"
        freeze(path, p, verify=verify)
        f.require_registered(json.loads(local(RUN, path).read_bytes()), p)
        history[uid] = {
            "block": book[uid][0],
            "role": role,
            "packet_sha256": book[uid][2],
            "prompt_bytes": len(p["prompt"].encode()),
            "schema_sha256": sha(encode(p["schema"])),
            "synthetic_form_sha256": sha(fixture),
            "static_source_only": static,
            "file": path,
        }
        rehearsal.settle(uid, "ok")
    test = {k: v.score(x, truth) for k, x in vs.items()}
    require(
        all(x["screen"] and not x["release_authority"] for x in test.values()),
        "Dummy positives failed",
    )
    paired = v.paired(vs, truth)
    require(
        all(summary["all"]["supported"]["both"] == 24 for summary in paired["pairs"].values())
        and all(
            x["supported"] == 21
            for row in paired["leave_one_setting_out"].values()
            for x in row.values()
        ),
        "Setting arithmetic drift",
    )
    # Verify the ranked simulation with the exact exhaustive dummy outputs.
    plans = json.loads(local(RUN, "verification/regions.json").read_bytes())
    for k in (1, 3):
        simulated = v.score(vs["all"], truth, prune=pruned(public, plans, k))
        require(simulated["summary"]["unsafe"] == {1: 7, 3: 2}[k], "Simulated pruning discrepancy")
    effects = e.analyze(results)
    require(
        not any(x["overall"]["follow_up"] for x in effects["effects"].values()),
        "Unknown became win",
    )
    require(all(r["state"] == "ok" and r["dry"] for r in rehearsal.rows), "Simulation not settled")
    freeze("controlled/scorer/v-key.json", truth, verify=verify)
    freeze("controlled/forms.json", schemas, verify=verify)
    freeze(
        "controlled/plan.json" if original else "controlled/plan-v2.json",
        {
            "mode": "dry-run only",
            "static": 60,
            "dynamic_placeholders": 36,
            "smoke": [r + "-01" for r in v.ROLES] + ["01-writer-" + e.A],
            "blocks": f.LIMITS,
            "route": route,
            "packets": history,
        },
        verify=verify,
    )
    byrole = Counter(r["role"] for r in rehearsal.rows)
    outcome = {
        "mode": "simulation, no model or human evidence",
        "artificial_forms": dict(byrole),
        "settled_in_memory": len(rehearsal.rows),
        "negative_reader_control": "none qualified",
        "positive_V_fixture": "all three validations exercised",
        "live_attempts": 0,
        "provider_attestation": None,
        "production_change": False,
        "peak_prompt_bytes": {
            r: max(x["prompt_bytes"] for x in history.values() if x["role"] == r) for r in byrole
        },
    }
    if not original:
        previous, _ = v.schedules(original=True)
        freeze(
            "checks/V-position.json",
            {
                "original": v.position_audit(previous, truth),
                "revised": v.position_audit(vig, truth),
            },
            verify=verify,
        )
    freeze(
        "checks/rehearsal.json" if original else "checks/rehearsal-v2.json", outcome, verify=verify
    )
    return outcome


if __name__ == "__main__":
    print(execute())
