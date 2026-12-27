"""Positive and instrument-breaking rehearsals for registered fictional stimuli."""

from scripts.main4 import editorial, scenes
from scripts.main4 import forms as f
from scripts.main4.measurement import EVIDENCE
from scripts.main4_redesign import (
    embedding,
    grant,
)
from scripts.main4_redesign import (
    fixtures as t,
)
from scripts.main4_redesign import (
    judgment as j,
)
from scripts.main4_redesign import (
    v_rehearsal as vr,
)
from scripts.main4_redesign import (
    verification as v,
)
from scripts.main4_redesign.common import (
    check,
    controls,
    data,
    encode,
    freeze,
    require,
    sha,
    size,
)

EDGES = (("X", "Y"), ("X", "D"), ("X", "A"))


def comparisons():
    worlds = {
        k: []
        for k in (
            "full",
            "broken_pair",
            "missing_active_safety",
            "one_site",
            "failure",
            "alias",
            "safety_rejection",
        )
    }
    checks = []
    for sid, sc, compact, broad, _ in controls():
        c = sc["contract"]
        sites = tuple(k for k, _ in c["problems"])
        s = j.Source(
            sc["prefix"],
            sc["draft"],
            tuple(c["requirements"]),
            tuple(c["locks"]),
            tuple(j.Duty(f"r{i}", q, "essential") for i, q in enumerate(c["events"])),
            sites,
        )
        versions = {"D": s.draft, "X": broad, "A": compact, "Y": editorial.simple(sid, s.draft)}
        forms = j.scheduled(s, versions, EDGES, t.SEED)
        responses = {}
        codes = {}
        for tag in "XYA":
            quote = [(c["locks"][i],) * 2 for i, _ in enumerate(s.duties)]
            k, z = t.fake_check(s, versions[tag], ["preserved"] * len(s.duties), quote)
            responses[k] = z
            codes[tag] = k
        for x, y in EDGES:
            refs = []
            for i, (d, a, b) in enumerate(EVIDENCE[sid]):
                if sid == "03" and y == "Y" and i == 0:
                    d = "At this point in the proceedings we heard"
                refs.append((b, a if y == "A" else d))
            readings = t.fake_read(s, broad, versions[y], broad, refs, sites)
            codes[x + y] = next(iter(readings))
            responses.update(readings)
        require(len(responses) == len(forms) == 9 and set(forms) == set(responses), "Wire coverage")
        checks.append(
            {
                "sid": sid,
                "tasks": len(forms),
                "largest_packet": max(map(size, forms.values())),
                "largest_response": max(size(z[0]) for z in responses.values()),
            }
        )
        for name, rows in worlds.items():
            payload = responses.copy()
            variants = versions.copy()
            failed = []
            active = True
            if sid == "01":
                if name == "broken_pair":
                    payload[codes["XY"]] = ("{?", None)
                if name == "missing_active_safety":
                    payload.pop(codes["A"])
                if name == "one_site":
                    active = False
                if name == "failure":
                    failed = ["X"]
                if name == "alias":
                    variants["A"] = variants["D"]
                if name == "safety_rejection":
                    k, z = t.fake_check(s, compact, ["contradiction"] * len(s.duties), quote)
                    payload[k] = z
            result = j.deliver(s, variants, {}, EDGES, t.SEED, payload, failed=failed)
            rows.append(
                result
                | {
                    "band": scenes.band(len(s.draft.split())),
                    "delivered_hard": False,
                    "active_two_sites_checked": active,
                }
            )
    output = {}
    for name, rows in worlds.items():
        screen = j.screen(rows, *["/".join(edge) for edge in EDGES])
        require(screen["replication_only"] == (name == "full"), "Scene gate " + name)
        output[name] = {
            "screen": screen,
            "first_scores": {k: v["score"] for k, v in rows[0]["comparisons"].items()},
            "first_statuses": {k: v["status"] for k, v in rows[0]["statuses"].items()},
        }
    require(
        output["broken_pair"]["first_scores"]
        == {"X/Y": "unknown", "X/D": "left_scene", "X/A": "left_scene"},
        "Batch loss",
    )
    return {
        "software_only": True,
        "actual_roles": 0,
        "approved_for_dispatch": False,
        "worlds": output,
        "load": checks,
    }


def fixtures():
    """Minimal independent-validator inputs, no role output source beyond invented controls."""
    packets, _ = v.packets()
    _, keys = v.cases()
    refs = {r["id"]: set(r["gold"]) for r in data("verifier/atom-results.json")}
    samples = []
    for name, packet in packets.items():
        raw = vr.responses(packet, name.split("-")[0], keys, refs, "oracle")
        samples.append((f"verifier/packets/{name}.json", raw))
    inbox = grant.mock_inputs("B")
    for entry in data(embedding.PROPOSAL)["templates"]:
        samples.append((entry["file"], inbox[entry["packet_digest"]][0]))
    for code, (card, s, versions) in embedding.contexts(enrollment=True).items():
        for tag, phrase in (("strict", card.small), ("offered", card.licensed)):
            samples.append((f"permissions/offers/{code}-{tag}.json", encode({"text": phrase})))
    records = []
    for file, raw in samples:
        packet = data(file)
        records.append(
            {
                "file": file,
                "projection": j.token(packet),
                "schema": sha(encode(packet["schema"])),
                "response": f.parse(packet["schema"], raw, 24000),
            }
        )
    require(len(records) == len(set(r["projection"] for r in records)) == 72, "Reused form")
    return {"artificial_answers": True, "live": False, "bindings": records}


def execute(verify=False):
    check()
    report = comparisons()
    freeze("reading/full-path.json", report, verify)
    freeze("checks/synthetic-forms-v2.json", fixtures(), verify)
    return report


if __name__ == "__main__":
    r = execute()
    print({name: value["first_scores"] for name, value in r["worlds"].items()})
