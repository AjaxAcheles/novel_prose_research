"""Artificial role responses for software tests. Not preferences, reviews or dispatchable work."""

import json
from dataclasses import replace

from scripts.main4 import forms as f
from scripts.main4.measurement import EVIDENCE
from scripts.main4_redesign import judgment as j
from scripts.main4_redesign.common import check, controls, encode, freeze, require, size

SEED = "measurement-fixtures-v2"


def fake_check(source, text, states, quotes, extra="none"):
    packet = j.checks(source, text)
    ticket = f.projected(packet)["ticket"]
    data = {
        "ticket": ticket,
        "observations": [
            {
                "item": d.item,
                "source_quote": a,
                "new_quote": b,
                "state": state,
                "account": "Controlled evidence for " + d.question,
            }
            for d, (a, b), state in zip(source.duties, quotes, states, strict=True)
        ],
        "other_risk": extra,
        "other_account": "Fixture remainder check only.",
    }
    raw = encode(data)
    stamp = j.Attestation(
        j.token(packet, raw),
        "simulated_scope_reviewer",
        "supported",
        facts=tuple((item.item, t) for item, t in zip(source.duties, states, strict=True)),
        scope_verified=True,
    )
    return j.token(packet), (raw, stamp)


def fake_read(source, x, y, preferred, quotes, sites, *, seed=SEED, scope="scene", cost="none"):
    received = {}
    for order in (0, 1):
        packet = j.read_pair(source, x, y, order, seed)
        p = f.projected(packet)
        require(set(p) == {"ticket", "A", "B", "preceding"}, "Unblinded projection")
        effects = [
            {
                "a": a if p["A"] == x else b,
                "b": b if p["A"] == x else a,
                "effect": "Fixture check for the supplied changed region",
            }
            for a, b in quotes
        ]
        selection = preferred[order] if type(preferred) is list else preferred
        choice = ("A" if p["A"] == selection else "B") if selection in (x, y) else selection
        raw = encode(
            {
                "ticket": p["ticket"],
                "choice": choice,
                "confidence": "high",
                "extent": scope,
                "offset": cost,
                "evidence": effects if choice in ("A", "B") else [],
            }
        )
        stamp = j.Attestation(
            j.token(packet, raw),
            "simulated_effect_reviewer",
            "supported",
            tuple(sites),
            scope_verified=True,
        )
        received[j.token(packet)] = (raw, stamp)
    return received


def long_checks():
    out = []
    for sid, sc, compact, broad, _ in controls():
        c = sc["contract"]
        targets = tuple(k for k, _ in c["problems"])
        source = j.Source(
            sc["prefix"],
            sc["draft"],
            tuple(c["requirements"]),
            tuple(c["locks"]),
            tuple(j.Duty(f"r{i}", claim, "essential") for i, claim in enumerate(c["events"])),
            targets,
        )
        # The old references are revisited only as mechanical paired fixtures.
        versions = {"D": sc["draft"], "A": compact, "X": broad}
        edges = (("X", "D"), ("X", "A"), ("A", "D"))
        packets = j.scheduled(source, versions, edges, SEED)
        body = {}
        # True citations of protected expressions from both texts. The simulated pass
        # exercises code paths without claiming that any citation proves fidelity.
        for role in ("A", "X"):
            evidence = [(c["locks"][i % len(c["locks"])],) * 2 for i, _ in enumerate(source.duties)]
            k, z = fake_check(source, versions[role], ["preserved"] * len(source.duties), evidence)
            body[k] = z
        for left, right in edges:
            position = {"D": 0, "A": 1, "X": 2}
            quotes = [(t[position[left]], t[position[right]]) for t in EVIDENCE[sid]]
            body.update(
                fake_read(source, versions[left], versions[right], versions[left], quotes, targets)
            )
        require(set(packets) == set(body) and len(packets) == 8, "Missing pair")
        # Reparse the rendered forms against the corresponding schemas independently.
        for code, packet in packets.items():
            f.parse(packet["schema"], body[code][0], 16384)
        result = j.deliver(source, versions, {}, edges, SEED, body)
        observed = {name: row["score"] for name, row in result["comparisons"].items()}
        out.append(
            {
                "sid": sid,
                "packets": len(packets),
                "reader_prompts": [
                    size(p["prompt"]) for p in packets.values() if p["schema"] == j.READ
                ],
                "scope_checks": len(result["statuses"]) - 1,
                "synthetic_expected": "left_scene",
                "observed": observed,
                "all_agree": set(observed.values()) == {"left_scene"},
                "human_votes": 0,
            }
        )
    return out


def sample():
    d = "Tilly made a decision to leave.\n\nA notice lay on the mat.\n\nThere was a short pause.\n\nA dog barked.\n\nIt was the sound of a knock that stopped her."
    x = "Tilly decided to leave.\n\nA notice lay on the mat.\n\nThere was a short pause.\n\nA dog barked.\n\nA knock stopped her."
    s = j.Source(
        "At dawn, Tilly was the only one left in the house.",
        d,
        (),
        ("A dog barked.",),
        (j.Duty("event", "What stopped the departure?", "essential"),),
        (1, 5),
    )
    q = [
        ("Tilly decided to leave.", "Tilly made a decision to leave."),
        ("A knock stopped her.", "It was the sound of a knock that stopped her."),
    ]
    return s, x, q


def scenarios():
    source, x, q = sample()
    d = source.draft

    def case(
        *,
        sc=source,
        text=x,
        prefer=None,
        quotes=q,
        sites=(1, 5),
        state="rephrased",
        change=None,
        failed=(),
        policies=None,
        cost="none",
        scope="scene",
    ):
        inbox = {}
        if text != d:
            k, z = fake_check(sc, text, [state], [(quotes[-1][1], quotes[-1][0])])
            inbox[k] = z
            reads = fake_read(
                sc,
                text,
                d,
                text if prefer is None else prefer,
                quotes,
                sites,
                cost=cost,
                scope=scope,
            )
            inbox.update(reads)
            first = next(iter(reads))
            if change == "bad":
                inbox[first] = ("{not JSON", None)
            if change == "absent":
                inbox.pop(k)
            if change == "no_scope":
                inbox[k] = (z[0], None)
            if change == "wrong_quote":
                obj = json.loads(inbox[first][0])
                obj["evidence"][0]["a"] = "unsupported"
                obj = encode(obj)
                inbox[first] = (
                    obj,
                    replace(
                        inbox[first][1], binding=j.token(j.read_pair(sc, text, d, 0, SEED), obj)
                    ),
                )
            if change == "bad_reason":
                inbox[first] = (
                    inbox[first][0],
                    replace(inbox[first][1], disposition="contradicted"),
                )
        return j.deliver(
            sc, {"X": text, "D": d}, policies or {}, [("X", "D")], SEED, inbox, failed=failed
        )

    local = d.replace("Tilly made a decision", "Tilly decided")
    breach = x.replace("A knock stopped her.", "A song stopped her.")
    # The descriptive claim remains concurrent. No action changes sequence.
    move_src = replace(
        source,
        draft="The latch was brass. The rail was iron.\n\nBoth were cold.",
        locks=("Both were cold.",),
        targets=(1,),
        duties=(j.Duty("metal", "What was the latch made of?", "essential"),),
    )
    moved = "The rail was iron. The latch was brass.\n\nBoth were cold."
    key, entry = fake_check(
        move_src, moved, ["moved_verified"], [("The latch was brass.", "The latch was brass.")]
    )
    paired = fake_read(move_src, moved, move_src.draft, "equal", [], [], scope="unclear")
    moved_result = j.deliver(
        move_src, {"D": move_src.draft, "X": moved}, {}, [("X", "D")], SEED, {**paired, key: entry}
    )
    offset = replace(source, targets=(2, 4))
    scenarios = {
        "positive_local": case(text=local, quotes=q[:1], sites=(1,), scope="line"),
        "positive_scene": case(),
        "outside_targets": case(sc=offset),
        "preferred_contradiction": case(
            text=breach, quotes=[q[0], ("A song stopped her.", q[1][1])], state="contradiction"
        ),
        "explicit_elsewhere": moved_result,
        "duplicate": case(text=d),
        "split": case(prefer=[x, d]),
        "malformed": case(change="bad"),
        "missing_safety": case(change="absent"),
        "unverified_same": case(change="no_scope"),
        "correct_keep": case(prefer=d),
        "unlocated": case(change="wrong_quote"),
        "contradictory_reason": case(change="bad_reason"),
        "offsetting_loss": case(cost="cost"),
        "explicit_unknown": case(prefer="unable"),
        "failed_delivery": case(text=d, failed=("X",)),
        "repeat_same_edit": case(quotes=[q[0], q[0]], sites=(1, 5)),
        "unreviewed_authority": case(state="unresolved"),
        "reversed_attribution": case(state="wrong_holder"),
    }
    return scenarios


def synthetic_screen(weak=False):
    rows = []
    for i in range(6):

        def verdict(value):
            return {"score": value, "failed_measurement": False}

        reference = "left_scene" if not weak or i == 0 else "unknown"
        edges = {
            "X/Y": verdict("left_scene" if i < 3 else "equal"),
            "X/D": verdict(reference),
            "X/A": verdict(reference),
        }
        rows.append(
            {
                "source": str(i),
                "work": str(i),
                "statuses": {"A": {"status": "review_pass"}},
                "delivered_ids": {"D": "source", "A": "distinct"},
                "active_two_sites_checked": True,
                "band": ("short", "medium", "long")[i % 3],
                "comparisons": edges,
                "delivered_hard": False,
            }
        )
    return rows


def execute(verify=False):
    check()
    examples = scenarios()
    compact = {
        k: {
            "status": r["statuses"]["X"]["status"],
            "raw": r["comparisons"]["X/D"]["proposed"]["raw"],
            "score": r["comparisons"]["X/D"]["score"],
            "targets": r["comparisons"]["X/D"]["proposed"].get("targeted", []),
            "unplanned": r["comparisons"]["X/D"]["proposed"].get("independent", []),
            "fallback": r["comparisons"]["X/D"]["fallback"],
        }
        for k, r in examples.items()
    }
    result = {
        "calibration": "artificial responses only",
        "cases": compact,
        "six_scene_wire_check": long_checks(),
        "designed_success": j.screen(synthetic_screen(), "X/Y", "X/D", "X/A"),
        "weak_controls": j.screen(synthetic_screen(True), "X/Y", "X/D", "X/A"),
    }
    freeze("reading/calibration-j2b.json", result, verify)
    return result


if __name__ == "__main__":
    report = execute()
    for k, r in report["cases"].items():
        print(k, r["raw"], r["status"], r["score"])
    print([r["all_agree"] for r in report["six_scene_wire_check"]])
