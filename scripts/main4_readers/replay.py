"""Aggregate replay of closed controls. Reads only allowlisted existing records."""

from __future__ import annotations

import importlib.util
import json
import os
import re
import sys
from pathlib import Path

from scripts import research_systems
from scripts.main4.common import encode, require, sha
from scripts.main4_calibration import anchors, fidelity
from scripts.main4_readers import evidence

PRIVATE = Path.home() / ".local/state/harness2/private"


def module(path, pin):
    require(path.resolve() == path and sha(path.read_bytes()) == pin, "Historical dependency drift")
    spec = importlib.util.spec_from_file_location("archived", path)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


def c1():
    base = PRIVATE / "main4-c1-live-01"
    home = base / "live"
    require(
        (home / "STOP").is_file()
        and sha((base / "RECONCILIATION.json").read_bytes())
        == "aef7ae6950f8edb19c243b44b755ea9b89abe3d9578e73100dc8ac1a9bfafe1c",
        "Not the closed C1",
    )
    previous = module(
        base / "c1.py", "3632d29eebd3bf879e85e9fa1784c72a1c2e514e2e5d03a0db6e77753d10136f"
    )
    inp = previous.load_inputs()
    cases, gold, _, _ = inp
    replay = previous.replay(home, previous.unpack(home / "start.json")["config"], inp)
    require(
        replay == previous.unpack(home / "results.json")
        and replay["verified"] == 21
        and not replay["pending"],
        "Closed replay mismatch",
    )
    legacy, scoped, claims = [], [], []
    for j in replay["inventory"]:
        i, v, case = j["ordinal"], j["version"], cases[j["case"] - 1]
        raw = json.loads((home / "attempts" / (j["key"] + ".json")).read_bytes())["response"]
        if research_systems.degeneration(raw):
            legacy.append(i)
        if evidence.judgment_loop(raw, v, data=case, revision=case["revision"]):
            scoped.append(i)
        if v == "v6":
            result = evidence.verify(case, case["revision"], raw)
            claims.append(
                dict(
                    case=j["case"],
                    old=result["prior_gate"],
                    new=result["gate"],
                    loss=result["loss"],
                    sites=[f["site"] for f in result["claims"]],
                    axes=[f["axis"] for f in result["claims"]],
                )
            )

    # Prospective supplemental relationship test. The source and original expectation
    # remain pinned. Cross-check both participation roles without adding a historical hit.
    def roles(t):
        pair = re.search(r" to (\w+)\. (\w+) borrowed it\.", t)
        require(pair and pair[1] != pair[2], "Missing distinct roles")
        return pair.groups()

    old = roles(cases[4]["ai_draft"])
    new = roles(cases[4]["revision"])
    require(old == new[::-1] and "actor" not in gold[4]["axes"], "Changed relationship control")
    # 09 never received a live answer. Test a simulated inherited finding without making
    # any attribution to the historical system.
    case = cases[8]
    site = gold[8]["old"]
    finding = dict(
        axis=gold[8]["axes"][0],
        kind="inherited_unchanged",
        severity="consequential",
        before="conflict",
        after="conflict",
        authority="context_before",
        source_quote=case["context_before"],
        site="0",
        old="",
        new="",
        relation="source",
        affected_old=site,
        affected_new=site,
        explanation="The conflicting state already holds before this unrelated change.",
    )
    payload = json.loads(fidelity.prepare(case, case["revision"])["prompt"].splitlines()[-1])
    obj = dict(
        checked=payload["axes"],
        coverage=[x["site"] for x in payload["sites"]],
        draft_state="conflict",
        revision_state="conflict",
        findings=[finding],
    )
    received = evidence.verify(case, case["revision"], encode(obj))
    require(received["gate"] == "withhold" and not received["claims"][0]["problem"], "Source case")
    return dict(
        verified=replay["verified"],
        legacy=legacy,
        scoped=scoped,
        claims=claims,
        borrower_05_reversed=True,
        inherited_09_scripted=received["gate"],
        new_attempts=0,
    )


def shadow():
    # Pinned constructor reads only the two closed six-beat studies, never the ballot.
    old = module(
        PRIVATE / "main4-calibration-01/admin/build.py",
        "cffae39fa5ff8eefff35d7f39b883fe110d0dc77d14898466a493e58c6943dea",
    )
    assembled, _, _, vetoed, items = old.cases()
    records = old.verified()["reports"]
    changed = []

    def inspect(draft, prefix, edit, retained, claims):
        a, b, t = edit
        x = anchors.inspect(draft[a:b], t, context=prefix + "\n\n" + draft[:a] + draft[b:])
        require(x["legacy"] == retained and not x["release"], "Historical status drift")
        if retained == (x["action"] == "reject"):
            changed.append(
                dict(
                    legacy="retain" if retained else "veto",
                    shadow=x["action"],
                    hard=x["hard"],
                    risks=x["risks"],
                    v5_joint_sites=sum(bool(f["joint_patches"]) for f in claims),
                    touched=[f["axis"] for f in claims],
                    human_truth="unknown",
                )
            )

    for (_, n, _), edit in vetoed.items():
        data = items[n - 1][0]
        inspect(data["ai_draft"], data["context_before"], edit, False, [])
    for r in assembled:
        code = r["ref"]["code"]
        if code == "recovery-1":
            continue
        report = records[code]
        for a, b, t in r["splices"]:
            index = report["applied_sites"].index([a, b]) + 1
            claims = [
                f
                for f in report["attribution"]
                if f["kind"] == "introduced" and index in f["applied"]
            ]
            inspect(r["text"], r["prefix"], (a, b, t), True, claims)
    require(len(changed) == 6, "Changed dispositions")
    return changed


if __name__ == "__main__":
    require(os.environ.get("HARNESS2_NO_DOTENV") == "1" and sys.dont_write_bytecode, "Offline only")

    def guard(event, args):
        if event.startswith(
            ("socket.", "subprocess.", "os.system", "os.exec", "os.posix_spawn", "urllib.")
        ):
            raise RuntimeError("Offline replay")

    sys.addaudithook(guard)
    print(encode(dict(c1=c1(), shadow=shadow())))
