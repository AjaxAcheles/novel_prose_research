"""Rebuild the *closed* campaign and W1 preparation without opening a client or any other process."""

import fcntl

from scripts.main4_redesign.replay import guard


def verify():
    from scripts.main4_e2a import engine, report, viewer, writing, writing_outcome
    from scripts.main4_e2a.common import HERE, PREVIOUS, ROOT, local, read, require, sha
    from scripts.main4_redesign.replay import fingerprints

    # Previous study manifests only. Never visit a personal reader path.
    for line in local(PREVIOUS, "checks/package.sha256").read_text().splitlines():
        h, rel = line.split("  ", 1)
        require(sha(local(PREVIOUS, rel).read_bytes()) == h, "Prior package material changed")
    require(fingerprints() == (290, 43, 83), "Earlier freeze drift")
    print(
        "Previous 362-file package, 290 non-personal predecessor records, 43 historical pins and 83 design entries matched."
    )
    for name in (
        "W1-design",
        "W1-materials",
        "W1-wire",
        "engine",
        "intake",
        "initial",
        "scorer",
        "settled",
    ):
        for line in local(HERE, f"state/{name}.sha256").read_text().splitlines():
            h, rel = line.split("  ", 1)
            require(sha(local(ROOT, rel).read_bytes()) == h, "Input drift " + name)
    with local(HERE, "state/runner.lock").open("rb") as handle:
        fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
        r = report.execute(True)
        require(r["ledger"]["remaining_authority"] == 0, "Study not closed")
        fcntl.flock(handle, fcntl.LOCK_UN)
    require(
        all(x["primary"] == "unresolved" for x in r["settings"])
        and r["result"]["bounds"] == {"n": 6, "B": [-6, 6], "C": [-6, 6]},
        "Unexpected editorial claim",
    )
    print(
        "Verified 24 exact assignments and four-event closed chain. One charged, one settled, zero valid, 23 void."
    )
    print("Six unknown outcomes. No ties, votes or preferences inferred.")
    probes = read("checks/startup-diagnostic.json")
    require(
        len(probes) == 3
        and all(
            p["no_turn"]
            and not p["network"]
            and not p["login"]
            and p["sent"]
            == ["initialize", "initialized", "config/read", "thread/start", "config/read"]
            and not any(e["type"] == "warning" for e in p["events"])
            for p in probes
        ),
        "Startup evidence changed",
    )
    viewer.execute(True)
    require(engine.execute(True) is None, "Unrequested shadow action")
    r = engine.execute(True, experimental_e2a_shadow=True)
    require(
        r["diagnosis"]["cause"] == "unknown" and not r["limitations"]["published"],
        "Improper publication",
    )
    print(
        "Viewer, actual receipt attribution, shadow schedule and challenge matched. Startup observations inspected without rerunning them."
    )
    future = writing.execute(True)
    require(
        len(future["templates"]) == 8 and not future["authorized"] and not future["dispatchable"],
        "Prospective only",
    )
    writing_outcome.execute(True)
    print("Eight W1 forms, reference alternatives, CPU baselines and unobserved endpoints matched.")


def main():
    denied = guard()
    verify()
    if denied:
        raise RuntimeError("Forbidden operation")
    print(
        "PASS. No live call, worker, network use, write, sensitive material or access violation in replay."
    )


if __name__ == "__main__":
    main()
