"""Replay only. No activation path, profile, ballot or login."""

import fcntl

from scripts.main4_redesign.replay import guard


def verify():
    from scripts.main4_e2a.replay import verify as previous
    from scripts.main4_w1 import challenge, papers, results, shadow, viewer
    from scripts.main4_w1 import registry as g

    previous()
    for line in g.local(g.old.HERE, "checks/package.sha256").read_text().splitlines():
        expected, name = line.split("  ", 1)
        g.require(g.sha(g.local(g.old.HERE, name).read_bytes()) == expected, "E2a artifact drift")
    for line in g.local(g.RUN, "checks/implementation.sha256").read_text().splitlines():
        expected, name = line.split("  ", 1)
        g.require(g.sha(g.local(g.ROOT, name).read_bytes()) == expected, "Implementation drift")
    with g.local(g.RUN, "state/runner.lock").open("rb") as handle:
        fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
        log, audit, outcomes, examples, decks = results.run()
        g.require(
            audit["grant"] == "56acd69f08b69ece107e59f850c527271d31b3e53918ffbc313b86a1368555d1"
            and log.head == "0f382d228232d7339c4d63b4dcee52a8b8f9e7c13548e30ad8fc7069973ac142"
            and audit["remaining"] == 0
            and audit["judge_calls"] == 0,
            "Grant or STOP mismatch",
        )
        docs = papers.emit(decks)
        viewer.emit(log, audit, examples)
        tests = challenge.run(log, audit)
        g.require(shadow.run(None) is None, "Unrequested shadow")
        study = shadow.run(log, experimental_w1_shadow=True)
        fcntl.flock(handle, fcntl.LOCK_UN)
    print(
        f"W1.1 closed. {audit['charged']} charges, {audit['valid']} deliveries and {audit['reviewed']} parent reviews. {audit['events']} events and 24 one-use state records verified."
    )
    print(
        "Earlier transport warning remains unidentified. Exact disabled-helper diagnostic accepted at the recorded phase on",
        audit["notices"],
        "valid deliveries.",
    )
    print(
        "Writer actions", audit["action_counts"], "Reader returns", outcomes["reader_submissions"]
    )
    print(
        "Supported gain bounds for three positive works",
        {k: v["support"] for k, v in outcomes["distinct_gain_bounds"].items()},
    )
    print(
        "Reconstructed 16 scene variants including identities and both local reading editions",
        [len(d["cards"]) for d in docs],
    )
    print("Distinct pairs with potential excerpts", tests["location"]["with_witness"])
    print(
        "No automatic change. Scoped research selection",
        study["without"]["choice"],
        "to",
        study["with"]["choice"],
    )


if __name__ == "__main__":
    violations = guard()
    verify()
    if violations:
        raise RuntimeError("Access violation")
    print(
        "PASS. No new requests, worker, network access, writes, personal responses or restricted reads."
    )
