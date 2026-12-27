"""Transport-free, memory-only accounting and complete finite stopping audit."""

from collections import Counter
from itertools import product

from scripts.main4 import forms as f
from scripts.main4_redesign import embedding, grant
from scripts.main4_redesign import judgment as j
from scripts.main4_redesign.common import check, data, encode, freeze, require, sha

LABELS = ("B", "C", "equal", "unknown")


class Trial:
    """Does not implement a launch or an authority change."""

    def __init__(self, *, simulated_cap=0):
        require(type(simulated_cap) is int and 0 <= simulated_cap <= 24, "Paper ceiling")
        check()
        plan = data(embedding.PROPOSAL)
        self.order = []
        roster = {}
        forms = embedding.designs(enrollment=True)
        for task in plan["templates"]:
            packet = data(task["file"])
            i = len(self.order)
            key = task["packet_digest"]
            require(
                task["position"] == i + 1
                and task["source"] == embedding.ORDER[i // 4]
                and task["smoke"] == (i < 4)
                and task["role"] == ("review" if i % 4 < 2 else "pair")
                and key == j.token(packet)
                and packet == forms[task["source"]]["packets"][i % 4],
                "Plan exposure or tamper",
            )
            self.order.append((key, packet))
            roster[key] = ("E", "check" if i % 4 < 2 else "read", sha(encode(packet)))
        require(
            len(roster) == len(self.order) == 24
            and not plan["active"]
            and plan["authorization"] == 0,
            "Extra permission",
        )
        self.mock = f.Simulation(roster, simulated_cap)
        self.results = []

    def reserve(self, key, packet, **route):
        check()
        i = len(self.mock.rows)
        require(
            i < len(self.order) and self.order[i] == (key, packet) and len(self.results) == i // 4,
            "Reordered, unregistered or unresolved study",
        )
        self.mock.reserve(key, packet, **route)

    def settle(self, key, status):
        self.mock.settle(key, status)

    def close_unit(self, outcome):
        rows = self.mock.rows
        require(
            outcome in LABELS
            and not self.mock.stop
            and len(rows) == 4 * (len(self.results) + 1)
            and all(r["state"] == "ok" for r in rows),
            "Incomplete assignment",
        )
        self.results.append(outcome)
        if len(self.results) == len(embedding.ORDER) or not grant.maximum_remaining(self.results):
            self.mock.stop = True


def exhaust():
    """Independent suffix oracle uses actual grant.decision for all 4**6 final outcomes."""
    attainable = set()
    finals = Counter()
    distribution = Counter()
    order = embedding.ORDER
    n = len(order)
    for outcomes in product(LABELS, repeat=n):
        records = {
            k: {"raw": v, "invalid": False, "unsafe": False, "credit": v, "exercised": True}
            for k, v in zip(order, outcomes, strict=True)
        }
        result = grant.decision(records)
        positive = [side for side in ("B", "C") if result[side]["new_study_only"]]
        require(len(positive) <= 1, "Conflicting request")
        if positive:
            side = positive[0]
            require(
                result[side]["positive_after_one_omitted"]
                and outcomes.count(side) >= 4
                and any(
                    v == side and k in ("01", "02", "03")
                    for k, v in zip(order, outcomes, strict=True)
                )
                and any(
                    v == side and k in ("04", "05") for k, v in zip(order, outcomes, strict=True)
                ),
                "Insufficient breadth",
            )
            for m in range(n + 1):
                attainable.add(outcomes[:m])
        finals[positive[0] if positive else "hold"] += 1
        halt = next((m for m in range(1, n) if not grant.maximum_remaining(outcomes[:m])), n)
        distribution[4 * halt] += 1
    checked = 0
    for m in range(n + 1):
        for seq in product(LABELS, repeat=m):
            require(grant.maximum_remaining(seq) == (seq in attainable), "Stopping bug")
            checked += 1
    return {
        "prefixes": checked,
        "terminals": dict(finals),
        "attempt_ceiling_by_path": dict(distribution),
        "interpretation": "Exhaustive software states. No probability weights.",
    }


def rehearsal():
    cases = {}
    for label, plan in (
        ("B", ["B"] * 6),
        ("C", ["C"] * 6),
        ("all_ties", ["equal"] * 6),
        ("split", ["unknown"] * 6),
        ("only_voice_and_implication", ["equal", "B", "equal", "B", "B", "B"]),
    ):
        trial = Trial(simulated_cap=24)
        for i, symbol in enumerate(plan):
            if trial.mock.stop:
                break
            for key, packet in trial.order[i * 4 : 4 * i + 4]:
                trial.reserve(key, packet)
                trial.settle(key, "ok")
            trial.close_unit(symbol)
        require(trial.mock.stop, "Unclosed")
        cases[label] = {
            "completed": len(trial.mock.rows),
            "outcomes": trial.results,
            "remaining": 6 - len(trial.results),
        }
    for state in ("denied", "timeout", "quota", "invalid", "mismatch", "unsafe", "ambiguous"):
        trial = Trial(simulated_cap=24)
        key, packet = trial.order[0]
        trial.reserve(key, packet)
        trial.settle(key, state)
        require(trial.mock.stop and len(trial.mock.rows) == 1, "Uncharged failure")
        cases[state] = {"charged_in_simulation": len(trial.mock.rows), "subsequent": 0}
    return cases


def execute(verify=False):
    check()
    report = {
        "source": "Memory-only reservations and artificial outcomes",
        "states": exhaust(),
        "stress": rehearsal(),
        "actual_authorization": 0,
        "actual_reservations": 0,
        "actual_charges": 0,
        "transport": False,
    }
    freeze("checks/grant-dryrun.json", report, verify)
    return report


if __name__ == "__main__":
    print(execute())
