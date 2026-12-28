"""Host-owned write-ahead state. Never guess whether an interrupted call was sent."""

import fcntl
import os
from contextlib import contextmanager

from scripts.prose_common import read_json, write_json
from scripts.research_cases import digest, local


@contextmanager
def transaction(root, name, initial):
    root.mkdir(parents=True, exist_ok=True)
    path = local(root, name + ".json")
    with local(root, name + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = read_json(path) if path.exists() else initial
        before = digest(state) if path.exists() else None
        yield state
        if digest(state) != before:
            write_json(path, state)
            with path.open() as f:
                os.fsync(f.fileno())
            fd = os.open(root, os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)


class Pending(RuntimeError):
    pass


class Refused(RuntimeError):
    """A definite rejection, charged to the ceiling, never ambiguous delivery."""


class Ledger:
    def __init__(self, root, campaign, caps, per_arm):
        for limits in (caps, per_arm):
            if set(limits) != {"writer", "judge", "repair", "research"} or any(
                type(n) is not int or n < 0 for n in limits.values()
            ):
                raise ValueError("Invalid limits")
        self.root, self.campaign = root, campaign
        self.config = {"campaign": campaign, "caps": dict(caps), "per_arm": dict(per_arm)}

    def recover_preflights(self):
        """Only under exclusive campaign lock. No dispatched attempt is released."""
        if (self.root / "reservations.json").is_file():
            with transaction(self.root, "reservations", {}) as state:
                if state["config"] != self.config:
                    raise ValueError("Changed campaign budget")
                for key, item in list(state["attempts"].items()):
                    if item["status"] == "preflight":
                        state.setdefault("unsent", []).append(key)
                        del state["attempts"][key]

    def call(
        self,
        arm,
        task,
        stage,
        model,
        settings,
        payload,
        index,
        resource,
        send,
        validate,
        *,
        share_reference=False,
        preflight=False,
    ):
        if (
            arm not in ("base", "challenger")
            or type(index) is not int
            or index < 0
            or resource not in self.config["caps"]
            or not all((model, task, stage))
            or share_reference
            and (stage != "draft-rating" or resource != "judge")
        ):
            raise ValueError("Invalid reservation")
        request = [self.campaign, task, stage, model, settings, digest(payload), index, resource]
        logical = digest([request, arm])
        key = digest(request) if share_reference else logical
        initial = {"config": self.config, "slots": {}, "attempts": {}}
        with transaction(self.root, "reservations", initial) as state:
            if state["config"] != self.config:
                raise ValueError("Changed campaign budget")
            slots, attempts = state["slots"], state["attempts"]
            slot = digest([arm, task, stage, index, resource])
            if slot in slots and slots[slot]["logical"] != logical:
                raise ValueError("Changed in-flight request")
            # These campaigns have a single dispatcher. A saved response may
            # still be reconciled, but a different send must wait for it.
            if key not in attempts or attempts[key]["status"] == "refused":
                if any(a["status"] not in ("verified", "refused") for a in attempts.values()):
                    raise Pending("Unsettled attempt, reconcile before dispatch")
                # Check *before* send, including when a previous ledger was
                # lost. Otherwise a duplicate is detected only after billing.
                replies = {p.stem for p in self.root.glob("?" * 64 + ".json")}
                verified = {k for k, a in attempts.items() if a["status"] == "verified"}
                if replies != verified or any(
                    s["key"] not in attempts and s["key"] not in state.get("unsent", ())
                    for s in slots.values()
                ):
                    raise Pending("Reservation and reply inventory differ")
            if slot not in slots:
                if (
                    sum(s["arm"] == arm and s["resource"] == resource for s in slots.values())
                    >= self.config["per_arm"][resource]
                ):
                    raise ValueError("Arm ceiling")
                slots[slot] = {"arm": arm, "resource": resource, "logical": logical, "key": key}
            while attempts.get(key, {}).get("status") == "refused":
                key = digest([key, "retry"])
            slots[slot]["key"] = key
            new = key not in attempts
            if new:
                if (
                    sum(a["resource"] == resource for a in attempts.values())
                    >= self.config["caps"][resource]
                ):
                    raise ValueError("Physical ceiling")
                attempts[key] = {"resource": resource, "status": "preflight" if preflight else "pending"}
            saved = attempts[key].get("audit")
        path = local(self.root, key + ".json")
        if new:
            def dispatch():
                with transaction(self.root, "reservations", initial) as state:
                    entry = state["attempts"][key]
                    if entry["status"] != "preflight":
                        raise Pending("Already dispatched")
                    entry["status"] = "pending"

            if preflight:
                try:
                    response = send(dispatch)
                    if read_json(self.root / "reservations.json")["attempts"][key]["status"] != "pending":
                        raise Pending("Missing dispatch receipt")
                except BaseException as exc:
                    with transaction(self.root, "reservations", initial) as state:
                        if state["attempts"][key]["status"] == "preflight":
                            state.setdefault("unsent", []).append(key)
                            del state["attempts"][key]
                        elif isinstance(exc, Refused):
                            state["attempts"][key]["status"] = "refused"
                    raise
            else:
                response = send()
            with transaction(self.root, key, {}) as record:
                if record:
                    raise Pending("Unexpected preexisting audit")
                record.update(key=key, response=response, checksum=digest(response))
        if not path.exists():
            raise Pending("Delivery unknown, reconcile before continuing")
        record = read_json(path)
        if (
            record["key"] != key
            or digest(record["response"]) != record["checksum"]
            or saved
            and saved != digest(record)
        ):
            raise ValueError("Invalid audit")
        valid = validate(record["response"])
        if not valid:
            raise ValueError("Rejected reply")
        with transaction(self.root, "reservations", initial) as state:
            state["attempts"][key].update(status="verified", audit=digest(record))
        return record["response"]
