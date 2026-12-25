"""One active foreground watch. Persistent write-ahead receipts across writer changes."""

import os
import re
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

from harness2.core.proposer import ProposerError

from scripts import research_ollama as ollama
from scripts import research_roles as roles
from scripts import writer_providers as api
from scripts.prose_common import read_json, write_json
from scripts.research_cases import digest, local
from scripts.research_evidence import CAMPAIGNS
from scripts.research_ledger import Ledger, Pending, Refused, transaction
from scripts.research_pilot_local import headroom
from scripts.research_transport import Pause, Transport

CUTOVER = "2026-12-26"
EXTERNAL = (api.LIGHTNING, *api.CLINE_FREE)
LOCAL = tuple("ollama/" + ollama.TAGS[i] for i in (2, 3, 4, 0))
BUCKETS = ("local", "nvidia", "cline", "codex")


def today():
    return datetime.now(timezone.utc).date().isoformat()


def credential_present(model):
    if model not in EXTERNAL:
        return False
    return bool(os.environ.get("NVIDIA_API_KEY" if model == api.LIGHTNING else "CLINE_API_KEY"))


def checked(record):
    if "receipt" not in record or digest(record["content"]) != record["receipt"]:
        raise Pause("integrity")
    return record["content"]


def seal(value):
    return {"content": value, "receipt": digest(value)}


def old_usage(day):
    path = local(CAMPAIGNS, "_daily/" + day + ".json")
    if not path.exists():
        return 0
    record = read_json(path)
    if (
        record.get("limit") != 10
        or not isinstance(record["ids"], list)
        or len(set(record["ids"])) != len(record["ids"])
    ):
        raise Pause("integrity")
    return len(record["ids"])


def available(root, day):
    path = local(root, "_daily_nvidia/" + day + ".json")
    current = checked(read_json(path)) if path.exists() else {}
    return 10 - old_usage(day) - len(current)


def external_gate(root, model):
    if (
        model not in EXTERNAL
        or today() < CUTOVER
        or model in read_json(local(CAMPAIGNS, "writer-holds.json"))
    ):
        raise Pause("route")
    if model == api.LIGHTNING and available(root, today()) <= 0:
        raise Pause("daily")
    if not credential_present(model):
        raise Pause("credential")


def select(root, now, rotation, cooldowns, offer=api.research_offer):
    """At the UTC handoff try Lightning first. Never infer to probe a route."""
    if now.tzinfo is None:
        raise ValueError("UTC required")
    day = now.astimezone(timezone.utc).date().isoformat()
    results = {}
    if day >= CUTOVER:
        for model in EXTERNAL:
            if cooldowns.get(model, 0) > now.timestamp():
                results[model] = "cooldown"
                continue
            try:
                if model in read_json(local(CAMPAIGNS, "writer-holds.json")):
                    results[model] = "held"
                    continue
                if model == api.LIGHTNING and available(root, day) <= 0:
                    results[model] = "daily"
                    continue
                has_key = credential_present(model)
                if has_key or model == api.LIGHTNING:
                    route = offer(model)
                    verify_offer(route, model)
                    results[model] = dict(
                        offer=route["offer_digest"], expires=route["expires_at"], ready=has_key
                    )
                    if has_key:
                        return model, results
                else:
                    results[model] = "credential_absent"
            except (api.RouteBlocked, OSError, ValueError, KeyError, TypeError):
                results[model] = "offer_unverified"
            cooldowns[model] = int(now.timestamp()) + 2700
    return LOCAL[rotation % len(LOCAL)], results


def verify_offer(route, model):
    name = model.split("/", 1)[1]
    origin, end = (
        ("nvidia", "https://integrate.api.nvidia.com/v1")
        if model == api.LIGHTNING
        else ("cline", api.CLINE_ROOT)
    )
    if (
        model not in EXTERNAL
        or route["zero_cost"] is not True
        or route["model_id"] != name
        or route["upstream"] != origin
        or route["endpoint"] != end + "/chat/completions"
        or route["purposes"] != ["research-prose"]
        or not route["pricing_page_sha256"]
        or not route["offer_digest"]
        or not route["revision"]
        or not datetime.fromisoformat(route["verified_at"])
        <= datetime.now(timezone.utc)
        < datetime.fromisoformat(route["expires_at"])
    ):
        raise api.RouteBlocked("Unverified watch route")


def reserve(root, bucket, slot, request):
    if bucket not in BUCKETS:
        raise Pause("route")
    day = today()
    folder = local(root, "_daily_" + bucket)
    with transaction(folder, day, seal({})) as record:
        items = checked(record)
        if slot in items:
            raise Pending("Already reserved")
        if bucket == "nvidia" and (day < CUTOVER or old_usage(day) + len(items) >= 10):
            raise Pause("daily")
        items[slot] = dict(request, status="pending", started=time.time())
        record.update(seal(items))
    return folder, day


def settle(location, slot, status, proof):
    folder, day = location
    with transaction(folder, day, {}) as record:
        items = checked(record)
        if items[slot]["status"] != "pending" or status not in ("verified", "refused"):
            raise Pause("integrity")
        items[slot].update(status=status, finished=time.time(), proof=digest(proof))
        record.update(seal(items))


def journal(root):
    all_items = {}
    for k in BUCKETS:
        for path in local(root, "_daily_" + k).glob("*.json"):
            entries = checked(read_json(path))
            if set(entries) & set(all_items):
                raise Pause("integrity")
            all_items.update(entries)
    return all_items


def external_call(root, model, payload, settings, mark, audit, timeout):
    """No credential handling in the supervisor. Only the existing authenticated client sends prose."""
    external_gate(root, model)
    info = api.research_offer(model)
    verify_offer(info, model)
    info["approved_payloads"] = [api.fingerprint(["", payload])]
    write_json(audit.with_suffix(".offer.json"), info)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "authorized.json"
        write_json(path, {model: info})
        old = os.environ.get("NOVEL_PROSE_VERIFIED_ROUTES")
        os.environ["NOVEL_PROSE_VERIFIED_ROUTES"] = str(path)
        try:
            result = api.external_complete(
                model,
                payload,
                purpose="research-prose",
                before_send=mark,
                temperature=settings["temperature"],
                target_words=settings["words"],
                timeout=timeout,
                audit=audit,
            )
        finally:
            if old is None:
                os.environ.pop("NOVEL_PROSE_VERIFIED_ROUTES", None)
            else:
                os.environ["NOVEL_PROSE_VERIFIED_ROUTES"] = old
    proof = read_json(audit)
    if proof.get("cost_status") != "reported_zero":
        raise api.ChargeReported("Unknown charge")
    write_json(audit, proof | dict(payload=digest(payload), checksum=digest(result)))
    return result


def confirmed(proof, model, settings, payload, text):
    return (
        model in EXTERNAL
        and proof.get("cost_status") == "reported_zero"
        and proof["finish_reason"] == "stop"
        and proof["model"] == model.split("/", 1)[1]
        and proof["temperature"] == settings["temperature"]
        and proof["purpose"] == "research-prose"
        and proof["payload"] == digest(payload)
        and proof["checksum"] == digest(text)
    )


class WatchTransport(Transport):
    """Reuse the sealed ledger, judge adapter and writer bounds with a watch-specific authority."""

    def __init__(self, root, contract, deadline):
        self.root, self.config, self.deadline = root, contract, deadline
        self.simulator = None
        if not contract.get("watch") or contract["offline"] or len(contract["writers"]) != 1:
            raise ValueError("Live watch contract required")
        self.authority = root.parent.parent
        self.daily_folder = self.authority
        self.ollama = contract.get("ollama")
        self.writer = contract["writers"][0]
        self.sprint = contract.get("sprint")
        if self.sprint is not None:
            if (
                self.sprint != roles.SPRINT
                or self.authority.name != roles.SPRINT
                or self.ollama
                or self.writer != roles.TERRA
                or contract["judge"] != roles.ASTRA
            ):
                raise ValueError("Invalid temporary campaign")
            self.model = roles.ASTRA
        elif self.writer in LOCAL:
            if self.ollama != ollama.contract(self.writer.split("/", 1)[1]):
                raise ValueError("Local model mismatch")
        elif self.writer not in EXTERNAL or self.ollama:
            raise ValueError("Writer not eligible")
        caps = contract["caps"] | {"repair": 0}
        self.ledger = Ledger(local(root, "attempts"), digest(contract), caps, caps)
        self.arm = "base"
        self.stopping = False
        self.publish = lambda: None

    def check(self):
        seconds = super().check()
        if (self.authority / "STOP").exists():
            raise Pause("operator")
        if headroom() < 6:
            raise Pause("memory")
        return seconds

    def research(self, stage, prompt):
        model, _ = roles.spec("research", stage, sprint=self.sprint)
        return self.request("research", stage, model, {}, prompt)

    def write(self, task, recipe, prompt, words, index):
        if (
            task not in self.config["watch"]["tasks"]
            or recipe["writer"] != self.writer
            or recipe["calls"] not in (1, 2)
            or index not in range(recipe["calls"])
        ):
            raise ValueError("Writer scope")
        if self.sprint:
            from scripts.research_sprint import writer_prompt

            prompt = writer_prompt(prompt)
        return self.request(
            "writer",
            "prose-" + digest(task),
            self.writer,
            dict(temperature=recipe["temperature"], words=words, recipe=digest(recipe)),
            prompt,
            index,
        )

    def request(self, resource, stage, model, settings, payload, index=0):
        seconds = self.check()
        if self.dispatch_counts()["in_flight_reservations"]:
            raise Pending("Unresolved reservation")
        if self.sprint:
            expected, effort = roles.spec(resource, stage, sprint=self.sprint)
            if model != expected or (
                resource == "writer"
                and (
                    index not in (0, 1)
                    or stage not in {"prose-" + digest(t) for t in self.config["watch"]["tasks"]}
                )
            ):
                raise ValueError("Sprint role mismatch")
            settings = settings | dict(role=stage, reasoning_effort=effort)
            bucket = "codex"
        elif resource == "writer":
            if (
                model != self.writer
                or not stage.startswith("prose-")
                or index not in (0, 1)
                or not 0.2 <= settings["temperature"] <= 0.9
            ):
                raise ValueError("Invalid writer request")
            bucket = "local" if self.ollama else model.split("/", 1)[0]
        else:
            expected, effort = roles.spec(resource, stage)
            if expected != model:
                raise ValueError("Unapproved role model")
            settings = dict(reasoning_effort=effort, role=stage)
            bucket = "codex"
        task = digest([self.round, self.arm, stage])
        arm = "base" if self.arm == "base" else "challenger"
        campaign = digest(self.config)
        slot = digest([[campaign, task, stage, model, settings, digest(payload), index, resource], arm])
        audit = local(self.root, "audit/" + slot + ".json")
        where = None
        rejected = None

        def send(dispatch):
            nonlocal where, rejected
            self.check()
            if audit.exists():
                raise Pending("Already issued")

            def mark():
                nonlocal where
                self.check()
                if bucket in ("nvidia", "cline"):
                    external_gate(self.authority, model)
                where = reserve(
                    self.authority,
                    bucket,
                    slot,
                    dict(
                        campaign=self.config["campaign"],
                        arm=self.arm,
                        role=stage,
                        resource=resource,
                        model=model,
                        settings=settings,
                        index=index,
                        prompt=digest(payload),
                    ),
                )
                dispatch()
                self.publish()

            try:
                if self.sprint:
                    mark()
                    return roles.invoke(
                        resource, stage, payload, audit, min(self.check(), 900), sprint=self.sprint
                    )
                if resource != "writer":
                    mark()
                    return roles.invoke(resource, stage, payload, audit, min(seconds, 900))
                if self.ollama:
                    return ollama.complete(
                        self.ollama, model, payload, settings, mark, audit, min(seconds, 1200)
                    )
                return external_call(
                    self.authority, model, payload, settings, mark, audit, min(180, seconds)
                )
            except api.ChargeReported:
                raise
            except (ValueError, OSError, ProposerError) as error:
                if where is None:
                    raise Pause("route") from None
                proof = read_json(audit) if audit.exists() else {}
                if (
                    bucket == "codex"
                    and proof.get("returncode")
                    and re.search(r"quota|usage limit|rate limit|\b429\b", str(error), re.I)
                ):
                    rejected = "quota"
                elif self.sprint and proof.get("terminal") == "timeout":
                    rejected = "timeout"
                elif bucket in ("nvidia", "cline") and proof.get("http_status") in (401, 403, 404, 429):
                    rejected = "provider_refused"
                elif (
                    bucket == "local"
                    and proof.get("truncated") is True
                    and proof.get("done_reason") == "length"
                    and proof.get("model_digest") == self.ollama["digest"]
                    and proof.get("model") == self.ollama["tag"]
                    and proof.get("provider_invoked") is True
                ):
                    rejected = "truncated"
                elif bucket != "local" and proof.get("cost_status") == "unknown":
                    raise api.ChargeReported("Unknown charge") from None
                else:
                    raise Pending("Unverified delivery") from None
                raise Refused(rejected) from None

        def valid(reply):
            proof = read_json(audit)
            if self.sprint:
                return roles.valid(proof, resource, stage, payload, reply, sprint=self.sprint)
            if resource != "writer":
                return roles.valid(proof, resource, stage, payload, reply)
            if self.ollama:
                return ollama.valid(self.ollama, proof, model, payload, settings, reply)
            return confirmed(proof, model, settings, payload, reply)

        try:
            result = self.ledger.call(
                arm, task, stage, model, settings, payload, index, resource, send, valid, preflight=True
            )
        except Refused:
            settle(where, slot, "refused", read_json(audit))
            self.publish()
            if rejected == "truncated":
                from scripts.research_editor import EditorError

                raise EditorError(index + 1, "terminal_length") from None
            raise Pause(rejected) from None
        except ValueError as exc:
            if "ceiling" in str(exc):
                raise Pause("budget") from None
            raise
        if where:
            settle(where, slot, "verified", read_json(audit))
        self.publish()
        if self.sprint and read_json(audit).get("quota_warning"):
            raise Pause("quota")
        return result
