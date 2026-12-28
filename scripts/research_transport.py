"""Continuous research authority. Every inference attempt crosses this host boundary."""

import collections
import os
import re
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from harness2.core.proposer import ProposerError

from scripts import candidate_isolation
from scripts import writer_providers as provider
from scripts.prose_common import read_json, write_json
from scripts.research_cases import digest, local
from scripts.research_ledger import Ledger, Pending, Refused, transaction
from scripts.story_contract import JUDGE


class Pause(Exception):
    """Only safe reason codes may reach public state."""


class Transport:
    # Only the separately bound A1 transport can put an isolated Sol attempt
    # in the writer ledger. No selection via ordinary model names or CLI flags.
    attributed = False

    def __init__(self, root, contract, deadline, simulator=None):
        from scripts.research_v3 import authority
        if ("review_profile" in contract) != self.attributed:
            raise ValueError("Wrong transport for review profile")
        self.authority = authority(root, contract)
        self.root, self.config, self.deadline, self.simulator = root, contract, deadline, simulator
        if contract["offline"] != (simulator is not None):
            raise ValueError("Mixed transport")
        caps = contract["caps"] | {"repair": 0}
        self.ledger = Ledger(local(root, "attempts"), digest(contract), caps, caps)
        self.ledger.recover_preflights()
        self.arm = "base"
        self.publish = lambda: None
        self.stopping = False
        self.ollama = contract.get("ollama")
        self.daily_folder = local(self.authority, "_daily_local" if self.ollama else "_daily")
        if contract.get("study") in ("rd-v3", "rd-v4") and (simulator or not self.ollama):
            raise ValueError("Only local loopback allowed")
        self.credential = None if simulator or self.ollama or self.attributed else os.environ.pop("NVIDIA_API_KEY", None)
        if self.attributed:
            self.daily_folder = local(self.authority, "_daily_sol")

    def usage(self):
        p = self.ledger.root / "reservations.json"
        attempts = read_json(p)["attempts"] if p.exists() else {}
        return dict(collections.Counter(a["resource"] for a in attempts.values()))

    def dispatch_counts(self):
        path = self.ledger.root / "reservations.json"
        items = read_json(path)["attempts"].values() if path.exists() else []
        states = collections.Counter(a["status"] for a in items)
        return dict(
            in_flight_reservations=states["preflight"] + states["pending"],
            preflight=states["preflight"],
            delivery_pending=states["pending"],
            completed_dispatches=states["verified"] + states["refused"],
            verified_dispatches=states["verified"],
            refused_dispatches=states["refused"],
        )

    def check(self):
        if self.stopping or (self.root / "STOP").exists():
            raise Pause("operator")
        seconds = int(self.deadline - time.time())
        if seconds < 1:
            raise Pause("wall")
        return seconds

    def reserve_study(self, key, resource):
        from scripts import research_rd3, research_rd4
        limits = research_rd4.LIMITS if self.config["study"] == "rd-v4" else research_rd3.LIMITS
        research_rd3.reserve(self.daily_folder, self.config["campaign"], key, resource, limits=limits)

    def reserve_day(self, key):
        if self.config.get("study") in ("rd-v3", "rd-v4"):
            return self.reserve_study(key, "writer")
        today = datetime.now(timezone.utc).date().isoformat()
        folder = self.root if self.simulator else self.daily_folder
        with transaction(folder, today, {"ids": [], "limit": self.config["daily"]}) as state:
            if state["limit"] != self.config["daily"] or (
                key not in state["ids"] and len(state["ids"]) >= state["limit"]
            ):
                raise Pause("daily")
            if key in state["ids"]:
                # Dispatch only occurs after the ledger's durable pending marker.
                # Crash in the gap means this daily slot was reserved but unused.
                return
            state["ids"].append(key)

    def request(self, resource, stage, model, settings, payload, index=0):
        self.check()
        if self.config.get("pilot"):
            from scripts.research_pilot_local import check
            check(self)
        if self.config.get("study") == "rd-v4":
            from scripts.research_rd4 import LIMITS
            usage = self.usage()
            if usage.get("writer", 0) >= LIMITS["writer"] or (
                    usage.get("research", 0) + usage.get("judge", 0) >= LIMITS["codex"]):
                raise Pause("budget")
        arm = self.arm
        task = digest([self.round, arm, stage])
        slot = digest([task, index, resource])
        audit = local(self.root, "audit/" + slot + ".json")

        def send(dispatch):
            self.check()
            self.publish()
            if resource == "writer" and not self.attributed:
                dispatched = False

                def mark():
                    nonlocal dispatched
                    self.check()
                    self.reserve_day(digest([self.config["campaign"], slot]))
                    dispatch()
                    dispatched = True

                if self.simulator:
                    mark()
                    return self.simulator(stage, payload, settings)
                if self.ollama:
                    from scripts import research_ollama
                    try:
                        return research_ollama.complete(self.ollama, model, payload, settings, mark,
                                                        audit, min(self.check(), 300))
                    except (OSError, ValueError, ProposerError) as exc:
                        if not audit.exists():
                            write_json(audit, dict(channel="ollama", failure_kind=type(exc).__name__,
                                                   provider_invoked=dispatched))
                        raise Pause("delivery" if dispatched else "route") from None
                try:
                    if not self.credential or not self.credential.startswith("nvapi-"):
                        raise Pause("credential")
                    route = provider.research_offer(model)
                    route.update(approved_payloads=[provider.fingerprint(["", payload])])
                    write_json(audit.with_suffix(".offer.json"), route)
                    with tempfile.TemporaryDirectory() as tmp:
                        path = Path(tmp) / "route.json"
                        write_json(path, {model: route})
                        with patch.dict(
                            os.environ,
                            NOVEL_PROSE_VERIFIED_ROUTES=str(path),
                            NVIDIA_API_KEY=self.credential,
                        ):
                            return provider.external_complete(
                                model,
                                payload,
                                purpose="research-prose",
                                before_send=mark,
                                temperature=settings["temperature"],
                                target_words=settings["words"],
                                timeout=min(self.check(), 180),
                                audit=audit,
                            )
                except (OSError, ValueError, KeyError) as e:
                    # A dispatched failure is never auto-replayed, even on resume.
                    if audit.exists():
                        status = read_json(audit)
                        reason = (
                            "unavailable"
                            if status.get("http_status") == 404 or status.get("error_kind") == "timeout"
                            else "delivery"
                        )
                        if reason == "unavailable":
                            with transaction(self.authority, "writer-holds", {}) as held:
                                held[model] = reason
                        raise Pause(reason) from e
                    raise Pause("delivery" if dispatched else "route") from e
            # Quota failures retain their original audit when a fresh attempt is reserved.
            if audit.exists():
                previous = read_json(audit)
                if previous.get("returncode") == 0:
                    raise Pending("Unreconciled CLI audit")
                audit.rename(audit.with_suffix(f".refused-{self.usage().get(resource, 0)}.json"))
            self.check()
            if self.config.get("study") in ("rd-v3", "rd-v4"):
                self.reserve_study(digest([self.config["campaign"],slot]), resource)
            if resource == "writer":
                self.reserve_day(digest([self.config["campaign"], slot]))
            dispatch()
            if self.simulator:
                return self.simulator(stage, payload, settings)
            try:
                with tempfile.TemporaryDirectory() as tmp:
                    return candidate_isolation.codex_isolated(
                        JUDGE,
                        payload,
                        candidate=Path(tmp),
                        sources={},
                        audit=audit,
                        edit=False,
                        timeout=min(self.check(), 300),
                        retry_quota=False,
                    )
            except ProposerError as e:
                if re.search(r"quota|usage limit|rate limit|\b429\b", str(e), re.I):
                    raise Refused("quota") from None
                raise Pause("codex") from None

        def valid(text):
            if not isinstance(text, str) or not text.strip():
                return False
            if self.simulator:
                return True
            proof = read_json(audit)
            if resource == "writer" and not self.attributed:
                if self.ollama:
                    from scripts.research_ollama import valid
                    return valid(self.ollama, proof, model, payload, settings, text)
                return (
                    proof["finish_reason"] == "stop"
                    and proof["model"] == model.split("/", 1)[1]
                    and proof["temperature"] == settings["temperature"]
                    and proof["purpose"] == "research-prose"
                    and proof["cost_status"] in ("reported_zero", "unknown")
                )
            return (
                proof["returncode"] == 0
                and proof["answer"] == text
                and proof["channel"] + "/" + proof["model"] == JUDGE
                and (not self.attributed or proof.get("reasoning_effort") == "medium")
            )

        try:
            result = self.ledger.call(
                "base" if arm == "base" else "challenger",
                task,
                stage,
                model,
                settings,
                payload,
                index,
                resource,
                send,
                valid,
                preflight=True,
            )
        except ValueError as exc:
            if "ceiling" in str(exc):
                raise Pause("budget") from None
            raise
        self.publish()
        return result

    def research(self, stage, prompt):
        return self.request("research", stage, JUDGE, {}, prompt)

    model = JUDGE

    def call(self, prompt, context, label):
        if context is not None or not label.endswith(("-json-1", "-json-2", "-json-3")):
            raise ValueError("Unapproved judging channel")
        stage = ("rating" if label.startswith("independent-") else "fidelity") + "-" + digest(label)
        return SimpleNamespace(text=self.request("judge", stage, self.model, {}, prompt, int(label[-1])))

    def write(self, task, recipe, prompt, words, index):
        if (
            not task.startswith("dev/")
            or recipe["writer"] not in self.config["writers"]
            or index not in range(recipe["calls"])
        ):
            raise ValueError("Writer scope")
        if not self.simulator and not self.ollama and not self.attributed:
            path = local(self.authority, "writer-holds.json")
            if path.exists() and recipe["writer"] in read_json(path):
                raise Pause("unavailable")
        return self.request(
            "writer",
            "prose-" + digest(task),
            recipe["writer"],
            {"reasoning_effort": "medium", "words": words, "recipe": digest(recipe)}
            if self.attributed else {"temperature": recipe["temperature"], "words": words, "recipe": digest(recipe)},
            prompt,
            index,
        )
