"""Explicit one-shot synthetic writer access only. No benchmark, judging or retry path."""

import getpass
import os
import tempfile
from pathlib import Path
from unittest.mock import patch

from scripts import writer_providers as providers
from scripts.prose_common import read_json, write_json
from scripts.research_cases import digest
from scripts.research_evidence import CAMPAIGNS
from scripts.research_ledger import transaction
from scripts.research_split import BASE
from scripts.provisional_seed.revision import VERSION

ROOT = BASE / "synthetic-access"
PROMPT = (
    VERSION
    + """
Write two short sentences of original fiction. A baker named Nella hears a tram bell and closes the shop window. Reply with story prose only."""
)


def require_probe(model):
    if model == providers.LIGHTNING:
        return
    if model not in providers.RESEARCH_WRITERS:
        raise ValueError("Unknown writer")
    path = ROOT / digest(model)
    state = read_json(path / "access.json")
    audit = read_json(path / "response.json")
    offer = read_json(path / "response.pricing.json")
    if (
        state.get("success") is not True
        or state["receipt"] != digest([audit, offer, PROMPT, state["prose"]])
        or audit["finish_reason"] != "stop"
        or audit["model"] != model.split("/", 1)[1]
        or not offer["zero_cost"]
        or audit["cost_status"] not in ("reported_zero", "unknown")
    ):
        raise ValueError("Missing verified synthetic access")


def check(model, credential):
    if model not in providers.RESEARCH_WRITERS[1:]:
        raise ValueError("Synthetic probe scope")
    root = ROOT / digest(model)
    with transaction(root, "access", {}) as state:
        if state:
            raise ValueError("Probe already reserved")
        holds = CAMPAIGNS / "writer-holds.json"
        if holds.exists() and model in read_json(holds):
            raise ValueError("Unavailable route")
        route = providers.research_offer(model)
        route["approved_payloads"] = [providers.fingerprint(["", PROMPT])]
        state.update(model=model, approved=route, prompt=PROMPT, success=False)

    def mark():
        with transaction(root, "access", {}) as state:
            if state.get("dispatched"):
                raise ValueError("Duplicate access")
            state.update(dispatched=True)

    try:
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "routes.json"
            write_json(path, {model: route})
            with patch.dict(os.environ, NVIDIA_API_KEY=credential, NOVEL_PROSE_VERIFIED_ROUTES=str(path)):
                text = providers.external_complete(
                    model,
                    PROMPT,
                    purpose="research-prose",
                    target_words=40,
                    temperature=0.9,
                    timeout=90,
                    audit=root / "response.json",
                    before_send=mark,
                )
    except providers.RouteBlocked:
        if read_json(root / "access.json").get("dispatched"):
            with transaction(CAMPAIGNS, "writer-holds", {}) as holds:
                holds[model] = "synthetic access failed"
        raise
    audit = read_json(root / "response.json")
    offer = read_json(root / "response.pricing.json")
    if not (5 <= len(text.split()) <= 130 and "Nella" in text and "bell" in text.lower()):
        raise ValueError("Probe prose invalid")
    with transaction(root, "access", {}) as state:
        state.update(success=True, prose=text, receipt=digest([audit, offer, PROMPT, text]))
    require_probe(model)
    print(model, "verified", audit["cost_status"], len(text.split()), flush=True)


if __name__ == "__main__":
    key = getpass.getpass("NVIDIA synthetic writer credential: ")
    if not key.startswith("nvapi-"):
        raise ValueError("Missing key")
    for model in providers.RESEARCH_WRITERS[1:]:
        try:
            check(model, key)
        except (providers.RouteBlocked, ValueError, OSError) as e:
            print(model, type(e).__name__, str(e)[:120], flush=True)
