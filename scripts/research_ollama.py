"""Single-machine writer contract. No provider credentials, fallback or remote tags."""

import hashlib
from pathlib import Path

from scripts import local_rewriter as client
from scripts.prose_common import read_json, write_json
from scripts.provisional_seed.revision import VERSION as PROSE_VERSION
from scripts.research_cases import digest

VERSION = "ollama-loopback-v1"
TAGS = (
    "qwen3.5:9b",
    "gemma4:26b-a4b-it-qat",
    "Tohur/natsumura-storytelling-rp-llama-3.1:8b-Q4_K_M",
    "R4C3R/mistral-7b-instruct-v0.3-heretic:q4_k_m",
    "huihui_ai/dolphin3-abliterated:8b-llama3.1-q4_K_M",
)


def contract(tag):
    if tag not in TAGS:
        raise ValueError("Unapproved local Ollama tag")
    name, version = tag.split(":")
    if "/" not in name:
        name = "library/" + name
    path = Path.home() / ".ollama/models/manifests/registry.ollama.ai" / name / version
    if not path.is_file():
        raise ValueError("Missing installed local manifest")
    return dict(
        version=VERSION, tag=tag, digest=hashlib.sha256(path.read_bytes()).hexdigest()
    )


def verify(route):
    tag = route["tag"]
    if (
        route != contract(tag)
        or client.model_digests("ollama/" + tag)["ollama/" + tag] != route["digest"]
    ):
        raise ValueError("Local model identity changed")


def complete(route, model, prompt, settings, mark, audit, timeout):
    if model != "ollama/" + route["tag"] or not prompt.startswith(PROSE_VERSION + "\n"):
        raise ValueError("Unapproved local request")
    verify(route)
    from scripts import research_fact
    structure = research_fact.schema(prompt) if prompt.startswith(research_fact.PREFIX) else None
    text = client.complete(
        model,
        prompt,
        audit=audit,
        timeout=timeout,
        num_predict=None,
        model_digest=route["digest"],
        target_words=settings["words"],
        temperature=settings["temperature"],
        before_send=mark,
        json_schema=structure,
    )
    record = read_json(audit)
    record.update(route=VERSION, payload=digest(prompt), checksum=digest(text))
    write_json(audit, record)
    return text


def valid(route, proof, model, prompt, settings, text):
    return (
        proof.get("route") == VERSION
        and proof["channel"] == "ollama"
        and proof["model"] == route["tag"]
        and model == "ollama/" + route["tag"]
        and proof["model_digest"] == route["digest"]
        and proof["done_reason"] == "stop"
        and proof["generation_options"]["temperature"] == settings["temperature"]
        and proof["payload"] == digest(prompt)
        and proof["checksum"] == digest(text)
        and proof["response_sha256"] == hashlib.sha256(text.encode()).hexdigest()
        and not proof.get("failure_kind")
    )
