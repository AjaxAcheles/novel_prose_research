"""Host-side writer selection and authorization. External text requires route-specific evidence."""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit
from urllib.error import URLError
from urllib.request import Request, ProxyHandler, HTTPRedirectHandler, build_opener

from scripts import local_rewriter
from scripts.prose_common import read_json, write_json


LIGHTNING = "nvidia/nvidia/nemotron-3.5-lightning-30b-a3b"
FREE_PAGE = "https://build.nvidia.com/" + LIGHTNING.split("/", 1)[1]


class ChargeReported(Exception):
    """Fatal across all cells, including streamed responses."""


def check_cost(data, *, nvidia=False):
    """Missing billing information is unknown. A charge aborts the entire run."""
    from decimal import Decimal, InvalidOperation
    seen = False

    def visit(value, billing=False):
        nonlocal seen
        if billing and isinstance(value, (dict, list)) and not value:
            raise ChargeReported("Invalid empty billing value")
        if isinstance(value, dict):
            for name, part in value.items():
                key = name.lower()
                if nvidia and key in ("provider", "upstream_provider") and part and str(part).lower() != "nvidia":
                    raise RouteBlocked("Unexpected upstream provider")
                visit(part, billing or "cost" in key or "charge" in key
                      or key in ("price", "amount_billed", "amount_due", "billed_amount"))
        elif isinstance(value, list):
            for item in value:
                visit(item, billing)
        elif billing:
            try:
                if not isinstance(value, bool) and Decimal(str(value)).is_zero():
                    seen = True
                    return
            except InvalidOperation:
                pass
            raise ChargeReported("Provider reported nonzero or invalid cost. Stop all dispatch.")
    visit(data)
    return seen


RESEARCH_WRITERS = (LIGHTNING, "nvidia/nvidia/nemotron-3.5-super-vl-120b-a12b", "nvidia/nvidia/nemotron-3.5-bolt-e4b")
CLINE_FREE = ("cline/z-ai/glm-5.3:free", "cline/google/gemma-4-26b-a4b-it:free")
CLINE_ROOT = "https://api.cline.bot/api/v1"
UNAVAILABLE = {"nvidia/nvidia/nemotron-3-ultra-550b-a55b": "404",
               "nvidia/moonshotai/kimi-k3.1-pro": "timeout", "nvidia/minimaxai/minimax-m3.1-flash": "timeout"}


def cline_offer(model):
    """Require a fixed free ID in both public catalogs and explicit, all-zero pricing."""
    from datetime import timedelta

    if model not in CLINE_FREE:
        raise RouteBlocked("Not a pinned free writer")
    name = model.split("/", 1)[1]
    opener = build_opener(ProxyHandler({}), NoRedirect())

    def catalog(path):
        with opener.open(CLINE_ROOT + path, timeout=25) as response:
            raw = response.read(16_000_001)
        if len(raw) > 16_000_000:
            raise RouteBlocked("Incomplete pricing catalog")
        items = [r for r in json.loads(raw)["data"] if r["id"] == name]
        if len(items) != 1:
            raise RouteBlocked("Missing or duplicate free offer")
        return items[0], hashlib.sha256(raw).hexdigest()

    model_info, _ = catalog("/models")
    offer, page_hash = catalog("/ai/cline/models")
    pricing = offer.get("pricing")
    if (model_info.get("owned_by") != name.split("/")[0] or not model_info.get("created")
            or model_info["created"] != offer.get("created") or offer.get("expiration_date")
            or not isinstance(pricing, dict) or not {"prompt", "completion"} <= pricing.keys()):
        raise RouteBlocked("Unverified free offer")
    try:
        if not check_cost({"price": pricing}):
            raise RouteBlocked("Missing price")
    except ChargeReported:
        raise RouteBlocked("Free offer has a nonzero or invalid price") from None
    now = datetime.now(timezone.utc)
    return dict(offer_digest=fingerprint([name, pricing, model_info["created"]]),
                pricing_page_sha256=page_hash, revision=fingerprint(model_info),
                terms=CLINE_ROOT + "/ai/cline/models", endpoint=CLINE_ROOT + "/chat/completions",
                upstream="cline", model_id=name, key_env="CLINE_API_KEY", purposes=["research-prose"],
                zero_cost=True, training_retention_accepted=True,
                retention="Writing requests only, per CONTROLLED_REWRITE_RUNBOOK",
                verified_at=now.isoformat(), expires_at=(now+timedelta(minutes=5)).isoformat())


def research_offer(model):
    """Public read-only verification, no key or inference. Never substitute another model."""
    if model in CLINE_FREE:
        return cline_offer(model)
    if model not in RESEARCH_WRITERS:
        raise RouteBlocked("Unavailable research writer")
    opener = build_opener(ProxyHandler({}), NoRedirect())
    root = "https://integrate.api.nvidia.com/v1"
    name = model.split("/", 1)[1]
    with opener.open(root + "/models", timeout=30) as res:
        entries = [x for x in json.load(res)["data"] if x["id"] == name]
    if len(entries) != 1 or entries[0]["owned_by"] != "nvidia":
        raise RouteBlocked("Unverified model ownership")
    url = "https://build.nvidia.com/" + name
    with opener.open(url, timeout=45) as res:
        page = res.read(2_000_001)
    if len(page) > 2_000_000:
        raise RouteBlocked("Incomplete pricing proof")
    from datetime import timedelta
    now = datetime.now(timezone.utc)
    return dict(offer_digest=lightning_offer(page, model=model), pricing_page_sha256=hashlib.sha256(page).hexdigest(),
                revision=fingerprint(entries[0]), terms=url, endpoint=root + "/chat/completions",
                upstream="nvidia", model_id=name, key_env="NVIDIA_API_KEY", purposes=["research-prose"],
                zero_cost=True, training_retention_accepted=True, retention="User accepted training and retention",
                verified_at=now.isoformat(), expires_at=(now+timedelta(minutes=5)).isoformat())


def lightning_offer(page, *, model=LIGHTNING):
    """Bind the explicit prototype offer, excluding unrelated dynamic markup."""
    import re
    model = model.split("/", 1)[1]
    endpoint = "https://integrate.api.nvidia.com/v1"
    html = page.decode("utf-8", errors="replace")
    offer = "Start building with a free API endpoint."
    if (not re.search(r'id="build-prototype-heading">Prototype</h2>\s*<span [^>]*>'
                      + re.escape(offer) + r'</span>', html)
            or ">Free Endpoint</" not in html
            or not re.search(re.escape(endpoint) + r'(?![a-zA-Z0-9_.-])', html)
            or not re.search(r'(?<![\w/-])' + re.escape(model) + r'(?![\w.-])', html)
            or re.search(r'paid (?:API )?endpoint|no longer free|free endpoint (?:unavailable|disabled)|'
                         r'\$[0-9.]+\s*(?:/|per )\s*(?:[0-9KM.]+\s*)?tokens?', html, re.I)):
        raise RouteBlocked("Missing or conflicting free prototype disclosure")
    return fingerprint(["https://build.nvidia.com/" + model, model, endpoint, "Prototype", offer, "Free Endpoint"])


def verify_lightning(*, disclosure=False):
    with build_opener(ProxyHandler({}), NoRedirect()).open(FREE_PAGE, timeout=45) as response:
        page = response.read(2000000)
    if not all(part in page for part in (b"free API endpoint", b"integrate.api.nvidia.com",
                                         LIGHTNING.split("/", 1)[1].encode())):
        raise RouteBlocked("No current free model-specific endpoint evidence")
    if disclosure:
        return lightning_offer(page), hashlib.sha256(page).hexdigest()
    return hashlib.sha256(page).hexdigest()


class RouteBlocked(ValueError):
    pass


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        raise RouteBlocked("Unapproved endpoint redirect")


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def route_for(model, purpose, payload_hash):
    if not model.startswith(("nvidia/", "cline/")):
        raise RouteBlocked("Unknown external provider")
    path = os.environ.get("NOVEL_PROSE_VERIFIED_ROUTES")
    if not path:
        raise RouteBlocked("No verified external route evidence")
    route = read_json(Path(path)).get(model)
    if not route:
        raise RouteBlocked("Model route has no verification")
    if purpose not in ("research-prose", "pilot", "phase3-dev", "rewrite-dev", "regular-dev", "benchmark-draft", "prompt-experiment"):
        raise RouteBlocked("External API is restricted to story writing")
    if route.get("zero_cost") is not True or not (route.get("training_retention_accepted") is True or
            (route.get("no_training") is True and route.get("retention_verified") is True)):
        raise RouteBlocked("Free access or content terms unverified")
    if not all(route.get(k) for k in ("terms", "retention", "upstream", "revision", "verified_at", "expires_at")):
        raise RouteBlocked("Incomplete route evidence")
    try:
        start = datetime.fromisoformat(route["verified_at"])
        end = datetime.fromisoformat(route["expires_at"])
        if start.tzinfo is None and purpose != "rewrite-dev":
            start = start.replace(tzinfo=timezone.utc)
        if not start <= datetime.now(timezone.utc) < end:
            raise RouteBlocked("Stale or future route evidence")
    except (TypeError, ValueError) as exc:
        raise RouteBlocked("Invalid or expired route timestamps") from exc
    if not all(isinstance(route.get(k), list) for k in ("purposes", "approved_payloads")):
        raise RouteBlocked("Expected explicit purpose and payload lists")
    if purpose not in route.get("purposes", []) or payload_hash not in route.get("approved_payloads", []):
        raise RouteBlocked("Payload or purpose lacks external permission")
    if model.startswith("nvidia/") and route["endpoint"] != "https://integrate.api.nvidia.com/v1/chat/completions":
        raise RouteBlocked("Unexpected NVIDIA endpoint")
    endpoint = urlsplit(route.get("endpoint", ""))
    if endpoint.scheme != "https" or endpoint.username or endpoint.password or endpoint.query or endpoint.fragment:
        raise RouteBlocked("External endpoint must be an approved HTTPS API")
    if model.startswith("cline/") and not route.get("model_id", "").endswith(":free"):
        raise RouteBlocked("Cline free model ID is required")
    if model.startswith("cline/") and route["endpoint"] != "https://api.cline.bot/api/v1/chat/completions":
        raise RouteBlocked("Unexpected Cline endpoint")
    return route


def _reject_mismatch(audit, expected, actual):
    # Never persist provider error strings, arbitrary identifiers, or content.
    if audit is not None:
        safe = (isinstance(actual, str) and len(actual) <= 96
                and re.fullmatch(r"(?:nvidia/)?nemotron-[0-9]+(?:[.][0-9]+)?(?:-[a-z0-9]{1,12}){1,8}", actual)
                and "nvapi" not in actual)
        write_json(audit, dict(model=expected, error_kind="model_mismatch",
                               returned_model=actual if safe else None))
    raise RouteBlocked("Provider model changed")


def external_complete(model, prompt, *, purpose, system="", target_words, timeout=90, audit=None, temperature=.4, before_send=None):
    temperature = local_rewriter.validate_temperature(temperature)
    payload_hash = fingerprint([system, prompt])
    route = route_for(model, purpose, payload_hash)
    if route.get("model_id") != model.split("/", 1)[-1]:
        raise RouteBlocked("Model ID mismatch")
    if purpose in ("phase3-dev", "rewrite-dev") and (model != LIGHTNING or temperature != .9 or system
            or not route.get("pricing_page_sha256") or route.get("terms") != FREE_PAGE):
        raise RouteBlocked("Invalid bounded writer configuration")
    if purpose == "research-prose":
        from scripts.provisional_seed.revision import VERSION
        key_name = "CLINE_API_KEY" if model in CLINE_FREE else "NVIDIA_API_KEY"
        if (system or not .2 <= temperature <= .9 or not prompt.startswith(VERSION+"\n")
                or before_send is None or not audit or route.get("key_env") != key_name):
            raise RouteBlocked("Invalid sealed request")
        proof = research_offer(model)
        if any(route.get(k) != proof[k] for k in ("terms", "offer_digest", "revision", "upstream", "endpoint")):
            raise RouteBlocked("Research offer changed")
        write_json(audit.with_suffix(".pricing.json"), proof)
    if purpose == "rewrite-dev":
        from scripts.provisional_seed.revision import VERSION
        if (not prompt.startswith(VERSION+"\n") or route.get("key_env") != "NVIDIA_API_KEY" or route["upstream"] != "nvidia"):
            raise RouteBlocked("Free route evidence changed")
        if "offer_digest" in route:
            offer, second_hash = verify_lightning(disclosure=True)
            if route["offer_digest"] != offer:
                raise RouteBlocked("Free prototype offer changed")
            if audit:
                write_json(audit.with_name("recheck.json"), dict(offer_digest=offer, pricing_page_sha256=second_hash))
        elif route["pricing_page_sha256"] != verify_lightning():
            raise RouteBlocked("Free route evidence changed")
    key = os.environ.get(route["key_env"])
    if not key:
        raise RouteBlocked("Provider credential unavailable")
    body = {"model": route["model_id"], "messages": [{"role": "system", "content": system},
            {"role": "user", "content": prompt}], "max_tokens": min(16384, max(4096, target_words * 5 + 2048)),
            "temperature": temperature, "stream": True}
    if model == "nvidia/nvidia/nemotron-3-ultra-550b-a55b":
        body["chat_template_kwargs"] = {"enable_thinking": False}
    if model == "nvidia/nvidia/nemotron-3.5-lightning-30b-a3b":
        body["chat_template_kwargs"] = {"enable_thinking": False}
        body["reasoning_budget"] = 512
    if model.startswith("nvidia/thinkingmachines/"):
        body["reasoning_effort"] = "low"
    if model.startswith("nvidia/moonshotai/"):
        body["reasoning_effort"] = "low"
    if model.startswith("cline/google/gemma-4"):
        body["reasoning"] = {"enabled": False}
        body["max_tokens"] = min(6144, max(512, target_words * 3))
    if model.startswith("cline/z-ai/"):
        body["reasoning"] = {"effort": "low"}
        body["max_tokens"] = min(16384, max(8192, target_words * 5 + 4096))
    if model.startswith("cline/"):
        body["stream"] = False
    request = Request(route["endpoint"], data=json.dumps(body).encode(),
                      headers={"Authorization": "Bearer " + key, "Content-Type": "application/json",
                               "Accept": "text/event-stream", **({"X-Response-Format": "openai"} if model.startswith("cline/") else {})})
    if before_send is not None:
        before_send()
    started = time.monotonic()
    try:
        with build_opener(ProxyHandler({}), NoRedirect()).open(request, timeout=timeout) as response:
            if "text/event-stream" in response.headers.get("Content-Type", ""):
                pieces = []
                finish = None
                matched = billed = False
                for raw in response:
                    if time.monotonic() - started > timeout:
                        raise RouteBlocked("External writer exceeded wall-clock deadline")
                    if not raw.startswith(b"data:"):
                        continue
                    data = raw[5:].strip()
                    if data == b"[DONE]":
                        break
                    chunk = json.loads(data)
                    billed |= check_cost(chunk, nvidia=model.startswith("nvidia/"))
                    if chunk.get("error"):
                        raise RouteBlocked("Provider stream failed")
                    if chunk.get("model"):
                        if chunk["model"] != route["model_id"]:
                            _reject_mismatch(audit, route["model_id"], chunk["model"])
                        matched = True
                    for choice in chunk.get("choices", []):
                        if finish or choice.get("index", 0) != 0:
                            raise RouteBlocked("Unexpected extra completion")
                        content = choice.get("delta", {}).get("content")
                        if isinstance(content, str):
                            pieces.append(content)
                        finish = choice.get("finish_reason") or finish
                answer = "".join(pieces)
                if audit is not None:
                    write_json(audit, {"model": route["model_id"], "purpose": purpose, "stream": True,
                                       "temperature": temperature, "max_tokens": body["max_tokens"], "finish_reason": finish,
                                       "matched_model": matched, "characters": len(answer),
                                       "cost_status": "reported_zero" if billed else "unknown"})
                if not matched or finish != "stop" or not answer.strip():
                    raise RouteBlocked(f"Incomplete writer response (finish={finish!r}, characters={len(answer)}, matched_model={matched})")
                return answer
            result = json.load(response)
        billed = check_cost(result, nvidia=model.startswith("nvidia/"))
        if result.get("error") or len(result.get("choices", [])) != 1:
            raise RouteBlocked("Invalid completion count")
        if result.get("model") != route["model_id"]:
            _reject_mismatch(audit, route["model_id"], result.get("model"))
        if audit is not None:
            usage = result.get("usage") or {}
            write_json(audit, {"model": result.get("model"), "purpose": purpose, "stream": body["stream"],
                               "temperature": temperature, "max_tokens": body["max_tokens"], "reasoning": body.get("reasoning"),
                               "cost_status": "reported_zero" if billed else "unknown",
                               "cost": usage.get("cost"), "completion_tokens": usage.get("completion_tokens"),
                               "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                               "finish_reason": (result.get("choices") or [{}])[0].get("finish_reason")})
        choice = result["choices"][0]
        answer = choice["message"]["content"]
        if choice["finish_reason"] != "stop" or not isinstance(answer, str) or not answer.strip():
            raise RouteBlocked(f"Incomplete writer response (finish={choice.get('finish_reason')!r})")
        return answer
    except (KeyError, OSError, ValueError) as exc:
        code = getattr(exc, "code", None)
        if isinstance(exc, RouteBlocked):
            raise
        reason = exc.reason if isinstance(exc, URLError) else exc
        kind = "timeout" if isinstance(reason, TimeoutError) else type(reason).__name__
        message = f"External request failed: HTTP {code}" if code else f"External request failed: {kind}"
        if audit is not None:
            write_json(audit, {"model": route["model_id"], "purpose": purpose,
                               "temperature": temperature, "error_kind": kind, "http_status": code,
                               "elapsed_seconds": time.monotonic() - started})
        raise RouteBlocked(message) from None


def complete(model, prompt, *, purpose="pilot", target_words=None, system="", temperature=.4, **kwargs):
    if model.startswith("ollama/"):
        return local_rewriter.complete(model, prompt, target_words=target_words, system=system, temperature=temperature, **kwargs)
    return external_complete(model, prompt, purpose=purpose, target_words=target_words or kwargs.get("draft_words") or 1000, system=system,
                             temperature=temperature, timeout=kwargs.get("timeout", 90), audit=kwargs.get("audit"))


def model_names(pool):
    names = [name.strip() for name in pool.split(",")]
    if all(name.startswith("ollama/") for name in names):
        local_rewriter.model_names(pool)
        return names
    if len(names) != 1 or not names[0].startswith(("nvidia/", "cline/")):
        raise ValueError("Select one external route or a local Ollama pool")
    activation(names[0])
    return names


def activation(model):
    """Only a verified comparison can authorize a regular external executor."""
    path = os.environ.get("NOVEL_PROSE_VERIFIED_ROUTES")
    if not path:
        raise RouteBlocked("External activation evidence is absent")
    route = read_json(Path(path)).get(model, {})
    decision = route.get("activation", {})
    if (decision.get("judge_verified") is not True or decision.get("control_passed") is not True
            or decision.get("complete") is not True or decision.get("scope") not in ("beat", "scene")
            or not isinstance(decision.get("material_wins"), int)
            or decision["material_wins"] < 2
            or len(decision.get("local_wins", [])) != 2
            or not all(decision["material_wins"] > count for count in decision["local_wins"])
            or not decision.get("report_sha256")):
        raise RouteBlocked("No qualifying matched pilot decision")
    report_path = decision.get("report_path")
    if not report_path:
        raise RouteBlocked("Activation report is missing")
    report = Path(report_path)
    if not report.is_file() or hashlib.sha256(report.read_bytes()).hexdigest() != decision["report_sha256"]:
        raise RouteBlocked("Activation report hash mismatch")
    evidence = read_json(report)
    fields = ("model", "scope", "judge_verified", "control_passed", "complete", "material_wins", "local_wins")
    expected = {key: decision.get(key) for key in fields} | {"model": model}
    if not any(all(candidate.get(k) == value for k, value in expected.items())
               for candidate in evidence.get("eligible", [])):
        raise RouteBlocked("Activation has no matching eligible report decision")
    if "regular-dev" not in route.get("purposes", []):
        raise RouteBlocked("Route not approved for regular research")
    if route.get("zero_cost") is not True or not (route.get("training_retention_accepted") is True or
            (route.get("no_training") is True and route.get("retention_verified") is True)):
        raise RouteBlocked("Regular route policies not verified")
    if not route.get("expires_at") or datetime.fromisoformat(route["expires_at"]) <= datetime.now(timezone.utc):
        raise RouteBlocked("Regular route evidence expired")
    return route


def model_digests(pool):
    names = model_names(pool)
    if names[0].startswith("ollama/"):
        return local_rewriter.model_digests(pool)
    return {names[0]: fingerprint(activation(names[0]))}


def select_model(pool, task):
    names = model_names(pool)
    return local_rewriter.select_model(pool, task) if names[0].startswith("ollama/") else names[0]
