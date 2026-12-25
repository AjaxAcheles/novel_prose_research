"""Single-worker host dispatch. No routing, model substitution or billing APIs."""
from datetime import datetime, timezone, timedelta
from decimal import Decimal, InvalidOperation
import getpass
import hashlib
import json
import os
from pathlib import Path
import time
from urllib.error import HTTPError
from unittest.mock import patch
from urllib.request import build_opener, ProxyHandler

from scripts import writer_providers as api
from scripts.datasets.registry import require, canonical
from scripts.datasets.isolation import fingerprint
from scripts.prose_common import words, read_json, write_json
from . import WORK
from .drafting import render, inspect_draft

MODELS=(api.LIGHTNING,"nvidia/nvidia/nemotron-3-ultra-550b-a55b")
OTHER_FREE_PAGES={
    "nvidia/moonshotai/kimi-k3.1-pro":"https://build.nvidia.com/moonshotai/kimi-k3_1-pro/build",
    "nvidia/minimaxai/minimax-m3.1-flash":"https://build.nvidia.com/minimaxai/minimax-m3.1-flash",
}
ENDPOINT="https://integrate.api.nvidia.com/v1/"
SYNTHETIC=("Write only a short fictional scene of about 150 words. A watchmaker hears a tap "
           "on the shop window, opens the door and finds an empty hatbox. Use original phrasing.")
CAP=32


def verify(model, *, disclosure=False):
    require(model in MODELS or model in OTHER_FREE_PAGES,"unknown writer")
    model_id=model.split("/",1)[1]
    page=OTHER_FREE_PAGES.get(model,"https://build.nvidia.com/"+model_id)
    opener=build_opener(ProxyHandler({}),api.NoRedirect())
    with opener.open(ENDPOINT+"models",timeout=45) as response:
        entries=[r for r in json.load(response)["data"] if r["id"]==model_id]
    require(len(entries)==1 and entries[0]["owned_by"]==model_id.split("/")[0],"catalog drift")
    with opener.open(page,timeout=45) as response:
        raw=response.read(2_000_000)
    require(all(s in raw for s in (b"free API endpoint",ENDPOINT.rstrip("/").encode(),model_id.encode(),
                                   b"Free Endpoint",b"Prototype")),"free prototype evidence missing")
    if model in OTHER_FREE_PAGES:
        require((ENDPOINT+"chat/completions").encode() in raw,"wrong free endpoint")
    now=datetime.now(timezone.utc)
    disclosure = {"offer_digest": api.lightning_offer(raw)} if disclosure and model == api.LIGHTNING else {}
    return dict(**disclosure,pricing_page_sha256=hashlib.sha256(raw).hexdigest(),endpoint=ENDPOINT+"chat/completions",
        key_env="NVIDIA_API_KEY",model_id=model_id,upstream="nvidia",revision=canonical(entries[0]),
        zero_cost=True,terms=page,account_scope="NVIDIA Build free prototype endpoint only",
        trial_policy="https://forums.developer.nvidia.com/t/nvidia-nim-faq/300317",
        credits_policy="https://forums.developer.nvidia.com/t/cannot-find-the-amount-of-credits-left-on-nim-api/337051",
        training_retention_accepted=True,retention="User accepts retention and training for train story drafting",
        verified_at=now.isoformat(),expires_at=(now+timedelta(minutes=5)).isoformat(),purposes=["benchmark-draft"])


def costs(chunk,reported):
    for key,value in chunk.items():
        if key in ("provider","upstream_provider") and value and str(value).lower()!="nvidia":
            raise api.RouteBlocked("unexpected upstream")
        if isinstance(value,dict):
            costs(value,reported)
        elif isinstance(value,list):
            for v in value:
                if isinstance(v,dict):
                    costs(v,reported)
        elif value is not None and ("cost" in key.lower() or key in ("charge","charges","price","amount_billed")):
            try:
                if Decimal(str(value))==0:
                    reported.add(key)
                    continue
            except InvalidOperation:
                pass
            raise api.ChargeReported("unexpected or invalid charge")


def synthetic_404(exc):
    """Classify a missing model without retaining provider or account identifiers."""
    error=exc.__context__
    if not isinstance(exc,api.RouteBlocked) or not isinstance(error,HTTPError) or error.code!=404:
        return None
    with error:
        raw=error.read(16384)
    try:
        obj=json.loads(raw)
    except (ValueError,UnicodeError):
        return "unclassified 404"
    if not isinstance(obj,dict):
        return "unclassified 404"
    costs(obj,set())
    message=canonical(obj).lower()
    if "function" in message and ("not found" in message or "does not exist" in message):
        return "function not found for account" if "account" in message else "function not found"
    if "model" in message and "not found" in message:
        return "model not found"
    return "unclassified 404"


class Writer:
    models=MODELS
    allow_probe_errors=False
    def __init__(self,work=None,*,allow_missing_probe=False):
        self.work=WORK if work is None else work
        self.allow_missing_probe=allow_missing_probe
        self.path=self.work/"dispatch.json"
        self.calls=read_json(self.path) if self.path.exists() else {}
        require(all(v["status"]=="complete" or (allow_missing_probe and v["status"]=="unavailable"
                and v["slot"]=="synthetic" and (v["http_status"]==404 or self.allow_probe_errors)) for v in self.calls.values()),
                "reconcile halted or pending dispatch")
        self.key=None

    def call(self,model,slot,prompt):
        require(model in self.models and slot in {"synthetic"}|{f"{i}-{j}" for i in range(5) for j in range(3)},
                "invalid dispatch")
        name=f"{self.models.index(model)}-{slot}"
        request=fingerprint(canonical([model,prompt,.9,900]))
        folder=self.work/"drafts"
        output=folder/(name+".json")
        if name in self.calls:
            saved=self.calls[name]
            if saved["status"]=="unavailable":
                require(saved["request"]==request and slot=="synthetic","changed probe")
                return None,saved
            value=read_json(output)["text"]
            require(saved["request"]==request and saved["digest"]==fingerprint(value),"changed dispatch")
            return value,saved
        require(len(self.calls)<CAP,"writer cap")
        proof=verify(model)
        if self.key is None:
            self.key=os.environ.get("NVIDIA_API_KEY") or getpass.getpass("NVIDIA Build prototype key: ")
        require(self.key.startswith("nvapi-"),"missing developer credential")
        proof["approved_payloads"]=[api.fingerprint(["",prompt])]
        path=folder/(name+"-proof.json")
        write_json(path,{model:proof})
        record=dict(status="pending",request=request,slot=slot,model=model)
        self.calls[name]=record
        write_json(self.path,self.calls)
        started=time.monotonic()
        reported=set()
        try:
            # Restrict credentials and extended price checks to this one host call.
            with patch.dict(os.environ,NVIDIA_API_KEY=self.key,NOVEL_PROSE_VERIFIED_ROUTES=str(path)), \
                    patch.object(api,"check_cost",lambda chunk:costs(chunk,reported)):
                value=api.external_complete(model,prompt,purpose="benchmark-draft",temperature=.9,
                     target_words=900,timeout=180,audit=folder/(name+"-audit.json"))
            write_json(output,dict(text=value))
            record.update(status="complete",digest=fingerprint(value),cost_fields=sorted(reported))
        except Exception as exc:
            record.update(status="halt",kind=type(exc).__name__)
            if self.allow_missing_probe and slot=="synthetic":
                category=synthetic_404(exc)
                if category:
                    record.update(status="unavailable",http_status=404,reason=category)
                    return None,record
                if self.allow_probe_errors and isinstance(exc,api.RouteBlocked):
                    audit_path=folder/(name+"-audit.json")
                    audit=read_json(audit_path) if audit_path.exists() else {}
                    status=audit.get("http_status")
                    if status in (403,429,500,502,503,504) or audit.get("error_kind")=="timeout":
                        if isinstance(exc.__context__,HTTPError):
                            with exc.__context__ as err:
                                raw=err.read(16384)
                            try:
                                obj=json.loads(raw)
                            except ValueError:
                                obj={}
                            if isinstance(obj,dict):
                                costs(obj,set())
                        record.update(status="unavailable",http_status=status,
                                      reason=f"HTTP {status}" if status else "timeout")
                        return None,record
            raise
        finally:
            record["seconds"]=round(time.monotonic()-started,2)
            write_json(self.path,self.calls)
        print("completed",name,len(words(value)),"words",record["seconds"],"s",flush=True)
        return value,record


def generate(writer,model,i,scene,info):
    mapping={}
    previous=None
    history=[]
    for j in range(3):
        prompt=render(scene,info,mapping,previous)
        answer,rec=writer.call(model,f"{i}-{j}",prompt)
        text,metrics=inspect_draft(scene,answer,mapping)
        history.append(dict(**metrics,mapping=mapping,seconds=rec["seconds"]))
        if not metrics["valid_length"]:
            previous=metrics["words"]
        elif metrics["flagged"]:
            mapping={name:f"Norvella{n}Alias" for n,name in enumerate(info["proper_nouns"],1)}
            previous=None
        elif not metrics["alias_leak"]:
            return text,history
    return None,history
