"""Host authority for bounded rd-v2 CPU alternatives. No training or model API clients."""

import json
import subprocess
import tempfile
import time
from functools import lru_cache
from pathlib import Path

from scripts import research_polish as polish
from scripts.candidate_isolation import _namespace
from scripts.prose_common import read_json
from scripts.research_cpu import clean_output
from scripts.research_data import PIN
from scripts.research_signals import signals
from scripts.research_split import BASE, TOOLS, sha
from scripts.wqrm_shadow import SHADOW

ROOT = BASE.parent / "rd-v2/track-a"
MODEL = ROOT / "model.json"
MODEL_SHA = "479a73663f4aba4771af55c9fac18ce4bbdcb9292255dca9e9280cc8fd7aba21"
METHODS = ("clean", "diction", "rhythm", "classifier", "combined", "search")


def verify_model():
    if MODEL.is_symlink() or sha(MODEL) != MODEL_SHA:
        raise ValueError("Unapproved CPU model")
    model = read_json(MODEL)
    if model["version"] != "rd-cpu-2" or model["split"] != PIN:
        raise ValueError("Wrong CPU model")
    return model


@lru_cache(maxsize=1)
def model():
    return verify_model()


def isolated(view):
    """Expose only frozen coefficients and this scene. No dataset mounts needed."""
    data = json.dumps(view, ensure_ascii=False).encode()
    if len(data) > 300000:
        raise ValueError("Oversize CPU input")
    if MODEL.is_symlink() or sha(MODEL) != MODEL_SHA:
        raise ValueError("Model drift")
    entry = Path(__file__).resolve().with_name("research_cpu_worker.py")
    cmd = [
        *_namespace(),
        "--ro-bind",
        str(TOOLS.parent.parent),
        "/tools",
        "--ro-bind",
        str(entry),
        "/worker.py",
        "--ro-bind",
        str(Path(polish.__file__).resolve()),
        "/polish.py",
        "--ro-bind",
        str(MODEL),
        "/model.json",
        "--setenv",
        "PYTHONHASHSEED",
        "0",
        "--setenv",
        "CUDA_VISIBLE_DEVICES",
        "",
        "--setenv",
        "HF_HUB_OFFLINE",
        "1",
        "--setenv",
        "TRANSFORMERS_OFFLINE",
        "1",
        "--chdir",
        "/tmp",
        "--remount-ro",
        "/tmp",
        "/tools/bin/python",
        "-sBP",
        "/worker.py",
        "--rd-v2",
    ]
    with tempfile.TemporaryFile() as out:
        res = subprocess.run(
            cmd, input=data, stdout=out, stderr=subprocess.PIPE, timeout=24
        )
        out.seek(0)
        raw = out.read(65536)
    if res.returncode or not 0 < len(raw) < 65536:
        raise ValueError(f"Isolated CPU failure ({res.returncode})")
    return json.loads(raw)


def checked(text, record):
    """Check provenance by regenerating local legal patches on the host."""
    if not isinstance(record, dict) or record != polish.propose(text, model()):
        raise ValueError("Uncertified patch set")
    return record["items"]


def contribution(w, s):
    clip = lambda x: max(-1.0, min(1.0, x))
    return (
        0.40 * clip(w / 0.4)
        + 0.15 * clip(s["antislop_delta"])
        + 0.20 * clip(s["style_continuity_delta"] / 0.4)
    )


def select(text, options, context, deadline):
    # Search never sees the target human postedit, evaluation metadata or a judge.
    # Score the complete proposed passage including each altered sentence in context.
    chosen = text
    best = 0.0
    scores = []
    for candidate in dict.fromkeys(options):
        if candidate == text:
            continue
        w = SHADOW.score(text, candidate, deadline=deadline)
        if w["status"] != "ok":
            raise ValueError("Incomplete CPU search")
        s = signals(text, candidate, context)
        q = contribution(w["delta"], s)
        scores.append(q)
        if (
            q > best
            and w["delta"] >= 0
            and s["antislop_delta"] >= 0
            and s["style_continuity_delta"] > -0.05
            and (s["context_delta"] or 0) > -0.05
        ):
            chosen, best = candidate, q
    return chosen, scores


def screen(text, methods=METHODS, context=""):
    start = time.monotonic()
    if not methods or not set(methods) <= set(METHODS):
        raise ValueError("Unregistered arm")
    raw = isolated(dict(draft=text, action="bundle"))
    items = checked(text, raw)
    variants = polish.variants(text, items)
    results = {}
    for name, edits in variants.items():
        if name not in methods and "search" not in methods:
            continue
        b = polish.splice(text, edits)
        veto = raw["veto"].copy()
        if b != text:
            try:
                clean_output(text, b)
            except ValueError:
                veto["copy_or_invalid"] = 1
                b = text
        results[name] = dict(
            text=b,
            targets=len(edits),
            veto=veto,
            rules=[x[3] for x in edits] if b != text else [],
            available=len(items) + sum(raw["veto"].values()),
        )
    shared = time.monotonic() - start
    for result in results.values():
        result["seconds"] = shared
    if "search" in methods:
        chosen, scores = select(
            text, [r["text"] for r in results.values()], context, start + 55
        )
        match = next((r for r in results.values() if r["text"] == chosen), None)
        results["search"] = dict(
            text=chosen,
            targets=len(items),
            veto=raw["veto"],
            available=len(items) + sum(raw["veto"].values()),
            rules=match["rules"] if match else [],
            alternatives=len(scores),
            seconds=time.monotonic() - start,
        )
    if time.monotonic() - start >= 60:
        raise ValueError("CPU budget exceeded")
    return {name: results[name] for name in methods}


def hybrid_targets(text):
    raw = isolated(dict(action="rank", draft=text))
    spans = [tuple(pair) for pair in raw]
    if spans != polish.rank(text, model()) or len(spans) > 8:
        raise ValueError("Invalid CPU ranks")
    return spans
