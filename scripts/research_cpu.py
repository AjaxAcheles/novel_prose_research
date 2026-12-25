"""Ephemeral offline editor service. Only the host assembles writer requests."""

import json
import re
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

from scripts.candidate_isolation import _namespace, _mount_reference_pool
from scripts.research_data import checked_file, verify_release
from scripts.research_split import TOOLS
from scripts.research_signals import lexicon, profile, PROFILE
from scripts.prose_common import write_json
from scripts.sealed_exclusion import Exclusion, grams


@lru_cache(maxsize=1)
def resources():
    meta = verify_release()
    profile()
    sources = {
        r["book_id"]: checked_file("reference_pool/" + r["book_id"] + ".txt")
        for r in meta["inventory"]
        if "active_sha256" in r
    }
    return sources, checked_file("fit.json")


def command(markers):
    sources, fit = resources()
    cmd = _namespace()
    _mount_reference_pool(cmd, sources)
    return [
        *cmd,
        "--ro-bind",
        str(fit),
        "/fit.json",
        "--ro-bind",
        str(PROFILE),
        "/profiles.json",
        "--ro-bind",
        str(markers),
        "/markers.json",
        "--ro-bind",
        str(TOOLS.parent.parent),
        "/tools",
        "--ro-bind",
        str(Path(__file__).with_name("research_cpu_worker.py").resolve()),
        "/worker.py",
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
    ]


def run(source, view, *, timeout=24):
    if not isinstance(source, str) or len(source.encode()) > 12000:
        raise ValueError("Invalid CPU source")
    payload = json.dumps(dict(source=source, view=view)).encode()
    if len(payload) > 300000:
        raise ValueError("Oversize scene")
    with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryFile() as output:
        markers = Path(tmp) / "markers.json"
        write_json(markers, sorted(" ".join(k) for k in lexicon()))
        result = subprocess.run(
            command(markers),
            input=payload,
            stdout=output,
            stderr=subprocess.DEVNULL,
            timeout=min(24, timeout),
        )
        output.seek(0)
        raw = output.read(65536)
    if result.returncode or not 0 < len(raw) < 65536:
        raise ValueError("CPU editor refused or over budget")
    return json.loads(raw)


@lru_cache(maxsize=1)
def deny():
    from scripts.research_data import pairs

    index = Exclusion()
    fit = set()
    for row in pairs("fit"):
        for side in ("before", "after"):
            fit.update(grams(row[side]))
    return index, fit


def clean_output(original, text):
    if not isinstance(text, str) or not text.strip() or len(text) > min(48000, 2 * len(original)):
        raise ValueError("Invalid candidate output")
    if re.search(r"(?i)\b(?:test|dev)/|human_(?:gold|control)|nvapi-|api[_ -]?key|[\x00-\x08]", text):
        raise ValueError("Private candidate output")
    index, fit = deny()
    for token in set(grams(text)) - set(grams(original)):
        if token in fit or index.contains(token):
            raise ValueError("New source overlap")
    return text
