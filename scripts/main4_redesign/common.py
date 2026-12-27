"""Closed offline namespace. No transport, ballot or benchmark access."""

import json
import os
from pathlib import Path

from scripts.main4.common import AREA, ROOT, encode, require, sha
from scripts.main4.common import RUN as PRIOR
from scripts.research_cases import local

RUN = local(AREA, "main4-redesign-01")
OLD_SHA = "f0498473be8874cad370297e4df30cf0aff8ee5d529fbe29e68ab630d993d646"
BASELINE = "ad095f942d1a3b6bdf81135009082f9f07e00797"
MODULE = Path(__file__).resolve().parent


def check():
    require(os.environ.get("HARNESS2_NO_DOTENV") == "1", "Disable dotenv")
    require(local(RUN, "STOP").is_file() and local(PRIOR, "STOP").is_file(), "Missing STOP")
    register = json.loads(local(RUN, "state/budget.json").read_bytes())
    require(
        register
        == {
            "study": RUN.name,
            "attempt_cap": 0,
            "charges": [],
            "reservations": [],
            "ollama": 0,
            "paid": 0,
            "downloads": 0,
            "training": 0,
            "old_remaining": 0,
            "automatic_promotion": False,
        },
        "Offline study only",
    )
    require(
        sha(local(PRIOR, "checks/package.sha256").read_bytes()) == OLD_SHA,
        "Different prior manifest",
    )


def old_bytes(name):
    require(name.split("/")[0] not in ("reader", "returns", "admin"), "Excluded reader path")
    index = local(PRIOR, "checks/package.sha256").read_bytes()
    require(sha(index) == OLD_SHA, "Prior manifest drift")
    mapping = {
        r[66:]: r[:64] for r in index.decode().splitlines() if not r[66:].startswith("reader/")
    }
    require(name in mapping, "Unregistered prior input")
    data = local(PRIOR, name).read_bytes()
    require(sha(data) == mapping[name], "Prior binding mismatch")
    return data


def old(name):
    return json.loads(old_bytes(name))


def size(s):
    return len((s if type(s) is str else encode(s)).encode())


def data(path):
    return json.loads(local(RUN, path).read_bytes())


def freeze(name, obj, verify=False):
    """Idempotent write or strict non-writing replay, no replacement."""
    p = local(RUN, name)
    raw = (
        obj
        if isinstance(obj, str)
        else json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode()
    if verify or p.exists():
        require(p.is_file() and p.read_bytes() == raw, "Output differs: " + name)
    else:
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("xb") as handle:
            handle.write(raw)
    return sha(raw)


def pinned(file, expected):
    raw = local(ROOT, file).read_bytes()
    require(sha(raw) == expected, "Input changed")
    return raw


def controls():
    from scripts.main4 import editorial, expression, scenes

    sources = scenes.sources()
    illustrations = expression.proofs()
    for k, sc in sources.items():
        broad = illustrations[k]
        short, ops = scenes.apply(sc["draft"], editorial.PATCH[k])
        yield k, sc, short, broad, ops
