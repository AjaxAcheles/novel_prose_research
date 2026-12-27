"""Read only the named local sources. Keep every result in the isolated run."""

import hashlib
import json
import os
from pathlib import Path

from scripts.prose_common import ROOT
from scripts.research_cases import local

AREA = local(ROOT, "runs/rewrite-research")
RUN = local(AREA, "main4-editorial-01")
MODULE = Path(__file__).resolve().parent


def require(value, message):
    if not value:
        raise ValueError(message)


def offline():
    require(os.environ.get("HARNESS2_NO_DOTENV") == "1", "Disable dotenv first")
    require(local(RUN, "STOP").is_file(), "Missing Main 4 stop")
    b = json.loads(local(RUN, "state/budget.json").read_bytes())
    require(
        b["campaign"] == RUN.name
        and b["authorized_new_attempts"] == b["debited"] == 0
        and not b["dispatch_enabled"]
        and b["attempts"] == b["reservations"] == []
        and b["promotion"] is False,
        "This implementation is offline only",
    )


def sha(data):
    return hashlib.sha256(data.encode() if isinstance(data, str) else data).hexdigest()


def encode(data):
    return json.dumps(
        data, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def freeze(rel, data, *, verify=False):
    """Exclusive installation or byte-exact replay, never replace existing artifacts."""
    path = local(RUN, rel)
    content = (
        data
        if isinstance(data, str)
        else json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"
    ).encode()
    if path.exists() or verify:
        require(path.is_file() and path.read_bytes() == content, f"Missing or changed {rel}")
    else:
        path.parent.mkdir(exist_ok=True, parents=True)
        with path.open("xb") as f:
            f.write(content)
    return sha(content)


def one(items):
    rows = list(items)
    require(len(rows) == 1, "Missing or ambiguous evidence")
    return rows[0]


def pinned(rel, expected):
    data = local(AREA, rel).read_bytes()
    require(sha(data) == expected, f"Different evidence {rel}")
    return data
