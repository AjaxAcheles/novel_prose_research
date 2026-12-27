"""Immutable, local records and the single authorized P2.2 registry."""

import contextlib
import fcntl
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path

from scripts.main4 import forms as f
from scripts.main4.common import AREA, ROOT, encode, require, sha
from scripts.main4_redesign import embedding as p
from scripts.main4_redesign import judgment as j
from scripts.main4_redesign.common import RUN as PREVIOUS
from scripts.main4_redesign.common import check as previous_check
from scripts.main4_redesign.common import size
from scripts.research_cases import local

STUDY = "main4-e2a-live-01"
HERE = local(AREA, STUDY)
CODE = Path(__file__).resolve().parent
MANIFEST = "cd76822b7fbe178b440bffbf62bc16c5f6348f2eeb3c1376f2751fce2e89464d"
PACKAGE = "82f8a1e4adadb0d01232dc14756f66a782a1bdd618e53ce7f64c2b4d0e1a2e5a"
CAP = 24
ORDER = ("04", "01", "05", "02", "07", "03")
ADJUDICATOR = "Astra parent AI adjudicator, prior exposure, same family"
HEX = re.compile("[0-9a-f]{64}")


def stamp():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def digest(value):
    return sha(encode(value))


def strict(raw):
    def pairs(rows):
        require(len(dict(rows)) == len(rows), "Duplicate keys")
        return dict(rows)

    def invalid(_):
        raise ValueError("Invalid number")

    return json.loads(raw, object_pairs_hook=pairs, parse_constant=invalid)


def read(name, root=HERE):
    return strict(local(root, name).read_bytes())


def sync(path):
    fd = os.open(path, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write(name, value, *, base=HERE):
    """Create, sync, then hard-link. Never modify an existing final name."""
    path = local(base, name)
    require(path.is_relative_to(base) and not path.exists(), "Immutable entry exists")
    path.parent.mkdir(exist_ok=True, parents=True)
    content = (
        value
        if isinstance(value, str)
        else json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    tmp = path.with_name(".stage-" + str(time.time_ns()))
    with tmp.open("xb") as handle:
        handle.write(content.encode())
        handle.flush()
        os.fsync(handle.fileno())
    try:
        os.link(tmp, path)
        sync(path.parent)
    finally:
        tmp.unlink()
    return sha(content)


@contextlib.contextmanager
def exclusive(root=HERE):
    with local(root, "state/runner.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def file_pins(names, base):
    return {name: sha(local(base, name).read_bytes()) for name in names}


def historical():
    previous_check()
    require(os.environ.get("HARNESS2_NO_DOTENV") == "1", "Disable dotenv")
    require(
        sha(local(PREVIOUS, "checks/package.sha256").read_bytes()) == PACKAGE, "Different package"
    )
    for freeze in ("initial", "scorer"):
        for line in local(HERE, f"state/{freeze}.sha256").read_text().splitlines():
            h, path = line.split("  ", 1)
            require(
                HEX.fullmatch(h) and sha(local(ROOT, path).read_bytes()) == h,
                "Unchanged inputs required",
            )
    require(
        (AREA / "continuous-watch-01/STOP").is_file()
        and (AREA / "sol-matched-01/STOP").is_file()
        and (AREA / "sol-calibration-01/controlled/STOP").is_file(),
        "Prior hold",
    )
    return f.route_contract()


def prior(name):
    manifest = local(PREVIOUS, "checks/package.sha256").read_bytes()
    require(sha(manifest) == PACKAGE, "Previous package drift")
    files = {line[66:]: line[:64] for line in manifest.decode().splitlines()}
    require(
        name in files and name.startswith(("grant/", "checks/synthetic-forms", "protocols/")),
        "Unlisted prior data",
    )
    raw = local(PREVIOUS, name).read_bytes()
    require(sha(raw) == files[name], "Frozen input drift")
    return raw


class Registry:
    """No directory enumeration. Rebuild every assignment independently of its stored path."""

    def __init__(self):
        raw = prior("grant/proposal-v2.json")
        require(sha(raw) == MANIFEST, "Wrong manifest")
        man = strict(raw)
        require(
            man["version"] == "P2-embedded.2"
            and man["authorization"] == 0
            and man["active"] is False
            and man["expected_model"] == "gpt-6.2-sol"
            and man["effort"] == "medium"
            and len(man["templates"]) == man["proposed_attempts"] == CAP
            and p.ORDER == ORDER,
            "Scope drift",
        )
        self.cases = p.contexts(enrollment=True)
        self.plans = p.designs(enrollment=True)
        self.ordered = man["templates"]
        self.packets = []
        keys = set()
        for i, task in enumerate(self.ordered):
            sid = ORDER[i // 4]
            role = "review" if i % 4 < 2 else "pair"
            key = task["packet_digest"]
            require(
                HEX.fullmatch(key)
                and key not in keys
                and task["file"] == f"grant/packets/{key[:20]}.json"
                and task["source"] == sid
                and task["role"] == role
                and task["position"] == i + 1
                and task["smoke"] is (i < 4),
                "Substitution or assignment mismatch",
            )
            keys.add(key)
            packet = strict(prior(task["file"]))
            require(
                packet == self.plans[sid]["packets"][i % 4]
                and j.token(packet) == key
                and size(packet) == task["input_bytes"]
                and size(packet["prompt"]) == task["prompt_bytes"]
                and set(packet) == {"prompt", "schema"}
                and packet["prompt"].startswith(f.HEADER),
                "Projection mismatch",
            )
            view = f.projected(packet)
            require(
                (
                    role == "review"
                    and packet["schema"] == j.SAFETY
                    and set(view)
                    == {
                        "ticket",
                        "preceding",
                        "draft",
                        "proposal",
                        "requirements",
                        "locks",
                        "relationships",
                    }
                )
                or (
                    role == "pair"
                    and packet["schema"] == j.READ
                    and set(view) == {"ticket", "preceding", "A", "B"}
                ),
                "Unapproved projection",
            )
            self.packets.append(packet)
        for n, sid in enumerate(ORDER):
            _, s, v = self.cases[sid]
            views = list(map(f.projected, self.packets[n * 4 : n * 4 + 4]))
            require(
                all(x["preceding"] == s.context for x in views)
                and v["B"] != v["C"]
                and {x["proposal"] for x in views[:2]} == {v["B"], v["C"]}
                and all(x["draft"] == v["D"] for x in views[:2])
                and (views[2]["A"], views[2]["B"]) == (views[3]["B"], views[3]["A"])
                and {views[3]["A"], views[3]["B"]} == {v["B"], v["C"]},
                "Incomplete matched assignment",
            )
        require(len({f.projected(x)["ticket"] for x in self.packets}) == CAP, "Reused ticket")

    def fetch(self, n):
        require(type(n) is int and 1 <= n <= CAP, "No such task")
        a = self.ordered[n - 1]
        p0 = strict(prior(a["file"]))
        require(p0 == self.packets[n - 1] and j.token(p0) == a["packet_digest"], "Stale projection")
        return p0

    def request(self, n):
        task = self.ordered[n - 1]
        obj = self.fetch(n)
        return {
            "position": n,
            "packet": task["packet_digest"],
            "prompt": sha(obj["prompt"]),
            "schema": digest(obj["schema"]),
            "source": task["source"],
            "role": task["role"],
            "ticket": f.projected(obj)["ticket"],
            "input_bytes": size(obj),
        }

    def side(self, n):
        meta = self.ordered[n - 1]
        if meta["role"] != "review":
            return None
        v = self.cases[meta["source"]][2]
        observed = f.projected(self.packets[n - 1])["proposal"]
        return next(label for label in ("B", "C") if observed == v[label])
