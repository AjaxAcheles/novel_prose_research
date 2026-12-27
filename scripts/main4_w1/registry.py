"""Read only the frozen W1.1 packet and control bindings, independently of the grant."""

from pathlib import Path

from scripts.main4 import forms
from scripts.main4_e2a import common as old
from scripts.main4_e2a import writing
from scripts.main4_e2a.common import (
    AREA,
    ROOT,
    digest,
    local,
    require,
    sha,
    size,
    strict,
)

encode = old.encode
RUN = local(AREA, "main4-w1-live-01")
CODE = Path(__file__).resolve().parent
MANIFEST = "034ae9fbda466b22b0b8a936828b8929750a9d784edf92ed41cb88e7d2ce846c"
PRIOR = "4da982fe5d9a2a48b52c5f1dd8ee9c6a3fe26a001200c2ae1c7bcee1588be221"
CAP = 8
ORDER = (
    ("radio", "C"),
    ("radio", "D"),
    ("salt", "D"),
    ("salt", "C"),
    ("glass", "C"),
    ("glass", "D"),
    ("table", "D"),
    ("table", "C"),
)


def store(name, value, base=RUN):
    require(base != old.HERE and base != old.PREVIOUS, "No earlier study write")
    return old.write(name, value, base=base)


def read(name, base=RUN):
    return old.read(name, base)


def matches(name, obj, verify):
    import json

    s = (
        obj
        if type(obj) is str
        else json.dumps(obj, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    p = local(RUN, name)
    if verify or p.exists():
        require(p.read_bytes() == s.encode(), "Replay drift " + name)
    else:
        store(name, s)
    return sha(s)


def check_pins(name):
    f = local(RUN, "state/" + name + ".sha256")
    for line in f.read_text().splitlines():
        h, p = line.split("  ", 1)
        require(old.HEX.fullmatch(h) and sha(local(ROOT, p).read_bytes()) == h, "Historical drift")
    return sha(f.read_bytes())


def protected():
    route = old.historical()
    require(route["model"] == "gpt-6.2-sol" and route["effort"] == "medium", "Default drift")
    require(
        read("STOP", old.HERE)
        == {
            "charged": 1,
            "head": "faba0145e2056952015290b7854f143d3dd94019ced27a883176f26d90646d9b",
            "reason": "event_warning",
        }
        and sha(local(old.HERE, "checks/package.sha256").read_bytes()) == PRIOR,
        "Prior grant state changed",
    )
    for k in ("incoming", "design", "ablation"):
        check_pins(k)
    return route


class Registry:
    def __init__(self):
        protected()
        self.base = old.HERE
        raw = local(self.base, "writing/manifest.json").read_bytes()
        require(sha(raw) == MANIFEST, "W1.1 manifest drift")
        plan = strict(raw)
        require(
            plan["version"] == "W1.1"
            and plan["authorized"] == 0
            and not plan["dispatchable"]
            and plan["proposed_attempts"] == len(plan["templates"]) == CAP
            and plan["route_if_authorized"] == "gpt-6.2-sol"
            and plan["effort"] == "medium"
            and plan["schema"] == writing.FORM,
            "Study or route mismatch",
        )
        self.tasks = plan["templates"]
        self.works = writing.works()
        self.bindings = []
        tickets = set()
        for n, (name, arm) in enumerate(ORDER, 1):
            task = self.tasks[n - 1]
            w = self.works[name]
            require(
                (name, arm, n, 2048, n <= 2)
                == tuple(task[k] for k in ("work", "arm", "position", "request_cap", "smoke")),
                "Unregistered attempt",
            )
            p = self.fetch(n)
            v = forms.projected(p)
            require(
                set(v) == {"preceding", "draft", "locks", "outline", "focus", "ticket"}
                and v["ticket"] not in tickets
                and v["focus"] == (w.mark if arm == "C" else "000")
                and v["locks"] == [w.intent["lock"]]
                and v["preceding"] == w.context
                and v["draft"] == [[f"{i:03}", t] for i, t in enumerate(w.paragraphs, 1)],
                "Treatment or identity drift",
            )
            tickets.add(v["ticket"])
            self.bindings.append(
                {
                    "position": n,
                    "case": name,
                    "arm": arm,
                    "packet": digest(p),
                    "prompt": sha(p["prompt"]),
                    "schema": digest(p["schema"]),
                    "ticket": v["ticket"],
                    "focus": v["focus"],
                    "bytes": size(p),
                    "context": sha(w.context),
                    "draft": sha(w.draft),
                }
            )
        require(
            len(tickets) == len({r["packet"] for r in self.bindings}) == CAP, "Reused registration"
        )
        for n in (1, 3, 5, 7):
            a, b = [forms.projected(self.fetch(i)) for i in (n, n + 1)]
            require({k for k in a if a[k] != b[k]} == {"focus", "ticket"}, "Confounded pair")

    def fetch(self, n):
        require(type(n) is int and 1 <= n <= CAP, "Unassigned writer")
        name, arm = ORDER[n - 1]
        task = self.tasks[n - 1]
        p = writing.packet(self.works[name], arm)
        key = digest(p)
        require(
            task["file"] == f"writing/packets/{key[:20]}.json"
            and key == task["packet_digest"]
            and p == strict(local(self.base, task["file"]).read_bytes())
            and size(p) == task["input_bytes"]
            and size(p["prompt"]) == task["prompt_bytes"],
            "Input drift",
        )
        return p

    def render(self, n, raw):
        name, arm = ORDER[n - 1]
        require(digest(self.fetch(n)) == self.bindings[n - 1]["packet"], "Unbound role")
        return writing.render(self.works[name], arm, raw)
