"""Deterministic synthetic transport for the actual continuous driver. No client handles."""

import json
from pathlib import Path

from scripts import research_decision
from scripts.prose_common import read_json
from scripts.prose_reward import DIMENSIONS
from scripts.research_cases import digest
from scripts.research_ledger import Refused


def examples(*, positive_control=False):
    examples = read_json(Path(__file__).with_name("matched_fixtures.json"))[:2]
    items = examples + [
        dict(
            target="We notice that dust is gathering on the uppermost shelves of the wooden cabinet.",
            reply="On the cabinet's highest wooden shelves we notice a thin layer of gathering dust.",
            rest="A clock struck. The pane shook gently in the frame. Outside, the leaves barely moved. We sat in the dark.",
        ),
        dict(
            target="You realize that the string on the small parcel is coming loose in your hand.",
            reply="In your hand the small parcel shifts and you realize the string is loosening.",
            rest="The boat rolled. A child laughed. Wind rattled the windows. The first streak of daylight fell on the deck.",
        ),
    ]

    if positive_control:
        # Synthetic only. The duplicate phrase gives the second pass a
        # concrete repair, and oak is supplied rather than invented.
        items[2] = dict(
            items[2],
            target="We notice a thin layer of dust gathering on the highest shelves of the oak cabinet, dust gathering in layers.",
            reply="We notice a thin layer of dust gathering on the cabinet's highest wooden shelves.",
        )
        items[3] = dict(
            items[3],
            target="You realize the small parcel in your hand moves as the string loosens loosens.",
        )
    return items


def fixtures(*, positive_control=False):
    rows = {}
    for i, item in enumerate(examples(positive_control=positive_control)):
        draft = item["target"] + " " + item["rest"]
        if i == 0:
            draft += " She made an attempt to stay still in order to hear the sound."
        if i == 1:
            draft += " He made an attempt to stand in order to reach his coat."
        rows[f"dev/fixture-{i}"] = dict(
            ai_draft=draft,
            context_before=item.get("before", ""),
            tier="poor",
            book=str(i),
            revision=digest([i, draft]),
            control=False,
            unavailable=False,
        )
    rows["dev/fixture-local"] = dict(
        ai_draft="The house stood still.",
        control=True,
        unavailable=True,
        revision="fixture",
    )
    return rows, list(rows)[:2], list(rows)[2:4]


class Simulation:
    def __init__(self, root, *, positive_control=False):
        self.root = root
        self.positive_control = positive_control
        self.items = examples(positive_control=positive_control)

    def __call__(self, stage, prompt, settings):
        n = self.bus.round
        if stage == "propose":
            data = json.loads(prompt.splitlines()[-1])
            if n == 2 and not any("drift" in l["lesson"] for l in data["lessons"]):
                raise ValueError("Missing previous reflection")
            if n == 2:
                options = {
                    "calls": 2,
                    "filter": "def decide(view):\n    return [i for i,(a,b) in enumerate(view['items']) if a != b]",
                }
            else:
                options = {
                    "temperature": 0.4 if n == 4 else 0.5,
                    "selection": "broad" if n == 4 else "long",
                }
            return json.dumps(
                dict(
                    proposals=options,
                    hypothesis="Revise twice to limit drift"
                    if n == 2
                    else "Reduce risky target coverage",
                    policy="def decide(view):\n    return view['choices'][-1]",
                    decision=research_decision.DECISION_SOURCE.replace(
                        "'coverage'", "'quality'"
                    ),
                )
            )
        if stage == "compose":
            v = json.loads(prompt.splitlines()[-1])
            return json.dumps(dict(merge=[v["INV"][0], v["DOM"][0]]))
        if stage == "reflect":
            if n == 1 and not (self.root / "simulated-quota").exists():
                (self.root / "simulated-quota").touch()
                raise Refused("quota")
            evidence = json.loads(prompt.splitlines()[-1])
            return json.dumps(
                [
                    dict(
                        component="sampling",
                        cue="A colder sample still loses facts",
                        lesson="Check meaning drift with a second prose pass.",
                        confidence="high",
                        verdict="no observed effect",
                        citations=[evidence[0]["id"]],
                    )
                ]
            )
        if stage.startswith("prose-"):
            data = json.loads(prompt.split("\n\n", 1)[1])
            prior = data.get("prior_prose")
            if "targets" not in data:
                draft = data["ai_draft"]
                if self.bus.arm == "challenger" and n == 1 and "Jon" in draft:
                    return "unclosed output"
                for item in self.items:
                    if item["target"] in draft:
                        return draft.replace(item["target"], item["reply"])
                return draft
            parts = []
            for i, t in enumerate(data["targets"].values(), 1):
                reply = next((x["reply"] for x in self.items if x["target"] == t), t)
                if (
                    self.positive_control
                    and n == 1
                    and self.bus.arm == "base"
                    and "Jon" not in data["ai_draft"]
                ):
                    # Exercise a newly revealed failure on a previously skipped case.
                    reply = t
                if n >= 4 and self.bus.arm == "monitor":
                    reply = reply.replace(
                        "Opening the window", "As she opens the window"
                    ).replace("loose curls", "thin curls")
                if n == 1 and self.bus.arm == "hybrid":
                    reply = (
                        t
                        if "Jon" in data["ai_draft"]
                        else "A blue door banged twice in the night."
                    )
                if prior and n in (2, 3):
                    reply = (
                        reply.replace("Opening the window", "As she opens the window")
                        .replace("loose curls", "thin curls")
                        .replace("highest wooden", "highest oak")
                        .replace("parcel shifts", "parcel moves")
                    )
                parts.append(f"[P{i}] {reply}")
            return "\n".join(parts)
        if stage.startswith("fidelity-"):
            data = json.loads(prompt.splitlines()[-1])
            a, b = data["ai_draft"][:15], data["revision"][:15]
            ok = (
                n in (2, 3) or n >= 4 and self.bus.arm in ("base", "monitor")
            ) and any(
                x in data["revision"]
                for x in ("As she opens", "thin curls", "highest oak", "parcel moves")
            )
            if n == 1 and (
                self.bus.arm in ("classifier", "algorithmic")
                and "Jon" not in a
                or self.bus.arm == "two_pass"
                and "Jon" in a
            ):
                ok = True
            if n >= 4 and self.bus.arm == "base":
                ok = True
            return json.dumps(
                dict(
                    checked=data["axes"],
                    draft_quote=a,
                    revision_quote=b,
                    findings=[]
                    if ok
                    else [
                        dict(
                            kind="introduced",
                            axis="intent",
                            source="ai_draft",
                            draft_quote=a,
                            revision_quote=b,
                            source_quote=a,
                            effect="Simulated intent loss",
                        )
                    ],
                )
            )
        if stage.startswith("rating-"):
            passage = json.loads(prompt.splitlines()[-1])["passage"]
            edited = any(
                x in passage
                for x in ("As she opens", "thin curls", "highest oak", "parcel moves")
            )
            # Exercise a larger simulated cross-check on the separate confirmation path.
            high = edited and (
                self.positive_control or self.bus.config.get("first") == "temperature"
            )
            return json.dumps(
                dict(
                    scores=dict.fromkeys(DIMENSIONS, 5 if high else 4)
                    | {"characterization": 6 if edited else 5 if n >= 4 else 4},
                    dimension="voice",
                    effect="Simulated craft contrast",
                    evidence=passage[:12],
                )
            )
        raise ValueError("Unexpected simulation request")
