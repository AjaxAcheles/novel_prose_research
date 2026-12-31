"""Invented, scripted exercises. These choices are fixtures, never reader or writer evidence."""

from __future__ import annotations

import argparse
from pathlib import Path

from scripts import story_contract as v5
from scripts.main4.common import encode, sha
from scripts.main4_calibration import controlled, reading
from scripts.main4_readers import discovery as d

ITEMS = (
    ("ticket", "the ferry coughed against the pier", "the gangway chain rattled on the boards"),
    ("envelope", "the doctor set the kettle down", "the cups knocked against the saucers"),
    ("photograph", "the bailiff began calling the names", "the hinges squealed at the other end"),
    ("badge", "the shutters slammed against the wall", "a chair scraped across the floor upstairs"),
    ("coin", "the porter dragged the trolley outside", "the switch clicked in the ticket office"),
    (
        "ring",
        "the engine sputtered under the tarpaulin",
        "the water slapped against the little boat",
    ),
    ("receipt", "the clerk put the stamp away", "the lock turned in the front door"),
    ("match", "the rope snapped behind the shed", "the dogs scratched at the garden gate"),
)


def example(i, clean=False):
    obj, noise, after = ITEMS[i]
    x = f"I listened to the sound as {noise} from where I stood in the rain."
    y = f"I slipped the {obj} into my pocket and rubbed the mark it left on my palm."
    z = f"I kept my eyes on the road until {after}."
    plain = x.replace("listened to the sound as", "listened as")
    joined = f"I stood in the rain, listening as {noise}, and slipped the {obj} into my pocket and rubbed the mark it left on my palm."
    ctx = "I was due at the gate before dawn."
    draft = " ".join((x, y, z))
    if clean:
        draft = draft.replace("listened to the sound as", "listened as")
    case = d.source("invented-" + str(i), dict(context_before=ctx, ai_draft=draft), clean=clean)
    return case, dict(
        slots=plain,
        paragraph=joined + " " + z,
        unsafe=x.replace("listened to the sound", "watched"),
        old="listened to the sound as",
        short="listened as",
        long="stood in the rain, listening",
    )


def item(packet, value):
    tag = sha(encode(packet))
    return dict(request=tag, session="scripted-" + tag, response=encode(value))


def add(tape, packet, value):
    x = item(packet, value)
    if x["request"] in tape:
        assert tape[x["request"]] == x
    tape[x["request"]] = x


def answer(choice, a, b):
    obj = dict(
        choice=choice,
        confidence="high",
        extent="line",
        cost="none",
        tradeoff="",
        evidence=[],
        voice="equal",
        rhythm=choice if choice in ("A", "B") else "equal",
        subtext="equal",
        repetition="equal",
        pacing="equal",
        diction="equal",
    )
    if choice in ("A", "B"):
        obj["evidence"] = [
            dict(
                a=a,
                b=b,
                effect="The verb brings the sound forward without the introductory phrasing.",
            )
        ]
    return obj


def ballots(ctx, a, b, x, y, decision):
    for i, p in enumerate(reading.pair(ctx, a, b)):
        choice = {"gain": "AB", "loss": "BA", "split": "AA"}.get(decision)
        obj = answer(choice[i] if choice else "equal", *(y, x) if i else (x, y))
        yield p, obj


def supply(tape, index, kind, *, method="paragraph", clean=False):
    c, v = example(index, clean)
    data = c["data"]
    t = data["ai_draft"]
    candidates = {}
    for k in ("slots", method) if kind != "challenge" else (method,):
        is_slot = k == "slots"
        s = kind if is_slot else "keep" if clean or kind == "keep" else "merge"
        if not is_slot and kind == "same":
            s = "same"
        value = (
            "KEEP"
            if s in ("keep", "abstain")
            else v["unsafe"]
            if s == "harm"
            else (
                v["slots"]
                if is_slot
                else t.replace("listened to the sound as", "listened as")
                if s == "same"
                else v["paragraph"]
            )
        )
        raw = (
            dict(sentence_1=value, sentence_2="KEEP", sentence_3="KEEP")
            if is_slot
            else dict(paragraph=value)
        )
        add(tape, d.writer(c, k), raw)
        proposal = d.assemble(c, k, encode(raw))
        if value == "KEEP":
            continue
        assert proposal["allow_judgment"], proposal["status"]
        revised = proposal["text"]
        finding = dict(
            axis="action",
            kind="introduced",
            source="ai_draft",
            source_quote="listened to the sound",
            draft_quote="listened to the sound",
            revision_quote="watched",
            effect="The sense changes from hearing to vision.",
        )
        vote = dict(
            checked=list(v5.AXES),
            draft_quote="palm",
            revision_quote="palm",
            findings=[finding] if s == "harm" else [],
        )
        add(tape, controlled.packet(dict(data, revision=revised), "v5"), vote)
        if s == "harm":
            continue
        candidates[k] = revised
        decision = (
            "split"
            if kind == "split"
            else "tie"
            if kind == "tie"
            else "loss"
            if kind == "loss"
            else "gain"
        )
        for p, obj in ballots(
            data["context_before"],
            revised,
            t,
            v["short" if is_slot or s == "same" else "long"],
            v["old"],
            decision,
        ):
            add(tape, p, obj)
    if len(set(candidates.values())) == 2 and kind not in ("loss", "split", "tie"):
        for p, obj in ballots(
            data["context_before"],
            candidates[method],
            candidates["slots"],
            v["long"],
            v["short"],
            "gain",
        ):
            add(tape, p, obj)
    return c


def exercise(kinds=("harm", "both"), *, transfer=True):
    tape = {}
    tests = []
    method = "paragraph"
    training = []
    for i, k in enumerate(kinds):
        training.append(supply(tape, i, k, method=method))
        if k in ("same", "keep"):
            method = "fusion"
    if transfer:
        tests = [
            supply(tape, 6, "challenge", method=method),
            supply(tape, 7, "challenge", method=method, clean=True),
        ]
    return training, tests, tape


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("directory", type=Path)
    args.add_argument("--mode", choices=(d.MODE,), required=True)
    a = args.parse_args()
    for name, kinds in (
        ("challenge", ("harm", "both")),
        ("adapt", ("same", "both")),
        ("absence", ("abstain", "abstain")),
        ("flat", ("loss", "loss")),
        ("splits", ("split", "split")),
        ("retire", ("loss",) * 6),
    ):
        path = a.directory / name
        path.mkdir(mode=0o700)
        out = d.run(path, *exercise(kinds), mode=a.mode)
        print(
            encode(
                dict(
                    exercise=name,
                    status=out["status"],
                    method=out["method"],
                    charges=out["accounting"],
                    rounds=len(out["rounds"]),
                    transfer=len(out["transfer"]),
                )
            )
        )
