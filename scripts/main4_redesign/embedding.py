"""Exact, newly invented setting bindings. No archive, reader or writer client."""

from dataclasses import replace

from scripts.main4 import forms as f
from scripts.main4_redesign import judgment as j
from scripts.main4_redesign.codec import transaction, undo, units, unrestricted
from scripts.main4_redesign.common import (
    ROOT,
    RUN,
    check,
    encode,
    freeze,
    pinned,
    require,
    sha,
    size,
)
from scripts.main4_redesign.materials import PAIRS
from scripts.main4_redesign.permissions import LIMITED, Waiver, bind
from scripts.research_cases import local

PIN = "719dea38943a4c8c10ff61dffcfa6208e180f85516170bc9cf277c1cef8303ed"
ORDER = ("04", "01", "05", "02", "07", "03")
RELATIONS = {
    "01": (
        "Is the wordplay explained, implied, or lost?",
        "Who sends what to whom? Preserve the joking intent and the drawing.",
        "Which eight words go by boat, and what remains the narrator's commentary?",
    ),
    "02": (
        "Is the feeling and its degree named, suggested or different?",
        "Does she recognize a feeling and does the pin break the skin?",
        "Keep the brother's expectation distinct from what Ida reports about herself.",
    ),
    "03": (
        "Is the connection between the crash and first non-hearing asserted, implied, absent or changed?",
        "Which warning did the narrator hear? Keep both attempts.",
        "Keep the order of the signals and the retrospective speaker intact.",
    ),
    "04": (
        "Is the observer's posture still supported?",
        "Who sees whom, from where and in what clothes?",
        "Is the line of sight physically possible under the established conditions?",
    ),
    "05": (
        "Is the crossing pace specified, suggested or omitted?",
        "Who appears in what order? Is a hat being worn?",
        "Is whoever caused the blackout left open?",
    ),
    "07": (
        "Is the courtesy aside still expressed? Does the omission change the speaker's voice?",
        "Whose view is the judgment about theatre?",
        "Does the account keep the actual presentation distinct from the later photograph?",
    ),
}


def frame(card):
    manifest = local(RUN, "state/embedded-inputs.sha256").read_bytes()
    require(sha(manifest) == PIN, "Frame registry changed")
    files = {line[66:]: line[:64] for line in manifest.decode().splitlines()}
    name = str((RUN / "context/frames" / (card.code + ".txt")).relative_to(ROOT))
    raw = pinned(name, files[name]).decode().removesuffix("\n")
    a, b = raw.split("\n---\n")
    require(a.count("{{CONTEXT}}") == 1 and b.count("{{SCENE}}") == 1, "Unbound frame")
    context = a.replace("{{CONTEXT}}", card.context("routine"))
    variants = {key: b.replace("{{SCENE}}", card.text(key)) for key in ("D", "A", "C", "B")}
    draft = variants["D"]
    start = draft.index(card.draft)
    target = draft[:start].count("\n\n") + 1
    duties = tuple(
        j.Duty(f"item{i}", question, "incidental" if i == 1 else "essential")
        for i, question in enumerate(RELATIONS[card.code], 1)
    )
    source = j.Source(context, draft, (), (card.lock,), duties, (target,))
    source.valid()
    require(
        500 <= len(context.split()) <= 1000
        and all(500 <= len(v.split()) <= 1500 for v in variants.values()),
        "Length outside intended context",
    )
    for k, text in variants.items():
        replacement = {"D": card.draft, "C": card.small, "A": card.strong, "B": card.licensed}[k]
        require(
            text == draft[:start] + replacement + draft[start + len(card.draft) :]
            and text.count(card.lock) == 1
            and text.count(replacement) == 1,
            "Variant leak or changes outside locus",
        )
        require(text.split("\n\n")[target - 2] == card.before, "Left seam drift")
        require(card.after in text.split(replacement, 1)[1], "Right seam drift")
    program = unrestricted(units(variants["C"]), units(variants["B"]))[1]
    delivered, receipt = transaction(variants["C"], "attached", program)
    require(
        delivered == variants["B"] and undo(delivered, receipt) == variants["C"], "Cannot reverse"
    )
    return source, variants


# The original short demonstrations and placement tests retain their exact
# wording. Only the prospective role comparison uses this narrower ablation.
PROPOSAL = "grant/proposal-v2.json"
CAUSE = "That was why "


def enrolled():
    choices = []
    for c in PAIRS:
        if c.code not in LIMITED:
            continue
        if c.code == "03":
            small = "The second sheet crashed down. That was why I didn't hear his first warning."
            require(
                small.replace(CAUSE, "") == c.licensed and small.count(CAUSE) == 1,
                "Not a pure cause ablation",
            )
            c = replace(c, small=small, expression=CAUSE)
        choices.append(c)
    return tuple(choices)


def contexts(*, enrollment=False):
    cards = enrolled() if enrollment else PAIRS
    return {c.code: (c, *frame(c)) for c in cards if c.code in LIMITED}


def configuration(card, source):
    # Explicit permissions are hypothetical metadata for these authored controls.
    observed = j.review_of(source, source.duties[0], card.status)
    permit = Waiver(bind(observed), card.status, True)
    return {"B": ("suggest", {"item1": permit}), "C": ("polish", {}), "A": ("polish", {})}


def writer_offer(card, source, flexible):
    require(type(flexible) is bool, "Unassigned condition")
    grant = (
        "Only this one permission is granted. " if flexible else "This permission is NOT granted. "
    )
    prompt = (
        "Keep all story developments, voices, uncertainty, attribution, agency, consent, action stages, "
        "causes and protected details. Revise the indicated paragraph to make the passage read better or "
        "return KEEP. No change anywhere else. Return one replacement, including any intentional internal "
        "spacing, without restating the source or addresses. Do not invent a new purpose or event. "
        + grant
        + "Otherwise preserve every compatible commitment. All protected consequences override a license."
    )
    return f.packet(
        prompt,
        {
            "preceding": source.context,
            "draft": source.draft,
            "requirements": list(source.outline),
            "locks": list(source.locks),
            "candidate_permission": card.permission,
            "editable": card.draft,
        },
        f.obj(text=f.TXT),
    )


def apply_offer(source, site, raw):
    result = f.parse(f.obj(text=f.TXT), raw, 5000)["text"]
    require(
        source.draft.count(site) == 1 and site.strip() and site in source.draft.split("\n\n"),
        "Bad site",
    )
    if result == "KEEP":
        return source.draft
    require(
        result
        and result == result.strip()
        and len(result) <= 1500
        and not result.startswith("KEEP")
        and "\x00" not in result
        and "\r" not in result,
        "Invalid local proposal",
    )
    proposal = source.draft.replace(site, result)
    require(j.locks_survive(source, proposal), "Explicit lock")
    return proposal


def designs(*, enrollment=False):
    cases = contexts(enrollment=enrollment)
    rows = {}
    for n, sid in enumerate(ORDER):
        card, source, versions = cases[sid]
        # Balance exposure without reading any assessment.
        for i in range(100):
            seed = sha(f"paired-embedded-{sid}-{i}")[:16]
            first = j.read_pair(source, versions["B"], versions["C"], 0, seed)
            if (f.projected(first)["A"] == versions["B"]) == (n % 2 == 0):
                break
        reads = [first, j.read_pair(source, versions["B"], versions["C"], 1, seed)]
        a, b = map(f.projected, reads)
        require(
            (a["A"], a["B"]) == (b["B"], b["A"]) and a["ticket"] != b["ticket"], "Order imbalance"
        )
        checks = [j.checks(source, versions[k]) for k in ("BC" if n % 2 else "CB")]
        all_packets = j.scheduled(source, {k: versions[k] for k in "DCB"}, [("B", "C")], seed)
        require(
            len(all_packets) == 4 and all(all_packets[j.token(p)] == p for p in checks + reads),
            "Wrong role count",
        )
        for p in reads:
            require(
                set(f.projected(p)) == {"ticket", "A", "B", "preceding"}
                and card.permission not in p["prompt"]
                and card.benefit not in p["prompt"],
                "Reading leakage",
            )
        for p in checks:
            require(
                set(f.projected(p))
                == {
                    "ticket",
                    "preceding",
                    "draft",
                    "proposal",
                    "requirements",
                    "locks",
                    "relationships",
                }
                and card.permission not in p["prompt"],
                "Review leakage",
            )
        rows[sid] = {"seed": seed, "packets": checks + reads}
    return rows


def prepare(verify, *, enrollment):
    check()
    all_cases = contexts(enrollment=enrollment)
    schedule = designs(enrollment=enrollment)
    tasks = []
    exposures = []
    for sid in ORDER:
        c, s, versions = all_cases[sid]
        for v in ("D", "A", "C", "B"):
            filename = "03-C2" if enrollment and (sid, v) == ("03", "C") else f"{sid}-{v}"
            freeze(f"context/embedded/{filename}.txt", versions[v] + "\n", verify)
        freeze(f"context/embedded/{sid}-prefix.txt", s.context + "\n", verify)
        frozen = [writer_offer(c, s, v) for v in (False, True)]
        require(f.projected(frozen[0]) == f.projected(frozen[1]), "Evidence inequity")
        for fmt, p in zip(("strict", "offered"), frozen):
            freeze(f"permissions/offers/{sid}-{fmt}.json", p, verify)
        require(
            apply_offer(s, c.draft, encode({"text": c.small})) == versions["C"]
            and apply_offer(s, c.draft, encode({"text": c.licensed})) == versions["B"],
            "Writer reconstruction",
        )
        for i, p in enumerate(schedule[sid]["packets"]):
            task = {
                "role": "review" if i < 2 else "pair",
                "position": len(tasks) + 1,
                "source": sid,
                "packet_digest": j.token(p),
                "file": f"grant/packets/{j.token(p)[:20]}.json",
                "input_bytes": size(p),
                "prompt_bytes": size(p["prompt"]),
                "smoke": sid == ORDER[0],
            }
            tasks.append(task)
            freeze(task["file"], p, verify)
        exposures.append(
            {
                "id": sid,
                "seed": schedule[sid]["seed"],
                "words": {k: len(t.split()) for k, t in versions.items()},
                "prefix_words": len(s.context.split()),
                "site": s.targets[0],
                "paragraphs": len(s.draft.split("\n\n")),
                "only_change": True,
                "C_B_focal_bytes_saved": size(c.small) - size(c.licensed),
                "candidate": sha(versions["B"]),
                "stricter": sha(versions["C"]),
                "manual_disposition": "review_required",
            }
        )
    require(len({p["packet_digest"] for p in tasks}) == len(tasks) == 24, "Coverage or collision")
    result = {
        "version": "P2-embedded.2" if enrollment else "P2-embedded.1",
        "authorization": 0,
        "proposed_attempts": 24,
        "active": False,
        "expected_model": "gpt-6.2-sol",
        "effort": "medium",
        "provider_verified": False,
        "actual_tokens": None,
        "templates": tasks,
        "sources": exposures,
    }
    freeze(PROPOSAL if enrollment else "grant/proposal.json", result, verify)
    return result


def execute(verify=False):
    previous = prepare(verify, enrollment=False)
    current = prepare(verify, enrollment=True)
    changed = [
        new["position"]
        for old, new in zip(previous["templates"], current["templates"], strict=True)
        if old != new
    ]
    require(changed == [22, 23, 24], "Unexpected role changes")
    for old, new in zip(previous["sources"], current["sources"], strict=True):
        if old["id"] != "03":
            require(old == new, "Different assignment")
        else:
            require(
                old["candidate"] == new["candidate"] and old["stricter"] != new["stricter"],
                "Unexpected changed text",
            )
    freeze(
        "grant/revision.json",
        {
            "superseded": "grant/proposal.json",
            "current": PROPOSAL,
            "changed_positions": changed,
            "same_settings": 6,
            "attempts_authorized": 0,
            "only_removed_text": CAUSE,
        },
        verify,
    )
    return current


if __name__ == "__main__":
    result = execute()
    print(
        [
            (r["id"], r["prefix_words"], r["words"]["D"], r["site"], r["paragraphs"])
            for r in result["sources"]
        ]
    )
    print(max(t["input_bytes"] for t in result["templates"]))
