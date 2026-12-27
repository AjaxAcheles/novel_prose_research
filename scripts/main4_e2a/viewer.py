"""Local text comparison and actual evidence only. Never opens or writes personal responses."""

from scripts.main4_e2a import report
from scripts.main4_e2a.common import CODE, encode, require, sha
from scripts.main4_redesign.viewer import TITLES, diff

RISK = {
    "01": (
        "Does the drawing carry the joke?",
        "The bill, the promised joke, eight paid words and two gold teeth support the pun. The line about the mint could also be mistaken for a new job.",
    ),
    "02": (
        "Whose feeling is it?",
        "Her brother anticipates disappointment. Ida herself recognizes a feeling. The cut asks the gesture and earlier prose to supply its name and depth.",
    ),
    "03": (
        "Is the cause still clear?",
        "Only “That was why ” disappears. The report still gives two attempts and hearing the second. A listener could understand sequence without the causal explanation.",
    ),
    "04": (
        "Does the sighting need a seat?",
        "The yard is visible from every corner. The man who used to sit there was a different worker. A seat might still affect how we picture Caro looking up at her son.",
    ),
    "05": (
        "Does speed make Luis a suspect?",
        "The last bars and the blackout delimit the beat. They do not identify who switched the lights. Hurrying might add tension without functioning as a signal.",
    ),
    "07": (
        "Is politeness the joke?",
        "The minutes preserve the secretary's own opinion and a later reenactment. Removing the apology might sharpen the pause or cost the narrator a distinctive manner.",
    ),
}


def payload():
    reg, log = report.reconcile()
    filed = report.results(reg, log)
    cards = []
    for i, s in enumerate(filed["settings"]):
        sid = s["setting"]
        c, src, v = reg.cases[sid]
        head, tail = src.draft.split(c.draft)
        short_head = head.split("\n\n")[-2]
        short_tail = tail.split("\n\n")[1]
        require(
            short_head == c.before
            and short_tail == c.after.split("\n\n")[0]
            and all(
                head + line + tail == v[k]
                for k, line in (("D", c.draft), ("C", c.small), ("B", c.licensed))
            ),
            "Presentation drift",
        )
        segments = diff(c.small, c.licensed)
        roles = filed["assignments"][i * 4 : i * 4 + 4]
        cards.append(
            {
                "id": sid,
                "name": TITLES[sid],
                "setting": s,
                "question": RISK[sid][0],
                "note": RISK[sid][1],
                "prefix": src.context,
                "before": c.before,
                "after": c.after,
                "D": c.draft,
                "B": c.licensed,
                "C": c.small,
                "permission": c.permission,
                "lock": c.lock,
                "head": head,
                "tail": tail,
                "segments": segments,
                "roles": roles,
                "words": {k: len(v[k].split()) for k in "DCB"},
                "whole": {k: sha(v[k]) for k in "DCB"},
            }
        )
    evidence = log.receipts[1]
    return {
        "cards": cards,
        "ledger": filed["ledger"],
        "events": [[x["kind"], x["at"], x["id"]] for x in log.events],
        "receipt": evidence["id"],
        "bounds": filed["result"]["bounds"],
    }


def execute(verify=False):
    raw = (CODE / "evidence.html").read_text()
    require(raw.count("@@RECORDS@@") == 1, "Invalid template")
    x = payload()
    page = raw.replace("@@RECORDS@@", encode(x).replace("<", r"\u003c"))
    require(
        all(
            p not in page
            for p in (
                "fetch(",
                "localStorage",
                "<form",
                "<iframe",
                "src=",
                "https://",
                "http://",
                "XMLHttpRequest",
                "sendBeacon",
                "<img",
            )
        ),
        "Not a self-contained page",
    )
    return report.artifact("COMPARE.html", page, verify)


if __name__ == "__main__":
    print(execute())
