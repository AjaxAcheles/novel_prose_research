"""Two unlinked, role-blind local editions. Only voluntary submitted responses enter scoring."""

import base64
import hashlib
from collections import Counter

from scripts.main4 import forms
from scripts.main4_e2a import writing_outcome as meter
from scripts.main4_redesign import judgment as j
from scripts.main4_w1 import registry as g
from scripts.main4_w1 import results
from scripts.main4_w1.registry import require

EDITIONS = ("linden", "willow")


def interleave(groups, edition):
    """Avoid adjacent repeats. Neither arm, preference nor empirical effect determines order."""
    pool = {k: list(v) for k, v in groups.items()}
    previous = None
    out = []
    while any(pool.values()):
        names = {k for k, v in pool.items() if v}
        options = names - {previous} or names
        k = min(options, key=lambda key: (-len(pool[key]), g.digest([edition, key, len(out)])))
        out.append(pool[k].pop(0))
        previous = k
    return out


def sheets(decks):
    require(len(decks) == 2, "Two orientations required")
    papers = []
    seen = set()
    for name, deck in zip(EDITIONS, decks, strict=True):
        cards = interleave(deck, name)
        for view in cards:
            require(
                set(view) == {"ticket", "preceding", "A", "B"}
                and view["A"] != view["B"]
                and view["ticket"] not in seen,
                "Nonblind or duplicate card",
            )
            seen.add(view["ticket"])
        require(
            len(set(g.digest([x["preceding"], sorted([x["A"], x["B"]])]) for x in cards))
            == len(cards),
            "Repeated edge",
        )
        papers.append({"edition": name, "book": g.digest(cards), "cards": cards})

    def oriented(index, left, right):
        return Counter(
            g.digest([x["preceding"], x[left], x[right]]) for x in papers[index]["cards"]
        )

    require(oriented(0, "A", "B") == oriented(1, "B", "A"), "Order reversal mismatch")
    return papers


def html(template, data):
    """No untrusted text in markup or executable code."""
    doc = g.local(g.CODE, template).read_text()
    require(
        doc.count("@@DATA@@") == 1 and doc.count("<script>") == 1 and doc.count("@@CSP@@") == 1,
        "Unexpected template",
    )
    logic = doc.split("<script>")[1].split("</script>")[0]
    csp = base64.b64encode(hashlib.sha256(logic.encode()).digest()).decode()
    body = g.encode(data).replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")
    return doc.replace("@@CSP@@", csp).replace("@@DATA@@", body)


def emit(decks, verify=True):
    papers = sheets(decks)
    for page in papers:
        g.matches("readings/" + page["edition"] + ".html", html("reading.html", page), verify)
    g.matches(
        "analysis/reading-bindings.json",
        [
            {
                "edition": p["edition"],
                "book": p["book"],
                "ordered_cards": [
                    {"ticket": v["ticket"], "digest": g.digest(v)} for v in p["cards"]
                ],
            }
            for p in papers
        ],
        verify,
    )
    return papers


def submitted(page, obj):
    """Pure validator for an explicitly supplied export. No filesystem, identity inference or attestation."""
    require(
        set(obj) == {"version", "book", "edition", "submission", "responses"}
        and obj["version"] == "W1.1-reading"
        and obj["book"] == page["book"] == g.digest(page["cards"])
        and obj["edition"] == page["edition"]
        and obj["submission"] in ("complete", "partial")
        and type(obj["responses"]) is list
        and 0 < len(obj["responses"]) <= len(page["cards"])
        and (obj["submission"] == "complete") == (len(obj["responses"]) == len(page["cards"])),
        "Not an explicitly submitted form or binding mismatch",
    )
    available = {x["ticket"] for x in page["cards"]}
    inbox = {}
    for item in obj["responses"]:
        raw = g.encode(item)
        parsed = forms.parse(j.READ, raw, 5000)
        code = parsed["ticket"]
        require(
            code in available and code not in inbox and len(parsed["evidence"]) <= 2,
            "Foreign or repeated reading",
        )
        inbox[code] = raw
    return inbox


def tally(log, pages, *, supplied, reviewers, checks):
    """Opt-in pure follow-up. No automatic qualification, identity claims or stored answers.

    The operator must confirm two distinct unprimed participants externally using separate
    non-identifying codes. Each support decision needs a real, separate J2b attestation.
    """
    require(
        len(pages) == len(supplied) == len(reviewers) == 2
        and tuple(p["edition"] for p in pages) == EDITIONS
        and all(forms.nonempty(x, 64) for x in reviewers)
        and len(set(reviewers)) == 2,
        "Two distinct externally confirmed readers required",
    )
    rebuilt = sheets(results.calculate(log)[3])
    require(pages == rebuilt, "Wrong packet set")
    replies = {}
    for p, obj in zip(pages, supplied, strict=True):
        replies.update(submitted(p, obj))
    require(set(checks) <= set(replies), "Foreign effect review")
    rows = []
    consumed = set()
    details = {}
    for name, work in log.reg.works.items():
        bodies, inbox, texts, _ = results.verified_inbox(log, work)
        source = meter.prepare(work, bodies)[0]
        for token, packet in j.scheduled(source, texts, meter.EDGES, meter.SEED).items():
            if packet["schema"] != j.READ:
                continue
            ticket = forms.projected(packet)["ticket"]
            if ticket in replies:
                raw = replies[ticket]
                att = checks.get(ticket)
                require(
                    att is None or (j.verified(packet, raw, att) and att.reviewer not in reviewers),
                    "Unbound or self-reviewed evidence",
                )
                inbox[token] = (raw, att)
                consumed.add(ticket)
        rows.append(meter.outcomes(work, bodies, inbox))
        details[name] = meter.assess(work, bodies, inbox)[1]["comparisons"]
    require(consumed == set(replies), "Unmatched response")
    return {
        "readings": len(consumed),
        "rows": rows,
        "direct": details,
        "aggregate": meter.aggregate(rows),
        "automatic_release": False,
        "human_identity_verified_by_code": False,
    }
