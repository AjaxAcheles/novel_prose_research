"""Analyze a single returned ballot locally. Never collect or infer a free-text note."""

import argparse
import base64
import json
import re
from collections import Counter

from scripts.main4.common import RUN, offline, require, sha
from scripts.main4.reader import BLIND, EXTRA, REVIEW, SIDES, build
from scripts.research_cases import local


def unique(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "Duplicate fields")
    return obj


def fields(obj, options, complete=False):
    require(type(obj) is dict and set(obj) <= set(options), "Unexpected fields")
    if complete:
        require(set(obj) == set(options), "Incomplete form")
    if isinstance(options, dict):
        require(all(v in options[k] for k, v in obj.items()), "Invalid choice")


def analyze(raw, public, key):
    require(len(raw) < 64000, "Ballot too large")
    ballot = json.loads(raw, object_pairs_hook=unique)
    fields(ballot, ("edition", "version", "answers"), True)
    require(
        ballot["edition"] == key["edition"] == public["edition"]
        and type(ballot["version"]) is int
        and ballot["version"] == 1,
        "Wrong edition",
    )
    answers = ballot["answers"]
    fields(answers, list(key["keys"]))
    report = []
    for i in public["items"]:
        uid = i["id"]
        entry = key["keys"][uid]
        a = answers.get(uid, {})
        fields(a, ["blind", "spot", "review", "locked", "firstDone", "extra", "done"])
        for flag in ("locked", "firstDone", "done"):
            require(flag not in a or a[flag] is True, "Bad lock")
        locked = a.get("locked", False)
        done = a.get("done", False)
        first = a.get("firstDone", False)
        row = {"id": uid, "block": i["block"], "preference": "missing", "complete": done}
        report.append(row)
        fields(a.get("blind", {}), BLIND, locked)
        if "spot" in a:
            s = a["spot"]
            require(
                type(s) is list
                and len(s) == 3
                and s[0] in SIDES
                and type(s[1]) is type(s[2]) is int
                and 0 <= s[1] < s[2] <= len(i[s[0]]),
                "Bad attention range",
            )
        if not locked:
            require(set(a) <= {"blind", "spot"}, "Unrevealed review")
            continue
        if first:
            require(entry["extra"], "Unexpected third option")
        if "extra" in a or (entry["extra"] and done):
            require(first, "Premature or absent third choice")
            fields(a.get("extra", {}), EXTRA, done)
        targets = list(SIDES) if i["block"] else ["change"]
        fields(a.get("review", {}), targets, first or done)
        for o in a.get("review", {}).values():
            fields(o, REVIEW, first or done)
        prefer = a["blind"]["preference"]

        def meaning(s):
            return (
                ("restoration" if s == entry["target"] else "nominated")
                if i["block"]
                else ("change" if s == entry["target"] else "source")
            )

        row.update(a["blind"])
        if prefer in SIDES:
            row["preference"] = meaning(prefer)
        row["spot"] = a.get("spot")
        if first or done:
            row["reviews"] = {meaning(s) if s in SIDES else s: v for s, v in a["review"].items()}
            if not i["block"]:
                v = a["review"]["change"]
                row["scene_only_signal"] = (
                    row["preference"] == "change"
                    and v["effect"] not in ("break", "unsure")
                    and v["polish"] == "no"
                    and v["rewrite"] == "yes"
                )
        if done and entry["extra"]:
            row["third"] = a["extra"]
    totals = []
    for block in (0, 1):
        rr = [r for r in report if r["block"] == block]
        totals.append(
            {
                "assigned": len(rr),
                "complete": sum(r["complete"] for r in rr),
                "preferences": dict(Counter(r["preference"] for r in rr)),
                "unfamiliar": dict(
                    Counter(r["preference"] for r in rr if r.get("familiar") == "no")
                ),
                "scene_only_signals": sum(r.get("scene_only_signal", False) for r in rr)
                if block == 0
                else None,
            }
        )
    return {
        "ballot_sha256": sha(raw),
        "by_block": totals,
        "rows": report,
        "authority": "Personal preference only. No safety, training, generalization or release authority.",
    }


def deck():
    build(True)
    html = local(RUN, "reader/READ.html").read_text()
    payload = re.search(r'<script id="deck" type="application/json">(.+?)</script>', html, re.S)
    require(payload, "Missing deck")
    public = json.loads(payload.group(1))
    key = json.loads(local(RUN, "reader/admin/key.json").read_bytes())
    manifest = json.loads(local(RUN, "reader/manifest.json").read_bytes())
    for item, record in zip(public["items"], manifest["items"], strict=True):
        require(
            set(item) == {"id", "A", "B", "block", "second"}
            and record["id"] == item["id"]
            and all(record[s] == sha(item[s]) for s in SIDES)
            and record["stage2"] == sha(item["second"]),
            "Mismatched rendered prose",
        )
        reveal = json.loads(base64.b64decode(item["second"], validate=True))
        k = key["keys"][item["id"]]
        require(sha(reveal["source"]) == k["draft_sha256"], "Invalid source")
        for label, d in list(reveal["diffs"].items()) + (
            [("extra", reveal["extraDiff"])] if k["extra"] else []
        ):
            old, new = reveal["source"], item[label] if label in SIDES else reveal["extra"]
            if label == "extra":
                require(sha(new) == k["extra_sha256"], "Third alternative mismatch")
            a = b = 0
            for x, y, p, q in d:
                require(
                    a <= x <= y <= len(old) and b <= p <= q <= len(new) and old[a:x] == new[b:p],
                    "Wrong diff",
                )
                a, b = y, q
            require(old[a:] == new[b:], "Wrong suffix")
    return public, key


if __name__ == "__main__":
    offline()
    parser = argparse.ArgumentParser()
    parser.add_argument("--return-file", help="Basename only, inside reader/returns")
    name = parser.parse_args().return_file
    public, key = deck()
    if name:
        require(re.fullmatch(r"folio-ballot(?: \(\d+\))?\.json", name), "Unexpected ballot name")
        result = analyze(local(RUN, "reader/returns/" + name).read_bytes(), public, key)
        print(json.dumps(result, indent=2))
    else:
        print("Reader verified. No ballots loaded.")
