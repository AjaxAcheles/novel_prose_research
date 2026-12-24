"""Reconstruct the original assignments from the exact request bytes, offline."""
import json
import sqlite3
from contextlib import closing
from collections import Counter

from scripts.datasets.registry import ROOT, canonical, require
from scripts.datasets.isolation import fingerprint
from scripts.prose_common import json_reply
from scripts.prose_reward import DIMENSIONS
from . import MODEL, load, select
from .checkpoints import compare

REPAIR = "\nReturn only JSON conforming to the requested fields. Use exact quotes and paired evidence for each nonzero dimension."


def unpack(prompt):
    prefix, data = prompt.split("\n\n" if "\n\n" in prompt else r"\n\n", 1)
    return prefix, json.loads(data)


def audit():
    folder = ROOT / "public_calibration"
    version = (folder/"version").read_text()
    frozen = json.loads((folder/"results.json").read_text())
    require(fingerprint(canonical(frozen["config"])) == version, "changed smoke config")
    sample = select(load()[0])
    stats = Counter()
    digests = set()
    with closing(sqlite3.connect(f"file:{folder}/smoke.sqlite?mode=ro", uri=True)) as db:
        for row in sample:
            prompts = []
            class Capture:
                def request(self, judge, prompt, label, validate):
                    prompts.append((prompt,label))
                    return "Tie", 0, dict.fromkeys(DIMENSIONS,0), []
            compare(row, Capture(), version, 17)
            ballots = []
            observed = []
            for prompt, label in prompts:
                _, data = unpack(prompt)
                pair = (data["A"], data["B"])
                require(pair in [row["sides"], row["sides"][::-1]], "incorrect payload")
                observed.append(pair)
                key = fingerprint(canonical([MODEL, label, prompt]))
                history = db.execute("SELECT request,state,reply FROM attempts WHERE vote=? ORDER BY id",
                                     (key,)).fetchall()
                require(history and history[-1][1] == "valid", "missing vote")
                for i,(request,state,text) in enumerate(history):
                    require(request == fingerprint(prompt+REPAIR*i), "changed retry")
                    require(request not in digests, "duplicate request")
                    digests.add(request)
                    if i < len(history)-1:
                        require(state=="invalid" and text is None, "invalid repair history")
                        stats["repairs"] += 1
                value = json_reply(history[-1][2])
                side = value["preference"]
                chosen = data.get(side)
                ballots.append((side, .5 if side=="Tie" else int(chosen==row["sides"][0])))
                stats["raw_"+side] += 1
                stats["preference_first"] += next(iter(value)) == "preference"
                delta = sum(round(w*100)*value["dimensions"][k] for k,w in DIMENSIONS.items())
                stats["craft_A"] += delta>0
                stats["craft_B"] += delta<0
                stats["zero_margin"] += value["margin"] == 0
            require(observed[0]==observed[1][::-1], "failed swap")
            raw, scores = map(list,zip(*ballots))
            decision = {0:"other", .5:"other", 1:"Tie", 1.5:"candidate", 2:"candidate"}[sum(scores)]
            require(dict(raw=raw,normalized=scores,decision=decision) == frozen["results"][row["id"]],
                    "orientation or aggregation bug")
            stats["reversed_pairs"] += 1
    require(len(digests)==83 and len(sample)==40, "incomplete smoke audit")
    return dict(stats)


if __name__ == "__main__":
    print(json.dumps(audit(),indent=2))
