"""One-shot, blinded rd-v2 evaluation only. Never import into a candidate or fitter."""
import argparse
import hashlib
import json
import math
import re
import tempfile
from collections import Counter
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

from scripts import candidate_isolation, evaluate_prose, research_bias as source
from scripts.prose_common import read_json, words, write_json
from scripts.prose_reward import DIMENSIONS, TIE_THRESHOLD
from scripts.research_cases import digest
from scripts.research_ledger import transaction
from scripts.research_signals import signals
from scripts.research_split import BASE, sha
from scripts.story_contract import JUDGE, STORY_RUBRIC

DEST = BASE.parent / "rd-v2/bias-audit"
CAP = 96
MODEL = "codex_cli/gpt-6.2-sol"
PLAN = source.AUDIT / "proposed-24.json"
SCORES = source.DATA / "offline_v1/wqrm.json"
EXTRA = source.AUDIT / "rank-wqrm.json"
PINS = {
    PLAN: "b65d46742dc3b7f6fc756e483b1758b1d5a78f97817c1cf36cb777546ec4497e",
    SCORES: "6df217bce28f27869df4da34a36092dab8f75d43658cff676a156ef6ece5533a",
    EXTRA: "d733d88f395a3fb84cb569ab26496ea3cf1542eb499d8482f61e93561527038b",
}


def require(ok, why):
    if not ok:
        raise ValueError(why)


class Captured(Exception):
    pass


class OneReply:
    """Reuse the exact independent rubric without admitting its schema repair loop."""
    model = MODEL

    def __init__(self, answer=None):
        self.answer = answer
        self.prompt = None

    def call(self, prompt, context, label):
        if self.prompt is not None:
            raise ValueError("Invalid rating, repairs forbidden")
        require(context is None and label.endswith("-json-1"), "Unexpected judge context")
        self.prompt = prompt
        if self.answer is None:
            raise Captured
        return SimpleNamespace(text=self.answer)


def blind(text, repeat):
    judge = OneReply()
    try:
        evaluate_prose._rating(text, judge, "", repeat, STORY_RUBRIC)
    except Captured:
        prompt = judge.prompt
        require(json.loads(prompt.split("\n\n", 1)[1]) == {"passage": text}, "Leakage")
        require(not re.search(r"(?i)human[-_ ](?:written|edited|majority)|ai[-_ ](?:edited|generated)|"
                              r"postedit|preedit|ranking_batch", prompt), "Label hint")
        return prompt
    raise ValueError("Unexpected rating cache")


def weighted(text, repeat, answer):
    result = evaluate_prose._rating(text, OneReply(answer), "", repeat, STORY_RUBRIC)
    return sum(round(100 * w) * result["scores"][k] for k, w in DIMENSIONS.items()) / 100


def assignments():
    require(JUDGE == MODEL and CAP == 96 and TIE_THRESHOLD == .35, "Rubric drift")
    for p, pin in PINS.items():
        require(sha(p) == pin, "Frozen evidence changed")
    plan = read_json(PLAN)
    items = plan["items"]
    cells = Counter((i["human_majority"], i["band"], i["cleaner"]) for i in items)
    require(len(cells) == 12 and set(cells.values()) == {2} and plan["max_if_approved"] == CAP,
            "Unbalanced manifest")
    pool = {digest([i, t]): (t, v) for i, t, v, _ in source.ranking(
        read_json(source.LOCK)["portfolio_acquisition"]) if len(v) == 3}
    scores = read_json(SCORES)["scores"] | read_json(EXTRA)
    rows, jobs = [], []
    for item in items:
        key = item["key"]
        t, votes = pool[key]
        a, b = t["Human-edited"], t["AI-edited"]
        majority = sum(v.index("Human-edited") < v.index("AI-edited") for v in votes) >= 2
        ratio = len(words(a)) / len(words(b))
        sig = signals(b, a)
        cleaner = sig["candidate_slop"] < sig["draft_slop"]
        band = "short" if ratio < .9 else "long" if ratio > 1.1 else "same"
        require(item == dict(key=key, human_majority=majority, band=band, cleaner=cleaner),
                "Blind blocks changed")
        rows.append(dict(**item, length_ratio=ratio,
                         wqrm=scores[source.fingerprint(a)]-scores[source.fingerprint(b)],
                         slop=sig["draft_slop"]-sig["candidate_slop"], style=sig["human_delta"]))
        group = []
        for repeat in range(2):
            for side, text in enumerate((a, b)):
                prompt = blind(text, repeat)
                require(key not in prompt, "Opaque key leaked")
                token = digest([MODEL, STORY_RUBRIC, key, side, repeat, prompt])
                group.append((token, key, side, repeat, text, prompt))
        jobs.extend(sorted(group))
    require(len({j[0] for j in jobs}) == len(jobs) == CAP, "Missing or duplicate attempt")
    require(len({j[5] for j in jobs}) == 48, "Duplicate passages")
    contract = dict(model=MODEL, rubric=STORY_RUBRIC, limit=CAP, retries=0, pairs=len(rows),
                    cells=len(cells), per_cell=2, independent_per_passage=2, weights=DIMENSIONS,
                    cutoff=TIE_THRESHOLD, manifest=sha(PLAN), code=sha(Path(__file__)),
                    isolation=sha(Path(candidate_isolation.__file__)), rows=digest(rows),
                    requests={j[0]: hashlib.sha256(j[5].encode()).hexdigest() for j in jobs})
    return rows, jobs, contract


def stop_reason(attempts):
    if any(r["state"] in ("pending", "quota", "transport") for r in attempts.values()):
        return "dispatch blocked"
    if sum(r["state"] == "invalid" for r in attempts.values()) * 10 > len(attempts):
        return "malformed rate"
    if len(attempts) >= CAP:
        return "cap"


def dispatch(job, contract):
    token, _, _, repeat, text, prompt = job
    path = DEST / "raw" / (token + ".json")
    with transaction(DEST, "ledger", dict(binding=digest(contract), attempts={})) as state:
        attempts = state["attempts"]
        require(state["binding"] == digest(contract) and not stop_reason(attempts)
                and token not in attempts and not path.exists(), "No repeat or extra dispatch")
        attempts[token] = dict(state="pending", prompt=contract["requests"][token])
    record = {"state": "transport"}
    try:
        with tempfile.TemporaryDirectory() as tmp:
            answer = candidate_isolation.codex_isolated(
                MODEL, prompt, candidate=Path(tmp), sources={}, audit=path, edit=False,
                timeout=240, retry_quota=False)
        raw = read_json(path)
        require(raw["channel"]+"/"+raw["model"] == MODEL and raw["returncode"] == 0
                and raw["answer"] == answer, "Protocol mismatch")
        try:
            value = weighted(text, repeat, answer)
            record.update(state="ok", value=value)
        except (ValueError, TypeError, KeyError):
            record.update(state="invalid")
    except Exception as exc:
        if re.search("quota|limit|429|capacity", str(exc), re.I):
            record.update(state="quota")
        elif path.exists() and read_json(path).get("returncode") == 0 and not read_json(path).get("answer"):
            record.update(state="invalid")
        record["exception"] = type(exc).__name__
    if path.is_file():
        record["sha256"] = sha(path)
    with transaction(DEST, "ledger", {}) as state:
        attempts = state["attempts"]
        require(attempts[token]["state"] == "pending", "Receipt collision")
        attempts[token].update(record)
    print(len(attempts), token[:12], record["state"], flush=True)
    return stop_reason(attempts)


def stats(rows, metric="codex"):
    vals = [r[metric] for r in rows if metric in r]
    signed = [r[metric] * (1 if r["human_majority"] else -1) for r in rows if metric in r]
    cutoff = TIE_THRESHOLD if metric == "codex" else 0
    if not vals:
        return dict(n=0)
    return dict(n=len(vals), mean_human_minus_ai=mean(vals),
                agreement=sum(x > cutoff for x in signed), ties=sum(abs(x) <= cutoff for x in signed),
                ai_preferred=sum(x < -cutoff for x in vals), human_preferred=sum(x > cutoff for x in vals),
                continuous_agreement=mean(1 if x>0 else .5 if x==0 else 0 for x in signed))


def report(rows, jobs, contract):
    ledger = read_json(DEST/"ledger.json")
    attempts = ledger["attempts"]
    require(ledger["binding"] == digest(contract) and set(attempts) <= set(contract["requests"]),
            "Changed run")
    values = {}
    for token, key, side, repeat, text, prompt in jobs:
        if token not in attempts:
            continue
        rec = attempts[token]
        require(rec["prompt"] == contract["requests"][token], "Prompt drift")
        raw = DEST / "raw" / (token+".json")
        if "sha256" in rec:
            require(sha(raw) == rec["sha256"], "Response drift")
        if rec["state"] == "ok":
            val = weighted(text, repeat, read_json(raw)["answer"])
            require(val == rec["value"], "Rating drift")
            values[key, side, repeat] = val
    for r in rows:
        if all((r["key"], s, i) in values for s in (0,1) for i in (0,1)):
            r["codex"] = round(mean(values[r["key"],0,i]-values[r["key"],1,i] for i in (0,1)),6)
    complete = [r for r in rows if "codex" in r]
    metrics = ("codex", "wqrm", "slop", "style")
    out = dict(calls=len(attempts), states=Counter(r["state"] for r in attempts.values()),
               matched={m:stats(complete,m) for m in metrics}, frozen={m:stats(rows,m) for m in metrics},
               rows=rows, cells=[])
    lines = ["# Anonymous independent evaluation", "",
             f"{len(attempts)} reserved calls. {len(complete)}/24 complete pairs. No retries.",
             "Signed delta is human edit minus AI edit. Agreement and ties are counts with the inclusive ±0.35 band. No partial pair is imputed.",
             "", "|Majority|Human length|Fewer markers|N|Δ|Agreed|Ties|AI chosen|",
             "|---|---|---|---:|---:|---:|---:|---:|"]
    for key in sorted({(r["human_majority"], r["band"], r["cleaner"]) for r in rows}):
        subset = [r for r in rows if (r["human_majority"],r["band"],r["cleaner"]) == key]
        x = stats(subset)
        out["cells"].append(dict(cell=key, **x))
        lines.append(f"|{'Human' if key[0] else 'AI'}|{key[1]}|{key[2]}|{x['n']}|" +
                     (f"{x['mean_human_minus_ai']:+.3f}|{x['agreement']}|{x['ties']}|{x['ai_preferred']}|"
                      if x["n"] else "—|—|—|—|"))
    lines.extend(["", "Continuous sign agreement credits exact ties by half. Only the Codex decision column uses a ±0.35 band. Other metrics use zero.", "",
                  "|Same complete pairs|N|Mean Δ|Sign agreement|Decision agreement|Tie|AI|Human|",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for m,x in out["matched"].items():
        if x["n"]:
            lines.append(f"|{m}|{x['n']}|{x['mean_human_minus_ai']:+.4f}|{x['continuous_agreement']:.1%}|"
                         f"{x['agreement']}|{x['ties']}|{x['ai_preferred']}|{x['human_preferred']}|")
    out["length"] = {b:stats([r for r in complete if r["band"] == b]) for b in ("short","same","long")}
    if len(complete) == 24:
        # Pre-specified two-sided exact sign test on discordant AI vs human preferences.
        x = stats(complete)
        n = 24-x["ties"]
        k = min(x["human_preferred"],x["ai_preferred"])
        p = min(1.,2*sum(math.comb(n,i) for i in range(k+1))/2**n)
        out["sign_p"] = p
        lines += ["",f"Two-sided exact sign test on {n} decisive pairs, p = {p:.4f}.",
                  "The sample is deliberately balanced. Passage quality, shared source and length can confound direction. This is not a population estimate."]
        for band,v in out["length"].items():
            lines.append(f"- Human length {band}, mean Δ {v['mean_human_minus_ai']:+.3f}, {v['ai_preferred']} AI choices and {v['ties']} ties out of {v['n']}.")
    write_json(DEST/"results.json", out)
    (DEST/"REPORT.md").write_text("\n".join(lines)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("preflight", "live", "report"))
    args = parser.parse_args()
    rows, jobs, contract = assignments()
    manifest = DEST/"preflight.json"
    if args.mode == "preflight":
        require(not (DEST/"ledger.json").exists(), "Cannot replace preflight after dispatch")
        write_json(manifest, contract)
        print(digest(contract), len(rows), len(jobs), "blinded, zero calls")
        return
    require(read_json(manifest) == contract, "Repeat preflight before any dispatch")
    if args.mode == "live":
        require(not (DEST/"ledger.json").exists(), "One shot only")
        candidate_isolation.probe_isolation()
        for job in jobs:
            if dispatch(job, contract):
                break
    report(rows, jobs, contract)


if __name__ == "__main__":
    main()
