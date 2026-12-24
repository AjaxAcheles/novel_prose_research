"""Trusted, train-only TMAS pilot. No benchmark export or promotion path."""
from collections import Counter, defaultdict
import json
import re
from itertools import accumulate

from scripts.datasets.build_calibration import LOCK_SHA
from scripts.datasets.ingest import digest
from scripts.datasets.isolation import fingerprint, tokens
from scripts.datasets.overlap import grams, local_texts
from scripts.datasets.registry import ROOT, LOCK, canonical, require
from scripts.prose_common import words, read_json

WORK=ROOT/"tmas_pilot_v1"
TIERS=("poor","mediocre","strong","poor","mediocre")
SEED="tmas-train-window-v1"


def inventory():
    require(digest(LOCK)==LOCK_SHA,"changed source lock")
    src=read_json(LOCK)["portfolio_acquisition"]["tmas"]
    check=src["checks"]
    # Reuse the exact Phase 0 scan only when all texts and local references match.
    refs=[(kind,fingerprint(text)) for kind,text in local_texts()]
    require(fingerprint(str(refs))==check["local_overlap"]["local_hash"],"repeat local overlap audit")
    reject=read_json(ROOT/"tmas-quarantine.json")
    require(reject==["train/example_031","train/example_086","train/example_105","train/example_117",
                     "validation/example_026","validation/example_027","validation/example_051"],"quarantine drift")
    require(src["user_authorized"] is True,"TMAS permission missing")
    train={}
    seen=defaultdict(set)
    sizes={}
    parent={}
    def find(k):
        while k!=parent[k]:
            parent[k]=parent[parent[k]]
            k=parent[k]
        return k

    def link(a,b):
        parent[find(a)]=find(b)

    premises={}
    def premise(prompt):
        opening=" ".join(tokens(prompt.split(".")[0]))
        for term in ("insomnia","never been to before","coming to","another version of",
                     "two strangers","hidden room","sensory details","the sun doesn t rise"):
            if term in opening:
                return term
        return opening
    # Held-out text is only used for local exclusion. Never return held-out rows.
    for split,n in (("train",123),("validation",52),("test",55)):
        f=check[split]
        path=ROOT/f["path"]
        require(path==ROOT/("train" if split=="train" else "eval")/"tmas"/src["revision"]/(split+".jsonl")
                and not path.is_symlink() and digest(path)==f["sha256"],"partition drift")
        rows=list(map(json.loads,path.read_text().splitlines()))
        require(len(rows)==n,"split changed")
        for r in rows:
            key=split+"/"+r["example_id"]
            parent[key]=key
            topic=premise(r["inputs"])
            link(key,premises.setdefault(topic,key))
            if split=="train":
                train[key]=r
            for field in ("inputs","targets"):
                value=r[field]
                k=(key,field)
                shingles=set(grams(value))
                sizes[k]=len(shingles)
                matches=Counter(other for gram in shingles for other in seen[gram] if other[0]!=key)
                exact="hash:"+fingerprint(" ".join(tokens(value)))
                for other in seen[exact]:
                    link(key,other[0])
                for other,count in matches.items():
                    # Prompt suffixes reuse generic word-count and POV instructions.
                    # Link them by premise, exact hash or containment, not formatting phrases.
                    if field==other[1]=="inputs" and 2*count<min(sizes[k],sizes[other]):
                        continue
                    if count>=3 or 2*count>=min(sizes[k],sizes[other]):
                        link(key,other[0])
                seen[exact].add(k)
                for gram in shingles:
                    seen[gram].add(k)
    excluded={find(k) for k in parent if k not in train or k in reject}
    groups=defaultdict(list)
    for key in parent:
        groups[find(key)].append(key)
    eligible={k:dict(r,group=fingerprint(canonical(sorted(groups[find(k)]))))
              for k,r in train.items() if find(k) not in excluded}
    return eligible,dict(revision=src["revision"],local_documents=len(refs),local_exclusions=4,
        excluded_related=len(train)-len(eligible)-4,train_groups=len({find(k) for k in train}),eligible_groups=len({find(k) for k in eligible}),eligible=len(eligible),author_ids="unknown")


def window(r):
    story=r["targets"]
    spans=[m.span() for m in re.finditer(r"[^\r\n]+",story) if m.group().strip()]
    sums=[0,*accumulate(len(words(story[a:b])) for a,b in spans)]
    n=len(spans)
    long=sums[-1]>=1100
    if sums[-1]<700:
        return None,"short"
    if set(grams(r["inputs"]))&set(grams(story)):
        return None,"prompt overlap"
    choices=[]
    for i in range(1,n):
        starts=[h for h in range(i) if (250 if long else 150)<=sums[i]-sums[h]<=(400 if long else 250)]
        if not starts:
            continue
        h=min(starts,key=lambda h:abs(sums[i]-sums[h]-(300 if long else 200)))
        for j in range(i+1,n+1):
            size=sums[j]-sums[i]
            if not 500<=size<=(900 if long else 850) or (not long and j!=n):
                continue
            ends=[k for k in range(j+1,n+1) if 200<=sums[k]-sums[j]<=400] if long else [j]
            if not ends:
                continue
            k=min(ends,key=lambda k:abs(sums[k]-sums[j]-250))
            offsets=[(spans[a][0],spans[b-1][1]) for a,b in ((h,i),(i,j),(j,k)) if b>a]
            texts=[story[a:b] for a,b in offsets]
            gold=texts[1]
            if any(x.count('"')%2 or x.count("“")!=x.count("”") or
                   re.search(r"(?im)^\s*(?:title:|chapter \d|here is your|as an ai|writing prompt:|copyright)",x)
                   for x in texts):
                continue
            if gold[-1] not in '.!?…”"’\'':
                continue
            counts=[len(words(x)) for x in texts]
            rank=(abs(size-700),fingerprint(SEED+str(offsets)))
            choices.append((rank,dict(offsets=offsets,counts=counts,before=texts[0],gold=gold,
                         after=texts[2] if long else None,dialogue=bool(re.search('["“]',gold)))))
    return (min(choices)[1],None) if choices else (None,"no clean paragraph window")


def select():
    candidates,stats=inventory()
    rejects=Counter()
    pool=[]
    for key,r in candidates.items():
        scene,reason=window(r)
        if reason:
            rejects[reason]+=1
        else:
            work=fingerprint(" ".join(tokens(r["targets"])))
            pool.append((fingerprint(SEED+work),dict(scene,work=work,source=key,group=r["group"],
                       prompt_hash=fingerprint(" ".join(tokens(r["inputs"]))),split="train")))
    result=[]
    stats["eligible_windows"]=len(pool)
    require(len({r["group"] for _,r in pool})>=5,"insufficient unrelated works")
    for i,tier in enumerate(TIERS):
        # Seeded without replacement, alternating dialogue and narrative where feasible.
        entry=min(pool,key=lambda x:(x[1]["dialogue"]!=(i%2==0),x[0]))
        pool=[p for p in pool if p[1]["group"]!=entry[1]["group"]]
        result.append(dict(entry[1],requested=tier))
    return result,dict(stats,window_rejections=dict(rejects))
