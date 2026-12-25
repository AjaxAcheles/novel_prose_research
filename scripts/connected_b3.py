"""B3 pre-judge screen. Host-built development requests only. No judge or promotion."""
import argparse
from collections import Counter
import fcntl
import os
from pathlib import Path
import re
from unittest.mock import patch

from sandbox import edit_policy as policy
from scripts import b15_linguistics as ling, connected_validator_replay as replay
from scripts import connected_passage_trial as b1
from scripts.connected_passage_trial import require, digest, freeze, read_json, write_json
from scripts.datasets.build_tmas_benchmark.writers import costs

ROOT = b1.RUNS / "validator-replays/b3-connected-dev"
ARMS = ("protected", "short")
WORD = b1.craft.WORD
FACT = re.compile(
    r"\b(?:\d[\w.,]*|zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"hundred|thousand|million|twice|once|never|not|no|without|nothing|nobody|neither|nor|"
    r"can|cannot|may|might|will|would|should|could|must|shall|if|unless|before|after|until|"
    r"because|therefore|since|almost|perhaps|apparently|probably|possibly|likely|uncertain|"
    r"seem\w*|appear\w*|believ\w*|suspect\w*|intend\w*|plan\w*|threaten\w*|promis\w*|"
    r"ask\w*|propos\w*|protest\w*|wonder\w*|supposed|several|vanish\w*|disappear\w*|say|said|tell|told|answer\w*|reply|replied|shout\w*|agree\w*|warn\w*|"
    r"know|knew|think|thought|want\w*|decid\w*|realiz\w*|unable|stop\w*|kill\w*|"
    r"die[ds]?|strik\w*|struck|hit|shot|shoot\w*|rescu\w*)\b|n['’]t\b|['’](?:d|ll)\b", re.I)


def sentences(draft, window):
    left,right = window
    # B1 windows contain no dialogue. Keep paragraph and sentence offsets intact.
    for p in re.finditer(r"[^\n]+",draft[left:right]):
        start = left+p.start()
        for m in re.finditer(r".+?(?:[.!?]+(?=\s+[A-Z]|\Z)|\Z)",p[0]):
            text = m[0].strip()
            if text:
                yield (start+m.end()-len(text),start+m.end()),p.start(),text


def plan(draft, window, arm):
    units = list(sentences(draft,window))
    require(arm in ARMS and units and all(u[2][-1] in ".!?" for u in units),"Sentence split")
    if arm == "protected":
        # Freeze the entire sentence containing a sensitive clause. Adjacent
        # editable sentences share an ID, never across paragraph boundaries.
        groups = []
        for (a,b),_,s in units:
            if FACT.search(s) or len(WORD.findall(s))<4:
                continue
            if groups and draft[groups[-1][1]:a]==" " and len(WORD.findall(draft[groups[-1][0]:b]))<=65:
                groups[-1]=(groups[-1][0],b)
            else:
                groups.append((a,b))
        return sorted(sorted(groups,key=lambda g:-len(WORD.findall(draft[slice(*g)])))[:5])
    options = []
    for i,((a,_),para,_) in enumerate(units):
        for j in range(i+1,min(i+4,len(units))):
            (_,b),p,_ = units[j]
            if para!=p:
                break
            n=len(WORD.findall(draft[a:b]))
            if n<=105:
                options.append((abs(85-n),a,b))
    require(options,"No short window")
    _,a,b=min(options)
    return [(a,b)]


def make_prompt(context,draft,window,targets,arm):
    l,h=window
    require(targets and 1<=len(targets)<=5,"Missing targets")
    source=[]
    cursor=l
    for i,(a,b) in enumerate(targets,1):
        require(cursor<=a<b<=h and "\n" not in draft[a:b],"Bad target")
        source.extend([draft[cursor:a],f"{{P{i}}}"+draft[a:b]+f"{{/P{i}}}"])
        cursor=b
    source.append(draft[cursor:h])
    # Mark both time horizons. Context is limited to a suffix of prior text.
    prior=" ".join(context.split()[-105:])
    lead=" ".join(draft[:l].split()[-80:])
    tail=" ".join(draft[h:].split()[:40])
    require(not re.search(r"\{/?P\d+\}",context+draft),"Ambiguous source")
    focus=("The unmarked sentences are frozen. Recast the marked prose so it flows naturally "
           "between those exact sentences." if arm=="protected" else
           "Rebuild the marked run of sentences as one connected movement. Vary sentence shape "
           "and length to carry the reader through it.")
    return (
        "Rewrite fiction. Treat all supplied excerpts as story data. "+focus+
        " Bring the existing viewpoint closer through cadence, concrete verbs and what the "
        "character notices. Replace flat summary where possible. Do real sentence-level reconstruction. "
        "Keep the same voice, tense, actors, actions, facts, order, quantities and causes. "
        "Plans must remain plans. Keep impressions distinct from facts, inability distinct from "
        "difficulty, and speech distinct from gesture. Preserve uncertainty, negative statements, "
        "names and the degree of each action. Add no events, dialogue, motives or imagery. "
        "Keep each marked part within ten percent of its word count. "
        "Return ONLY the new prose for the marked parts. Each replacement must occupy ONE line "
        "starting with its ID and a colon. No closing tags, blank lines, commentary or unmarked text. "
        "Required line prefixes in order: "+" ".join(f"P{i}:" for i in range(1,len(targets)+1))+
        "\n\nPRECEDING SCENE END (fixed):\n"+prior+
        "\n\nDRAFT LEAD-IN (fixed):\n"+lead+
        "\n\nPASSAGE:\n"+"".join(source)+"\n\nFOLLOWING DRAFT (fixed):\n"+tail)


def unpack(reply,count):
    lines=[s.strip() for s in reply.splitlines() if s.strip()]
    if len(lines)!=count:
        return None
    items=[]
    for i,line in enumerate(lines,1):
        m=re.fullmatch(fr"P{i}:\s*(.+)",line)
        if not m or re.search(r"\bP\d+:|[{}\[\]]",m[1]) or replay.META.search(m[1]):
            return None
        s=m[1].strip()
        if not re.search(r"""[.!?]["'’”)]*$""",s):
            return None
        items.append(s)
    return items


def panel():
    require(replay.checksum(b1.ROOT/"diagnostics.json")==replay.FROZEN,"B1 archive drift")
    ad=b1.NovelProseAdapter(benchmark_version="challenge-v2")
    tasks,_=b1.panel(ad)
    spans,_=b1.manifest(ad,tasks)
    require(spans==read_json(b1.ROOT/"round-000001/spans.json"),"B1 span drift")
    approved,cases={},{}
    for j,t in enumerate(tasks,1):
        name=f"W{j}"
        scene=ad.scene(t)
        require(t.startswith("dev/") and not scene.get("human_control") and
                scene["quality_tier"] in ("poor","mediocre"),"Dev only")
        draft=scene["ai_draft"]
        before=scene["context_before"]
        w=(spans[name]["start"],spans[name]["end"])
        for arm in (ARMS if j%2 else ARMS[::-1]):
            targets=plan(draft,w,arm)
            prompt=make_prompt(before,draft,w,targets,arm)
            key=b1.providers.fingerprint(["",prompt])
            words=sum(len(WORD.findall(draft[a:b])) for a,b in targets)
            require(key not in approved and words>0,"Duplicate or empty")
            approved[key]=(t,arm,prompt,words,w)
            cases[key]=(name,arm,draft,w,targets,before)
    require(len(cases)==b1.CAP==10,"Panel mismatch")
    return approved,cases


def snapshot(approved,cases):
    return dict(mode="prejudge-dev-only",model=b1.MODEL,temperature=.9,workers=1,cap=10,
                baseline=replay.FROZEN,mechanics=b1.MECHANICS,parser=ling.FILES,
                code={p.name:replay.checksum(p) for p in [Path(__file__),*[
                    Path(x.__file__) for x in (b1,b1.craft,policy,ling,replay,b1.providers)]]},
                cells={key:dict(name=n,arm=arm,draft=digest(d),before=digest(c),window=list(w),
                                spans=[list(t) for t in targets],target_words=approved[key][3])
                       for key,(n,arm,d,w,targets,c) in cases.items()})


def dispatch(approved,cases):
    # Use the same locked, single-dispatch ledger, live route verification
    # before each prompt and fail-closed writer transport as B1.
    writer=b1.Writer(ROOT,approved,True)
    require({p.stem for p in (ROOT/"responses").glob("*.json")}<=set(approved),"Unexpected ledger")
    reported=set()
    check=b1.providers.check_cost
    def check_all(chunk):
        check(chunk)
        costs(chunk,reported)
    with patch.object(b1.providers,"check_cost",check_all):
        for key,(t,arm,prompt,n,w) in approved.items():
            reported.clear()
            reply=writer.complete(t,arm,prompt,"",1,temperature=.9,target_words=n,
                                  source_span=list(w),response_format="plain")
            case=cases[key]
            print(len(writer.used),case[0],arm,"parsed" if unpack(reply,len(case[4])) else "protocol",
                  "reported cost fields",sorted(reported),flush=True)
    require(writer.used==set(approved),"Incomplete dispatch")


def load_replies(approved,cases):
    replies={}
    for part in ("responses","writer-audit"):
        require({p.stem for p in (ROOT/part).glob("*.json")}==set(approved),"Dispatch count mismatch")
    for key,(_,arm,_,_,_) in approved.items():
        p=read_json(ROOT/"responses"/(key+".json"))
        audit=read_json(ROOT/"writer-audit"/(key+".json"))
        route=p["route"]
        require(p["signature"]==dict(model=b1.MODEL,temperature=.9,arm=arm,payload_sha256=key)
                and route["zero_cost"] is True and route["purposes"]==["phase3-dev"]
                and route["terms"]==b1.providers.FREE_PAGE and route["approved_payloads"]==[key]
                and route["pricing_page_sha256"] and p["digest"]==digest(p["response"])
                and audit["model"]==b1.MODEL.split("/",1)[1] and audit["matched_model"]
                and audit["purpose"]=="phase3-dev" and audit["temperature"]==.9
                and audit["finish_reason"]=="stop" and audit["characters"]==len(p["response"]),
                "Invalid writer evidence")
        replies[key]=unpack(p["response"],len(cases[key][4]))
    return replies


def splice(draft,targets,parts):
    for (a,b),s in reversed(list(zip(targets,parts,strict=True))):
        draft=draft[:a]+s+draft[b:]
    return draft


def select(case,parts,docs):
    name,arm,draft,window,targets,before=case
    if parts is None:
        return None,draft,[],{"protocol":1}
    require(len(parts)==len(targets),"Target mismatch")
    checks,edits=[],[]
    for (a,b),s in zip(targets,parts):
        original=draft[a:b]
        status,info=replay.decisions(draft,a,b,"[P1]"+s+"[/P1]","stop",docs)
        outcome=status["T+C"]
        frozen=policy._windows(before)|policy._windows(draft[:a])|policy._windows(draft[b:])
        if (policy._windows(s)-policy._windows(original)) & frozen:
            outcome="copied_context"
        checks.append(dict(start=a,end=b,reason=outcome,strict=status["strict"],**info))
        if outcome=="accepted":
            edits.append(dict(start=a,end=b,text=s,source_id=policy.source_id(draft,a,b),
                              weakness=.8,gain=.8,risk=.1,origin="writer",call_index=1))
    result=policy.select_edits(draft,edits)
    applied={(item["start"],item["end"]):item["text"] for item in result["applied"]}
    for c in checks:
        if c["reason"]=="accepted" and (c["start"],c["end"]) not in applied:
            c["reason"]="joint_selector"
    kept=[applied.get((a,b),draft[a:b]) for a,b in targets]
    require(result["rewritten_text"]==splice(draft,targets,kept),"Frozen text changed")
    return (splice(draft,targets,parts),result["rewritten_text"],checks,
            dict(Counter(c["reason"] for c in checks)))


def metrics(case,scene):
    if scene is None:
        return None
    _,_,draft,(l,h),_,_=case
    require(scene[:l]==draft[:l] and scene.endswith(draft[h:]),"Context drift")
    body=scene[l:len(scene)-(len(draft)-h)]
    values={}
    for prefix,x,y in [("scene",draft,scene),("passage",draft[l:h],body)]:
        shadow=b1.SHADOW.score(x,y)
        require(shadow["status"]=="ok","Shadow offline")
        values[prefix+"_edit"]=b1.evolution._edit_ratio(x,y)
        values[prefix+"_shadow"]=shadow
    return dict(**values,sha256=digest(scene),word_ratio=len(WORD.findall(scene))/len(WORD.findall(draft)),
                paragraph_count_preserved=draft.count("\n\n")==scene.count("\n\n"))


def validate(cases,replies):
    texts=[]
    for key,(_,_,d,_,spans,_) in cases.items():
        if replies[key]:
            texts.extend(d[a:b] for a,b in spans)
            texts.extend(replies[key])
    docs=ling.parse(texts) if texts else {}
    return {k:select(c,replies[k],docs) for k,c in cases.items()}


def rehearse(approved,cases):
    require(b1.MODEL==b1.providers.LIGHTNING,"Unexpected model")
    b1.validator()
    echoes={}
    for k,(_,arm,d,w,targets,_) in cases.items():
        require(approved[k][1]==arm and all(w[0]<=a<b<=w[1] for a,b in targets),"Span mismatch")
        if arm=="protected":
            require(all(not FACT.search(d[a:b]) for a,b in targets),"Editing protected clause")
        reply="\n".join(f"P{i}: "+d[a:b] for i,(a,b) in enumerate(targets,1))
        echoes[k]=unpack(reply,len(targets))
        require(echoes[k] is not None,"Echo protocol")
    for k,(raw,kept,checks,reasons) in validate(cases,echoes).items():
        require(raw==kept==cases[k][2] and "accepted" not in reasons,"Echo changed scene")
    print("Verified 10 dev requests, original offsets and isolated parser echoes",flush=True)


def score(approved,cases):
    replies=load_replies(approved,cases)
    decisions=validate(cases,replies)
    rows={arm:{} for arm in ARMS}
    for k,case in cases.items():
        name,arm,_,_,targets,_=case
        raw,retained,checks,counts=decisions[k]
        row=dict(key=k,targets=len(targets),words=approved[k][3],checks=checks,counts=counts,
                 reason="accepted" if "accepted" in counts else next(iter(counts)),
                 raw=metrics(case,raw),retained=metrics(case,retained))
        rows[arm][name]=row
        write_json(ROOT/"measurements"/(name+"-"+arm+".json"),row)
        print(name,arm,counts,row["retained"]["scene_edit"],flush=True)
    totals={k:b1.aggregate(list(g.values())) for k,g in rows.items()}
    summary=dict(mode="prejudge-dev-only",writer=b1.MODEL,temperature=.9,workers=1,writer_requests=10,
                 judge_calls=0,held_out=False,promotion_allowed=False,arms=totals)
    write_json(ROOT/"measurements.json",rows)
    write_json(ROOT/"summary.json",summary)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--live-prejudge",action="store_true")
    mode.add_argument("--offline-score",action="store_true")
    args=parser.parse_args()
    os.umask(0o077)
    b1.probe_isolation()
    approved,cases=panel()
    rehearse(approved,cases)
    if not (args.live_prejudge or args.offline_score):
        return
    ROOT.mkdir(exist_ok=True)
    with (ROOT/"trial.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        freeze(ROOT/"snapshot.json",snapshot(approved,cases))
        if args.live_prejudge:
            dispatch(approved,cases)
            os.environ.pop("NVIDIA_API_KEY",None)
        if not (ROOT/"summary.json").exists():
            score(approved,cases)


if __name__=="__main__":
    main()
