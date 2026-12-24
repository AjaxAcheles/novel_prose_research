"""CPU-only WQRM and retrospective Phase 1 analysis. No hosted transport."""
import os
os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",HF_HUB_DISABLE_TELEMETRY="1",TOKENIZERS_PARALLELISM="false")
import json
import re
import sqlite3
from statistics import mean

from scripts.datasets.registry import ROOT, LOCK, require, canonical
from scripts.datasets.ingest import digest, private_store
from scripts.datasets.isolation import fingerprint
from scripts.prose_common import write_json
from . import full

WORK=ROOT/"offline_v1"


def model_run(rows):
    import torch
    from transformers import AutoModel, AutoTokenizer
    torch.set_num_threads(8)
    entry=json.loads(LOCK.read_text())["portfolio_acquisition"]["wqrm"]
    for name,v in entry["files"].items():
        require(digest(ROOT/v["path"])==v["sha256"],"weights changed")
    folder=ROOT/"models/wqrm"/entry["revision"]
    tok=AutoTokenizer.from_pretrained(folder,local_files_only=True,trust_remote_code=False)
    model,info=AutoModel.from_pretrained(folder,local_files_only=True,trust_remote_code=False,
        use_safetensors=True,output_loading_info=True,reference_compile=False)
    require(not info["missing_keys"] and not info["mismatched_keys"],"incomplete weights")
    h=model.config.hidden_size
    nn=torch.nn
    head=nn.Sequential(nn.Dropout(.1),nn.Linear(h,h//2),nn.GELU(),nn.Linear(h//2,1),nn.Sigmoid())
    head.load_state_dict(torch.load(folder/"heads.pth",weights_only=True,map_location="cpu")["regression_head"])
    head.eval()
    model.eval().to(torch.bfloat16)
    suffix=[tok.sep_token_id]+tok.encode("None",add_special_tokens=False)
    parts={}
    segments={}
    for r in rows:
        for text in r["sides"]:
            key=fingerprint(text)
            if key in parts:
                continue
            parts[key]=[]
            for para in re.split(r"\n+",text):
                if not para.strip():
                    continue
                tokens=tok.encode(para.strip(),add_special_tokens=False,verbose=False)
                pieces=[]
                for i in range(0,len(tokens),512):
                    piece=tokens[i:i+512]
                    ident=fingerprint(canonical(piece))
                    segments[ident]=piece
                    pieces.append((ident,len(piece)))
                parts[key].append(pieces)
    db=sqlite3.connect(WORK/"paragraphs.sqlite")
    db.execute("CREATE TABLE IF NOT EXISTS scores (id TEXT PRIMARY KEY,value REAL NOT NULL)")
    known=dict(db.execute("SELECT id,value FROM scores"))
    todo=sorted((len(p),k) for k,p in segments.items() if k not in known)
    print(len(parts),"passages",len(todo),"chunks",sum(n for n,k in todo),"tokens",flush=True)
    i=0
    with torch.inference_mode():
        while i<len(todo):
            j=i+1
            while j<len(todo) and (todo[j][0]+len(suffix))*(j-i+1)<=2048 and j-i<64:
                j+=1
            batch=todo[i:j]
            width=batch[-1][0]+len(suffix)
            ids=torch.full((len(batch),width),tok.pad_token_id,dtype=torch.long)
            mask=torch.zeros_like(ids)
            for z,(n,k) in enumerate(batch):
                ids[z,:n+len(suffix)]=torch.tensor(segments[k]+suffix)
                mask[z,:n+len(suffix)]=1
            hidden=model(input_ids=ids,attention_mask=mask).last_hidden_state
            pooled=torch.stack([hidden[z,:n].float().mean(0) for z,(n,k) in enumerate(batch)])
            values=head(pooled).flatten()*10
            require(torch.isfinite(values).all().item(),"invalid WQRM output")
            new=[(k,v) for (n,k),v in zip(batch,values.tolist())]
            db.executemany("INSERT INTO scores VALUES (?,?)",new)
            db.commit()
            known.update(new)
            if i==0 or i//1000!=j//1000 or j==len(todo):
                print(j,len(todo),flush=True)
            i=j
    db.close()
    scores={k:mean(sum(known[p]*n for p,n in para)/sum(n for p,n in para) for para in paragraphs)
            for k,paragraphs in parts.items()}
    write_json(WORK/"wqrm.json",dict(scores=scores,revision=entry["revision"],chunks=len(segments),
        split_paragraphs=sum(len(p)>1 for paras in parts.values() for p in paras)))


if __name__=="__main__":
    os.umask(0o077)
    with private_store(ROOT):
        WORK.mkdir(exist_ok=True)
        model_run(full.plan()[0])
