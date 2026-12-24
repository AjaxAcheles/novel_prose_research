"""Offline resident WQRM timing, no inference cache, single passage per request."""
import time
START=time.perf_counter()
import json
import math
import re
import resource
from statistics import mean, median
from .local_pass import ROOT, LOCK, WORK, digest, require, full
from scripts.datasets.isolation import fingerprint
from scripts.prose_common import RUNS, words, write_json


def load_scorer():
    import torch
    from transformers import AutoModel, AutoTokenizer
    torch.set_num_threads(8)
    entry=json.loads(LOCK.read_text())["portfolio_acquisition"]["wqrm"]
    for f in entry["files"].values():
        require(digest(ROOT/f["path"])==f["sha256"],"model drift")
    folder=ROOT/"models/wqrm"/entry["revision"]
    tok=AutoTokenizer.from_pretrained(folder,local_files_only=True,trust_remote_code=False)
    model,info=AutoModel.from_pretrained(folder,local_files_only=True,trust_remote_code=False,
        use_safetensors=True,output_loading_info=True,reference_compile=False)
    require(not info["missing_keys"] and not info["mismatched_keys"],"incomplete model")
    h=model.config.hidden_size
    nn=torch.nn
    head=nn.Sequential(nn.Dropout(.1),nn.Linear(h,h//2),nn.GELU(),nn.Linear(h//2,1),nn.Sigmoid())
    head.load_state_dict(torch.load(folder/"heads.pth",weights_only=True,map_location="cpu")["regression_head"])
    head.eval()
    model.eval().to(torch.bfloat16)
    suffix=[tok.sep_token_id]+tok.encode("None",add_special_tokens=False)
    cold=time.perf_counter()-START

    @torch.inference_mode()
    def score(text):
        paragraphs=[tok.encode(p.strip(),add_special_tokens=False,verbose=False)
                    for p in re.split(r"\n+",text) if p.strip()]
        todo=sorted((len(p[i:i+512]),j,p[i:i+512]) for j,p in enumerate(paragraphs)
                    for i in range(0,len(p),512))
        totals=[0.]*len(paragraphs)
        while todo:
            b=1
            while b<len(todo) and (todo[b][0]+len(suffix))*(b+1)<=2048 and b<64:
                b+=1
            batch,todo=todo[:b],todo[b:]
            ids=torch.full((b,batch[-1][0]+len(suffix)),tok.pad_token_id,dtype=torch.long)
            mask=torch.zeros_like(ids)
            for z,(n,j,piece) in enumerate(batch):
                ids[z,:n+len(suffix)]=torch.tensor(piece+suffix)
                mask[z,:n+len(suffix)]=1
            hidden=model(input_ids=ids,attention_mask=mask).last_hidden_state
            pooled=torch.stack([hidden[z,:n].float().mean(0) for z,(n,j,p) in enumerate(batch)])
            for (n,j,p),v in zip(batch,(head(pooled).flatten()*10).tolist(),strict=True):
                totals[j]+=n*v
        return mean(v/len(p) for v,p in zip(totals,paragraphs,strict=True))

    return score, cold


def main():
    import torch
    score, cold = load_scorer()
    sample=full.plan()[0]
    cache=json.loads((WORK/"wqrm.json").read_text())["scores"]
    groups={"lamp":set(),"wpb_fiction":set(),"scene_length":set()}
    for row in sample:
        for t in row["sides"]:
            if row["source"]=="lamp":
                groups["lamp"].add(t)
            elif row["genre"]=="fiction":
                groups["wpb_fiction"].add(t)
                if 500<=len(words(t))<=900:
                    groups["scene_length"].add(t)
    score("The window rattled once, then fell still.")
    report=dict(cold_seconds=cold,threads=8,device="CPU",dtype="bf16",torch=str(torch.__version__),groups={})
    for key,group in groups.items():
        ordered=sorted(group,key=lambda x:(len(words(x)),fingerprint(x)))
        require(len(group)>=12,"insufficient passages")
        texts=[ordered[(2*i+1)*len(group)//24] for i in range(12)]
        times=[]
        errors=[]
        for t in texts:
            t0=time.perf_counter()
            value=score(t)
            times.append(time.perf_counter()-t0)
            errors.append(abs(value-cache[fingerprint(t)]))
        counts=[len(words(t)) for t in texts]
        report["groups"][key]=dict(n=len(times),words=[min(counts),median(counts),max(counts)],
             mean_s=mean(times),median_s=median(times),p95_s=sorted(times)[math.ceil(.95*len(times))-1],
             max_score_drift=max(errors))
        print(key,report["groups"][key],flush=True)
    report["peak_rss_mib"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
    print("peak RSS MiB",report["peak_rss_mib"],"load",cold)
    write_json(RUNS/"calibration/wqrm-audit/cpu.json",report)


if __name__=="__main__":
    main()
