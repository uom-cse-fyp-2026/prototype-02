"""Greedy simulated precision allocation with separate final audit windows."""
import argparse
import json
import hashlib
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shortlist",type=Path,default=Path("results/stage3/shortlist_all.json"))
    p.add_argument("--corpus",type=Path,required=True)
    p.add_argument("--out",type=Path,default=Path("results/stage3/allocation.json"))
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--tokens",type=int,default=64)
    p.add_argument("--samples",type=int,default=2)
    p.add_argument("--offset",type=int,default=384)
    p.add_argument("--max-trials",type=int,default=56)
    a=p.parse_args()
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from huggingface_hub import snapshot_download
    d=json.loads(a.shortlist.read_text())
    if a.offset<384 or a.tokens<2 or a.samples<1 or a.max_trials<1:
        p.error("Invalid experiment bounds")
    backend=Path(__file__).resolve().parents[1]/".deps/adaptive-native"
    snapshot=snapshot_download(d["model"],revision=d["revision"],cache_dir=backend/".deps/huggingface/hub",local_files_only=True)
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    model=AutoModelForCausalLM.from_pretrained(snapshot,dtype=torch.float32,local_files_only=True,attn_implementation="eager").eval()
    tok=AutoTokenizer.from_pretrained(snapshot,local_files_only=True)
    end=a.offset+2*a.samples*a.tokens
    ids=tok(a.corpus.read_text(),add_special_tokens=False,return_tensors="pt",truncation=True,max_length=end).input_ids[:,a.offset:]
    if ids.shape[1]!=2*a.samples*a.tokens:p.error("Corpus too short")
    batches=list(ids.split(a.tokens,dim=1))
    def quant(x,b,g):
        y=x.reshape(-1,g)
        q=(1<<(b-1))-1
        scale=y.abs().amax(-1,keepdim=True).clamp_min(1e-12)/q
        return ((y/scale).round().clamp(-q,q)*scale).reshape_as(x)
    def loss(y,x):
        return float(F.cross_entropy(y[:,:-1].reshape(-1,y.shape[-1]),x[:,1:].reshape(-1)))
    plan={}
    history=[]
    with torch.inference_mode():
        refs=[model(input_ids=x,use_cache=False).logits for x in batches]
        def evaluate(plan,start,end):
            handles=[]
            try:
                for l,(w,b) in plan.items():
                    for mod in (model.model.layers[l].mlp.gate_proj,model.model.layers[l].mlp.up_proj):
                        qw=quant(mod.weight,w,32) if w!=32 else mod.weight
                        def hook(m,args,out,qw=qw,b=b):
                            x=args[0]
                            return F.linear(quant(x,b,x.shape[-1]) if b!=32 else x,qw,m.bias)
                        handles.append(mod.register_forward_hook(hook))
                metrics=[]
                for x,ref in zip(batches[start:end],refs[start:end]):
                    y=model(input_ids=x,use_cache=False).logits
                    lp=ref.log_softmax(-1)
                    kl=float((lp.exp()*(lp-y.log_softmax(-1))).sum(-1).mean())
                    metrics.append({"kl":max(0.,kl),"nll_increase":loss(y,x)-loss(ref,x)})
            finally:
                for h in handles:h.remove()
            passed=all(m["kl"]<=d["max_kl"] and m["nll_increase"]<=d["max_nll_increase"] for m in metrics)
            return passed,metrics
        candidates=[]
        for l,rows in d["layers"].items():
            for r in rows:
                if r["status"]=="retain":
                    w,b=r["weight_bits"],r["activation_bits"]
                    candidates.append((int(l),w,b,r["budget_ratio"]))
        # Weight reduction first; then activation upgrades. Proxy priority, not measured speed.
        candidates.sort(key=lambda x:(x[1]==32,x[3],x[1],x[2]))
        for l,w,b,risk in candidates:
            old=plan.get(l,(32,32))
            if w>old[0] or b>old[1] or (w,b)==old:continue
            if len(history)>=a.max_trials:break
            trial=dict(plan);trial[l]=(w,b)
            passed,metrics=evaluate(trial,0,a.samples)
            if passed:plan=trial
            history.append({"layer":l,"precision":[w,b],"accepted":passed,"samples":metrics})
            print("trial",len(history),"layer",l,"W",w,"A",b,"accepted",passed,flush=True)
        passed,metrics=evaluate(plan,a.samples,2*a.samples)
    result={"model":d["model"],"revision":d["revision"],"corpus_sha256":hashlib.sha256(a.corpus.read_bytes()).hexdigest(),
        "offset":a.offset,"tokens":a.tokens,"samples_per_split":a.samples,"max_kl":d["max_kl"],"max_nll_increase":d["max_nll_increase"],
        "plan":plan,"history":history,"audit_pass":passed,"audit_metrics":metrics,"deployment_validated":False,
        "limitations":["Greedy search using simulated quantization and proxy priority, not native cost","Audit uses disjoint windows from same corpus"]}
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({"quantized_layers":len(plan),"trials":len(history),"audit_pass":passed,"audit_metrics":metrics},indent=2))
    print(a.out)
if __name__=="__main__":
    main()
