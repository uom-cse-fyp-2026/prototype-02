"""Joint simulated mixed-precision validation on disjoint corpus token windows."""
import argparse
import json
import hashlib
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shortlist",type=Path,default=Path("results/stage3/shortlist_all.json"))
    p.add_argument("--corpus",type=Path,required=True)
    p.add_argument("--out",type=Path,default=Path("results/stage3/joint.json"))
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--tokens",type=int,default=64)
    p.add_argument("--samples",type=int,default=4)
    p.add_argument("--offset",type=int,default=128)
    a=p.parse_args()
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from huggingface_hub import snapshot_download
    d=json.loads(a.shortlist.read_text())
    backend=Path(__file__).resolve().parents[1]/".deps/adaptive-native"
    snapshot=snapshot_download(d["model"],revision=d["revision"],cache_dir=backend/".deps/huggingface/hub",local_files_only=True)
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    model=AutoModelForCausalLM.from_pretrained(snapshot,dtype=torch.float32,local_files_only=True,attn_implementation="eager").eval()
    tokenizer=AutoTokenizer.from_pretrained(snapshot,local_files_only=True)
    if a.offset<128 or a.tokens<2 or a.samples<1:
        p.error("Use offset >=128 to avoid original calibration windows")
    ids=tokenizer(a.corpus.read_text(),add_special_tokens=False,return_tensors="pt",truncation=True,max_length=a.offset+a.tokens*a.samples).input_ids[:,a.offset:]
    if ids.shape[1]!=a.tokens*a.samples:
        p.error("Corpus too short")
    batches=list(ids.split(a.tokens,dim=1))
    def quant(x,b,g):
        y=x.reshape(-1,g)
        q=(1<<(b-1))-1
        scale=y.abs().amax(-1,keepdim=True).clamp_min(1e-12)/q
        return ((y/scale).round().clamp(-q,q)*scale).reshape_as(x)
    def loss(y,x):
        return float(F.cross_entropy(y[:,:-1].reshape(-1,y.shape[-1]),x[:,1:].reshape(-1)))
    eligible={int(l):[r for r in rows if r["status"]=="retain"] for l,rows in d["layers"].items()}
    plans={}
    for name,order in [("activation_only",[(32,8)]),("weight_only",[(4,32)]),("mixed_w4a8",[(4,8),(4,32),(32,8)]),("mixed_w3a8",[(3,8),(4,8),(4,32),(32,8)])]:
        plan={}
        for l,rows in eligible.items():
            pairs={(r["weight_bits"],r["activation_bits"]) for r in rows}
            plan[l]=next((x for x in order if x in pairs),(32,32))
        plans[name]=plan
    results=[]
    with torch.inference_mode():
        refs=[model(input_ids=x,use_cache=False).logits for x in batches]
        for name,plan in plans.items():
            handles=[]
            try:
                for l,(w,b) in plan.items():
                    if (w,b)==(32,32): continue
                    for mod in (model.model.layers[l].mlp.gate_proj,model.model.layers[l].mlp.up_proj):
                        qw=quant(mod.weight,w,32) if w!=32 else mod.weight
                        def hook(m,args,out,qw=qw,b=b):
                            x=args[0]
                            return F.linear(quant(x,b,x.shape[-1]) if b!=32 else x,qw,m.bias)
                        handles.append(mod.register_forward_hook(hook))
                metrics=[]
                for x,ref in zip(batches,refs):
                    y=model(input_ids=x,use_cache=False).logits
                    lp=ref.log_softmax(-1)
                    kl=float((lp.exp()*(lp-y.log_softmax(-1))).sum(-1).mean())
                    metrics.append({"kl":max(0.,kl),"nll_increase":loss(y,x)-loss(ref,x)})
            finally:
                for h in handles:h.remove()
            passed=all(m["kl"]<=d["max_kl"] and m["nll_increase"]<=d["max_nll_increase"] for m in metrics)
            row={"name":name,"plan":plan,"samples":metrics,"passes_joint_screen":passed}
            results.append(row)
            print(name,"KL",max(m["kl"] for m in metrics),"NLL",max(m["nll_increase"] for m in metrics),"pass",passed,flush=True)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps({"model":d["model"],"revision":d["revision"],"offset":a.offset,"tokens":a.tokens,"samples":a.samples,"corpus_sha256":hashlib.sha256(a.corpus.read_bytes()).hexdigest(),"max_kl":d["max_kl"],"max_nll_increase":d["max_nll_increase"],"results":results,"deployment_validated":False},indent=2)+"\n")
    print(a.out)
if __name__=="__main__":
    main()
