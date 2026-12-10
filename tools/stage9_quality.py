"""Focused held-out full-model quality evaluation, without recalibration."""
import argparse,sys,json,math,hashlib,os
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parents[1]
BACKEND=ROOT/".deps/adaptive-native"
sys.path.insert(0,str(BACKEND/"tools"))
import multi_precision as mp
from llm_experiment import native,request
from llm_assets import prepare,BINARY

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--corpus",type=Path,required=True)
    p.add_argument("--policy-dir",type=Path,default=ROOT/"results/stage8")
    p.add_argument("--results",type=Path,default=ROOT/"results/stage9")
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--context",type=int,default=512)
    p.add_argument("--tokens",type=int,default=32)
    p.add_argument("--samples",type=int,default=4)
    p.add_argument("--max-relative-ppl",type=float,default=.05)
    a=p.parse_args();a.model="qwen3-0.6b";a.results=a.results.resolve()
    if a.results.exists() and any(a.results.iterdir()):p.error("Use a fresh results directory")
    a.policy_dir=a.policy_dir.resolve()
    policy=a.policy_dir/"focused-policy.txt"
    key=policy.read_text().splitlines()[0].split()[1]
    manifest=json.loads((a.policy_dir/"manifest.json").read_text())
    if hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()!=key:raise RuntimeError("Policy manifest mismatch")
    reference,deployment,assets=prepare(a.model)
    a.variants,variants=mp.prepare_variants(a.model,assets)
    a.variant_id=variants["id"]
    a.risk_k=manifest["risk_k"];a.variant_memory_mib=manifest["variant_memory_mib"];a.combined_error_budget=manifest["combined_error_budget"]
    options=[*mp.native_options(a),"--multi-policy",policy,"--multi-policy-key",key,"--variant-memory-mib",a.variant_memory_mib,"--combined-error-budget",a.combined_error_budget,"--risk-k",a.risk_k]
    paragraphs=[s.strip() for s in a.corpus.read_text().splitlines() if len(s.split())>=100]
    # Skip early smoke-test text; use the last long paragraphs.
    if len(paragraphs)<a.samples:raise RuntimeError("Insufficient corpus paragraphs")
    rows=[];expected=None
    for condition in ("idle","contended"):
        requests=[request(str(i),s,task="score",condition=condition,prefix=32,tokens=a.tokens) for i,s in enumerate(paragraphs[-a.samples:])]
        for label,model,mode,extra in [("bf16",reference,"stock",[]),("stock",deployment,"stock",[]),("adaptive",deployment,"multi-scored",options)]:
            cases,ops=native(a,a.results,f"{condition}-{label}",model,mode,requests,extra=extra)
            counts=[(c["case"],c["scored"]) for c in cases]
            if len(cases)!=a.samples or any(c["scored"]!=a.tokens or not math.isfinite(c["nll"]) for c in cases):raise RuntimeError("Incomplete quality evaluation")
            if expected is None:expected=counts
            if counts!=expected:raise RuntimeError("Scored case mismatch")
            if label=="adaptive" and not ops:raise RuntimeError("Missing adaptive decisions")
            n=sum(c["scored"] for c in cases);nll=sum(c["nll"] for c in cases)/n
            row={"condition":condition,"mode":label,"scored_tokens":n,"mean_nll":nll,"perplexity":math.exp(nll),"selections":dict(Counter(o["precision"] for o in ops)),"cases":cases}
            rows.append(row)
            print(json.dumps({k:v for k,v in row.items() if k!="cases"}),flush=True)
    for r in rows:
        base=next(x for x in rows if x["condition"]==r["condition"] and x["mode"]=="bf16")
        stock=next(x for x in rows if x["condition"]==r["condition"] and x["mode"]=="stock")
        r["relative_ppl_vs_bf16"]=r["perplexity"]/base["perplexity"]-1
        r["relative_ppl_vs_stock"]=r["perplexity"]/stock["perplexity"]-1
        r["passes_bf16_budget"]=r["relative_ppl_vs_bf16"]<=a.max_relative_ppl
    report={"rows":rows,"max_relative_ppl":a.max_relative_ppl,"adaptive_passes_all_conditions":all(r["passes_bf16_budget"] for r in rows if r["mode"]=="adaptive"),"corpus_sha256":hashlib.sha256(a.corpus.read_bytes()).hexdigest(),"binary_sha256":hashlib.sha256(Path(BINARY).read_bytes()).hexdigest(),"policy_sha256":hashlib.sha256(policy.read_bytes()).hexdigest(),"affinity":sorted(os.sched_getaffinity(0)),"scope":"small held-out screening, not full corpus validation"}
    (a.results/"quality-report.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({**report,"rows":[{k:v for k,v in r.items() if k!="cases"} for r in rows]},indent=2))
if __name__=="__main__":main()
