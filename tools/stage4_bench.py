"""Matched real-model benchmark, alternating fusion order and preserving raw traces."""
import argparse, os, sys, json, statistics, hashlib
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parents[1]
BACKEND=ROOT/".deps/adaptive-native"
sys.path.insert(0,str(BACKEND/"tools"))
from llm_assets import prepare, MODELS, BINARY
from llm_experiment import native, request

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--context",type=int,default=512)
    p.add_argument("--tokens",type=int,default=32)
    p.add_argument("--repetitions",type=int,default=3)
    p.add_argument("--results",type=Path,default=ROOT/"results/stage4")
    a=p.parse_args()
    a.model="qwen3-0.6b"
    a.results=a.results.resolve()
    if a.results.exists() and any(a.results.iterdir()):p.error("Use a fresh results directory")
    _,deployment,_=prepare(a.model)
    layers=MODELS[a.model]["projections"]
    prompts=["Explain quantization in language models.","Why does memory bandwidth matter for CPU inference?"]
    requests=[request("warmup",prompts[0],task="generation-timing",tokens=8)]+[request(str(i),s,task="generation-timing",tokens=a.tokens) for i,s in enumerate(prompts)]
    rows=[]
    for trial in range(a.repetitions):
        order=["stock","unfused","fused"] if trial%2==0 else ["fused","unfused","stock"]
        for label in order:
            os.environ["NM02_FUSE_W4A8"]="1" if label=="fused" else "0"
            mode="stock" if label=="stock" else "multi-forced"
            extra=[] if label=="stock" else ["--precision","w4-a8","--ffn-width",MODELS[a.model]["intermediate"]]
            cases,ops=native(a,a.results,f"{trial}-{label}",deployment,mode,requests,extra=extra)
            cases=[c for c in cases if c["case"]!="warmup"]
            ops=[o for o in ops if o["case"]!="warmup"]
            if len(cases)!=len(prompts) or any(c["decode_steps"]!=a.tokens or c["decode_us"]<=0 for c in cases):raise RuntimeError("Incomplete decode")
            if label!="stock" and len(ops)!=len(prompts)*a.tokens*len(layers)*2:raise RuntimeError(f"Unexpected projection trace count: {len(ops)}")
            rate=sum(c["decode_steps"] for c in cases)*1e6/sum(c["decode_us"] for c in cases)
            rows.append({"trial":trial,"mode":label,"tokens_per_second":rate,"cases":cases,"projection_traces":len(ops)})
            print(trial,label,rate,flush=True)
    summary={m:statistics.median(r["tokens_per_second"] for r in rows if r["mode"]==m) for m in ("stock","unfused","fused")}
    equal=all(next(r for r in rows if r["trial"]==t and r["mode"]=="unfused")["cases"][i]["text_hex"]==next(r for r in rows if r["trial"]==t and r["mode"]=="fused")["cases"][i]["text_hex"] for t in range(a.repetitions) for i in range(len(prompts)))
    result={"median_tokens_per_second":summary,"fused_over_unfused":summary["fused"]/summary["unfused"],"fused_over_stock":summary["fused"]/summary["stock"],"generated_text_equal":None,"generated_text_check":"not evaluated: generation-timing does not emit text","layers":layers,"threads":a.threads,"affinity":sorted(os.sched_getaffinity(0)),"binary_sha256":hashlib.sha256(Path(BINARY).read_bytes()).hexdigest(),"rows":rows}
    (a.results/"report.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({k:v for k,v in result.items() if k!="rows"},indent=2))
if __name__=="__main__":main()
