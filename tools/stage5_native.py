"""Screen native executor quality on teacher-forced text and register measured costs."""
import argparse, json, os, sys, math, hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
BACKEND=ROOT/".deps/adaptive-native"
sys.path.insert(0,str(BACKEND/"tools"))
from llm_assets import prepare, MODELS, BINARY
from llm_experiment import native, request

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--corpus",type=Path,required=True)
    p.add_argument("--timing",type=Path,default=ROOT/"results/stage4/report.json")
    p.add_argument("--results",type=Path,default=ROOT/"results/stage5")
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--context",type=int,default=512)
    p.add_argument("--tokens",type=int,default=32)
    p.add_argument("--max-nll",type=float,default=.05)
    a=p.parse_args()
    a.model="qwen3-0.6b"
    a.results=a.results.resolve()
    if a.results.exists() and any(a.results.iterdir()):p.error("Use a fresh results directory")
    timing=json.loads(a.timing.read_text())
    binary_hash=hashlib.sha256(Path(BINARY).read_bytes()).hexdigest()
    if timing["binary_sha256"]!=binary_hash or timing["threads"]!=a.threads or timing["affinity"]!=sorted(os.sched_getaffinity(0)):
        p.error("Timing evidence does not match current binary, threads or affinity")
    _,deployment,_=prepare(a.model)
    layers=MODELS[a.model]["projections"]
    if timing["layers"]!=layers:p.error("Layer mismatch")
    text=a.corpus.read_text()
    paragraphs=[s.strip() for s in text.splitlines() if len(s.split())>=100]
    if len(paragraphs)<4:p.error("Need at least four long corpus paragraphs")
    requests=[request(str(i),s,task="score",prefix=32,tokens=a.tokens) for i,s in enumerate(paragraphs[:4])]
    records={}
    for label in ("stock","unfused","fused"):
        os.environ["NM02_FUSE_W4A8"]="1" if label=="fused" else "0"
        extra=[] if label=="stock" else ["--precision","w4-a8","--ffn-width",MODELS[a.model]["intermediate"]]
        cases,ops=native(a,a.results,label,deployment,"stock" if label=="stock" else "multi-forced",requests,extra=extra)
        if any(c["scored"]!=a.tokens or not math.isfinite(c["nll"]) for c in cases):
            raise RuntimeError("Expected finite teacher-forced NLL and exact scored token count")
        records[label]=cases
    registry=[]
    for label,cases in records.items():
        delta=[(c["nll"]-r["nll"])/a.tokens for c,r in zip(cases,records["stock"])]
        rate=timing["median_tokens_per_second"][label]
        registry.append({"executor":label,"precision":"deployment Q4_K / native Q8_K selected projections","max_mean_nll_increase":max(delta),"passes_screen":max(delta)<=a.max_nll,"tokens_per_second":rate,"peak_rss_bytes":max(c["peak_rss_bytes"] for c in cases)})
    eligible=[r for r in registry if r["passes_screen"]]
    selected=max(eligible,key=lambda r:r["tokens_per_second"])["executor"]
    report={"registry":registry,"preferred_executor":selected,"quality_reference":"stock deployment GGUF, not FP32","binary_sha256":binary_hash,"corpus_sha256":hashlib.sha256(a.corpus.read_bytes()).hexdigest(),"cases":records,"deployment_validated":False}
    (a.results/"registry.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({"registry":registry,"preferred_executor":selected},indent=2))
if __name__=="__main__":main()
