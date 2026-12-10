"""Request-level Monitor-Decide-Execute demonstration using measured native registry."""
import argparse,json,os,sys,time,hashlib,math
from pathlib import Path
from stage6_select import select
ROOT=Path(__file__).resolve().parents[1]
BACKEND=ROOT/".deps/adaptive-native"
sys.path.insert(0,str(BACKEND/"tools"))
from llm_assets import prepare,MODELS,BINARY
from llm_experiment import native,request

def available():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):return int(line.split()[1])/1024
    raise RuntimeError("MemAvailable unavailable")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--registry",type=Path,default=ROOT/"results/stage5/registry.json")
    p.add_argument("--memory-mib",type=float,default=1024)
    p.add_argument("--reserve-mib",type=float,default=0)
    p.add_argument("--max-nll",type=float,default=.05)
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--context",type=int,default=512)
    p.add_argument("--tokens",type=int,default=32)
    p.add_argument("--results",type=Path,default=ROOT/"results/stage7")
    p.add_argument("--prompt",default="Explain why quantization helps language models run on CPUs.")
    a=p.parse_args();a.model="qwen3-0.6b";a.results=a.results.resolve()
    if a.results.exists() and any(a.results.iterdir()):p.error("Use a fresh results directory")
    registry=json.loads(a.registry.read_text())
    if registry["binary_sha256"]!=hashlib.sha256(Path(BINARY).read_bytes()).hexdigest():p.error("Registry binary mismatch")
    _,deployment,_=prepare(a.model)
    start=time.perf_counter_ns()
    free=available()
    monitored=time.perf_counter_ns()
    decision=select(registry["registry"],min(free,a.memory_mib),a.max_nll,a.reserve_mib)
    decided=time.perf_counter_ns()
    report={"available_memory_mib":free,"decision":decision,"monitor_us":(monitored-start)/1000,"decision_us":(decided-monitored)/1000,"affinity":sorted(os.sched_getaffinity(0)),"threads":a.threads,"scope":"request admission only"}
    a.results.mkdir(parents=True,exist_ok=True)
    if decision["selected"] is not None:
        label=decision["selected"]["executor"]
        os.environ["NM02_FUSE_W4A8"]="1" if label=="fused" else "0"
        extra=[] if label=="stock" else ["--precision","w4-a8","--ffn-width",MODELS[a.model]["intermediate"]]
        cases,ops=native(a,a.results,label,deployment,"stock" if label=="stock" else "multi-forced",[request("demo",a.prompt,task="generate",tokens=a.tokens)],extra=extra)
        c=cases[0]
        report.update({"execution":c,"generated_text":bytes.fromhex(c["text_hex"]).decode("utf-8",errors="replace"),"observed_peak_rss_mib":c["peak_rss_bytes"]/1048576,"observed_budget_pass":c["peak_rss_bytes"]/1048576+a.reserve_mib<=decision["memory_budget_mib"],"projection_traces":len(ops)})
    (a.results/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))
if __name__=="__main__":main()
