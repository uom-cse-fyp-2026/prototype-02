"""Focused native per-token experiment using the pinned multi-precision runtime."""
import argparse,sys,json,hashlib,statistics
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parents[1]
BACKEND=ROOT/".deps/adaptive-native"
sys.path.insert(0,str(BACKEND/"tools"))
import multi_precision as mp
from llm_experiment import native

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--context",type=int,default=512)
    p.add_argument("--results",type=Path,default=ROOT/"results/stage8")
    p.add_argument("--combined-error-budget",type=float,default=.10)
    a=p.parse_args()
    a.model="qwen3-0.6b";a.profile="quick";a.command="calibrate"
    a.risk_k=10;a.variant_memory_mib=1536;a.peak_memory_mib=None;a.seed=42
    a.results=a.results.resolve()
    mp.initialize(a)
    candidates=["w4-a8","w4-afp32","wfp32-afp32"]
    if not set(candidates)<=set(a.configurations):raise RuntimeError("Missing native candidates")
    calibration=mp.selected_prompts("calibration",4)
    points=[]
    for precision in candidates:
        for hardware,condition in enumerate(("idle","contended")):
            _,ops=mp.probe(a,"focused",precision,f"{precision}-{condition}",calibration,8,condition)
            for (layer,projection),rows in mp.group_ops(ops).items():
                point=mp.policy_point(rows,rows)
                if point is not None:points.append(dict(layer=layer,projection=projection,precision=precision,hardware=hardware,**point))
    policy=a.results/"focused-policy.txt"
    policy.write_text(mp.policy_text(a.policy_key,points))
    evaluation=mp.selected_prompts("evaluation",3)
    options=[*mp.native_options(a),"--multi-policy",policy,"--multi-policy-key",a.policy_key,"--variant-memory-mib",a.variant_memory_mib,"--combined-error-budget",a.combined_error_budget,"--risk-k",a.risk_k]
    report=[]
    for condition in ("idle","contended"):
        requests=mp.batch(evaluation,12,condition)
        for label,mode,extra in [("stock","stock",[]),("adaptive","multi-scored",options)]:
            cases,ops=native(a,a.results/"evaluation",f"{condition}-{label}",a.deployment,mode,requests,extra=extra)
            if label=="adaptive" and not ops:raise RuntimeError("Missing per-token decisions")
            row={"condition":condition,"mode":label,"decode_tps":sum(c["decode_steps"] for c in cases)*1e6/sum(c["decode_us"] for c in cases),"selections":dict(Counter(o["precision"] for o in ops)),"decisions":len(ops),"cases":cases}
            report.append(row)
            print(json.dumps({k:v for k,v in row.items() if k!="cases"}),flush=True)
    (a.results/"focused-report.json").write_text(json.dumps({"calibrated_cells":len(points),"candidates":candidates,"local_error_budget":a.combined_error_budget,"rows":report,"global_quality_validated":False},indent=2)+"\n")
if __name__=="__main__":main()
