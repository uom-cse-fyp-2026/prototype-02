"""Select a measured executor at request admission; no live model switching."""
import argparse,json,math
from pathlib import Path

def select(registry,memory_mib,max_nll,reserve_mib=0):
    if not all(math.isfinite(x) and x>=0 for x in (memory_mib,max_nll,reserve_mib)):
        raise ValueError("Budgets must be finite and nonnegative")
    accepted=[]; rejected={}
    for r in registry:
        reasons=[]
        if not r["passes_screen"] or not math.isfinite(r["max_mean_nll_increase"]) or r["max_mean_nll_increase"]>max_nll: reasons.append("quality")
        if r["peak_rss_bytes"]/1048576+reserve_mib>memory_mib: reasons.append("memory")
        if not math.isfinite(r["tokens_per_second"]) or r["tokens_per_second"]<=0: reasons.append("invalid cost")
        if reasons: rejected[r["executor"]]=reasons
        else: accepted.append(r)
    chosen=max(accepted,key=lambda r:r["tokens_per_second"],default=None)
    return {"selected":chosen,"rejected":rejected,"memory_budget_mib":memory_mib,"reserve_mib":reserve_mib,"max_nll":max_nll}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--registry",type=Path,default=Path("results/stage5/registry.json"))
    p.add_argument("--memory-mib",type=float,required=True)
    p.add_argument("--max-nll",type=float,default=.05)
    p.add_argument("--reserve-mib",type=float,default=0)
    a=p.parse_args()
    data=json.loads(a.registry.read_text())
    print(json.dumps(select(data["registry"],a.memory_mib,a.max_nll,a.reserve_mib),indent=2))
if __name__=="__main__":main()
