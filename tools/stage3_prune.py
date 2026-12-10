"""Generate an offline screening shortlist, not a deployment safety policy."""
import argparse
import json
import math
from pathlib import Path

def prune(report, margin=0.1):
    kl_limit = report["max_kl"]
    nll_limit = report["max_nll_increase"]
    if kl_limit <= 0 or nll_limit <= 0 or margin < 0:
        raise ValueError("Invalid thresholds")
    layers = {}
    for row in report["rows"]:
        samples = row["samples"]
        if not samples:
            raise ValueError("Empty samples")
        kl = max(s["logit_kl"] for s in samples)
        nll = max(s["nll_increase"] for s in samples)
        values = [v for s in samples for v in (s["logit_kl"], s["nll_increase"], s["local_projection_error_max"], *s["hidden_error_by_layer"])]
        if not all(math.isfinite(v) for v in values):
            raise ValueError("Nonfinite measurements")
        ratio = max(kl/kl_limit, nll/nll_limit)
        status = "retain" if ratio <= 1 else "retest" if ratio <= 1+margin else "defer"
        item = {"weight_bits":row["weight_bits"] or 32,"activation_bits":row["activation_bits"] or 32,
                "status":status,"budget_ratio":ratio,"max_kl":kl,"max_nll_increase":nll,
                "max_local_error":max(s["local_projection_error_max"] for s in samples),
                "max_final_hidden_error":max(s["hidden_error_by_layer"][-1] for s in samples)}
        layers.setdefault(str(row["layer"]), []).append(item)
    for items in layers.values():
        items.sort(key=lambda x:x["budget_ratio"])
    counts = {s:sum(x["status"]==s for items in layers.values() for x in items) for s in ("retain","retest","defer")}
    return {"schema":1,"model":report["model"],"revision":report["revision"],
            "corpus_sha256":report["corpus_sha256"],"max_kl":kl_limit,"max_nll_increase":nll_limit,
            "retest_margin":margin,"counts":counts,"layers":layers,
            "reference":{"weight_bits":32,"activation_bits":32},
            "deployment_validated":False,
            "limitations":["Simulated quantization shortlist only","Unmeasured layers remain unclassified","Native precision equivalence, joint layer quality, cost and memory require validation"]}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,default=Path("results/stage3/sensitivity.json"))
    p.add_argument("--out",type=Path,default=Path("results/stage3/shortlist.json"))
    p.add_argument("--retest-margin",type=float,default=.1)
    a=p.parse_args()
    result=prune(json.loads(a.input.read_text()),a.retest_margin)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result["counts"],indent=2))
    print(a.out)

if __name__=="__main__":
    main()
