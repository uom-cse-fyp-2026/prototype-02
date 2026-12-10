"""Offline downstream sensitivity screening; simulated quantization, not kernel timing."""
import argparse
import json
import os
from pathlib import Path
import sys

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--layers", default="0,9,18,27")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--tokens", type=int, default=64)
    p.add_argument("--samples", type=int, default=2)
    p.add_argument("--corpus", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("results/stage3/sensitivity.json"))
    p.add_argument("--max-kl", type=float, default=0.01)
    p.add_argument("--max-nll-increase", type=float, default=0.05)
    a = p.parse_args()
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer
    root = Path(__file__).resolve().parents[1]
    backend = root / ".deps/adaptive-native"
    catalog = json.loads((backend / "configs/llm-models.json").read_text())
    cfg = catalog["models"]["qwen3-0.6b"]
    from huggingface_hub import snapshot_download
    snapshot = snapshot_download(cfg["repo"], revision=cfg["revision"],
        cache_dir=backend / ".deps/huggingface/hub", local_files_only=True)
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    model = AutoModelForCausalLM.from_pretrained(snapshot, torch_dtype=torch.float32,
        local_files_only=True, attn_implementation="eager").eval()
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    layers = list(range(len(model.model.layers))) if a.layers == "all" else [int(x) for x in a.layers.split(",")]
    if not layers or any(i < 0 or i >= len(model.model.layers) for i in layers):
        p.error("Invalid layers")
    if a.tokens < 2 or a.samples < 1:
        p.error("Need at least two tokens and one sample")
    ids = tokenizer(a.corpus.read_text(encoding="utf-8"), add_special_tokens=False,
                    return_tensors="pt", truncation=True, max_length=a.tokens*a.samples).input_ids
    if ids.shape[1] < a.tokens*a.samples:
        p.error("Corpus too short")
    batches = list(ids.split(a.tokens, dim=1))
    def quant(x, bits, group):
        shape = x.shape
        y = x.reshape(-1, group)
        qmax = (1 << (bits-1))-1
        scale = y.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)/qmax
        return ((y/scale).round().clamp(-qmax,qmax)*scale).reshape(shape)
    def rel(x,y):
        return float((x-y).norm()/y.norm().clamp_min(1e-12))
    def nll(logits, ids):
        return float(F.cross_entropy(logits[:,:-1].reshape(-1,logits.shape[-1]),ids[:,1:].reshape(-1)))
    rows = []
    with torch.inference_mode():
        refs = [model(input_ids=x, use_cache=False, output_hidden_states=True) for x in batches]
        for layer in layers:
            mlp = model.model.layers[layer].mlp
            for wb, ab in [(None,8),(None,4),(4,None),(4,8),(4,4),(3,8)]:
                metrics = []
                local = []
                handles = []
                def hook(mod, args, output):
                    x = args[0]
                    w = mod.weight
                    y = F.linear(quant(x,ab,x.shape[-1]) if ab else x,
                                 quant(w,wb,32) if wb else w, mod.bias)
                    local.append(rel(y,output))
                    return y
                try:
                    for module in (mlp.gate_proj, mlp.up_proj):
                        handles.append(module.register_forward_hook(hook))
                    for x, ref in zip(batches, refs):
                        local.clear()
                        out = model(input_ids=x, use_cache=False, output_hidden_states=True)
                        lp = ref.logits.log_softmax(-1)
                        lq = out.logits.log_softmax(-1)
                        kl = float((lp.exp()*(lp-lq)).sum(-1).mean())
                        metrics.append({"local_projection_error_max":max(local),
                            "hidden_error_by_layer": [rel(y,z) for y,z in zip(out.hidden_states,ref.hidden_states)],
                            "logit_kl":max(0.,kl), "nll_increase":nll(out.logits,x)-nll(ref.logits,x)})
                finally:
                    for h in handles: h.remove()
                row = {"layer":layer,"weight_bits":wb,"activation_bits":ab,"samples":metrics,
                       "passes_screen":all(m["logit_kl"]<=a.max_kl and m["nll_increase"]<=a.max_nll_increase for m in metrics)}
                rows.append(row)
                print(layer,wb,ab,row["passes_screen"],flush=True)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    import hashlib
    report = {"schema":1,"model":cfg["repo"],"revision":cfg["revision"],"cpu_affinity":sorted(os.sched_getaffinity(0)),
        "threads":a.threads,"tokens":a.tokens,"samples":a.samples,"corpus_sha256":hashlib.sha256(a.corpus.read_bytes()).hexdigest(),
        "max_kl":a.max_kl,"max_nll_increase":a.max_nll_increase,"rows":rows,
        "limitations":["FP32 simulated symmetric group-32 weights and per-token activations, not GGUF kernels",
        "One layer perturbed at a time, both gate and up; no joint cross-layer guarantee",
        "Screening only, not held-out validation or latency measurement"]}
    a.out.write_text(json.dumps(report,indent=2)+"\n")
    print(a.out)

if __name__ == "__main__":
    main()
