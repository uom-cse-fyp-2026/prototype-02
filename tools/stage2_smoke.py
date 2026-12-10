"""Short real-model integration test for the pinned native adaptive Qwen3 backend.

This is a correctness/latency smoke check, not statistical or quality evaluation.
"""
import argparse
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", type=Path, required=True)
    p.add_argument("--model", default="qwen3-0.6b")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--context", type=int, default=512)
    p.add_argument("--tokens", type=int, default=12)
    p.add_argument("--results", type=Path, required=True)
    args = p.parse_args()
    if args.threads < 1 or args.context < 256 or args.tokens < 1:
        p.error("threads and tokens must be positive; context must be >= 256")
    backend = args.backend.resolve()
    sys.path.insert(0, str(backend / "tools"))
    from llm_assets import BINARY, MODELS, prepare, sha_file
    from llm_experiment import native, request

    if not BINARY.is_file():
        p.error("Native binary missing: complete stage2 build first")
    if args.model not in MODELS:
        p.error("Model not configured: run stage2 configure")

    # This prepares and pins the actual checkpoint/deployment, not synthetic matrices.
    reference, deployment, manifest = prepare(args.model)
    directory = args.results.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    run_args = SimpleNamespace(model=args.model, threads=args.threads, context=args.context)
    prompt = ("Explain how quantization helps run language models locally on a CPU, "
              "and explain a trade-off between reduced memory and numerical accuracy.")
    measurements = []
    for mode in ("stock", "fp32", "a8"):
        # Same packed Q4 weights and same prompt; compare three FFN execution paths.
        cases, operations = native(
            run_args, directory / "traces", "real-model-" + mode, deployment,
            mode, [request("real-qwen3-smoke", prompt,
                           task="generation-timing", tokens=args.tokens)])
        case = cases[0]
        if case["decode_steps"] != args.tokens or not math.isfinite(case["decode_us"]) or case["decode_us"] <= 0:
            raise RuntimeError(f"Incomplete full-model decode in {mode}: {case}")
        measurements.append({
            "mode": mode,
            "decode_steps": case["decode_steps"],
            "tokens_per_s": case["decode_steps"] * 1e6 / case["decode_us"],
            "prefill_us": case["prefill_us"],
            "decode_us": case["decode_us"],
            "peak_rss_mib": case["peak_rss_bytes"] / 1048576,
            "operation_traces": len(operations),
        })
    summary = {
        "schema": 1, "kind": "native-full-model-smoke-not-performance-study",
        "model": args.model, "model_source": MODELS[args.model]["repo"],
        "model_revision": MODELS[args.model]["revision"],
        "backend_revision": "a525623778136e22370f051fe50260498fcc6300",
        "native_binary_sha256": sha_file(BINARY),
        "deployment_sha256": manifest["assets"]["deployment-q4.gguf"]["sha256"],
        "reference_sha256": manifest["assets"]["reference-bf16.gguf"]["sha256"],
        "threads": args.threads, "context": args.context,
        "tokens": args.tokens, "layers_under_test": MODELS[args.model]["projections"],
        "comparisons": measurements,
        "limitations": [
            "Only one request per mode; differences are not statistically significant",
            "No held-out accuracy, perplexity or quantization error propagation validation",
            "No calibrated adaptive MDE decision or KV adaptation tested",
            "Stock and forced modes use one Q4 deployment; BF16 is not a timing comparator",
        ],
    }
    target = directory / "real_model_smoke.json"
    target.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"report": str(target), "modes": measurements}, indent=2))


if __name__ == "__main__":
    main()
