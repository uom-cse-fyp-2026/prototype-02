# NeuroMinds Prototype 02

**Target:** Qwen/Qwen3.5-0.8B (text-only) on Intel Xeon Linux CPU.

This is an experimental **end-to-end native inference and evaluation foundation**, not yet the finished compiler-directed adaptive LLM runtime from the FYP proposal. It runs the actual hybrid Qwen3.5 model through optimized llama.cpp and evaluates observed quality, CPU speed and memory before making conservative request-level quantization choices.

## VM setup

Prerequisites: git, cmake, C++ compiler, Python 3.10+, network and sufficient VM storage/RAM.

```bash
sudo apt-get update
sudo apt-get install -y git cmake build-essential python3-venv
python3 -m venv .venv
source .venv/bin/activate
pip install -e . pytest huggingface_hub
pytest -q
nm02 prepare --jobs 2 --variants BF16 Q4_K_M Q5_K_M
# Provide your own held-out, correctly licensed plain-text WikiText-2 test file.
nm02 evaluate --corpus /path/to/wiki.test.raw --threads 4 --repetitions 3 \
  --variants BF16 Q4_K_M Q5_K_M --out results/xeon
nm02 select --report results/xeon/report.json --memory-budget-mib 4096
nm02 generate --report results/xeon/report.json --memory-budget-mib 4096 \
  --threads 4 --prompt "Explain compiler-directed adaptive quantization."
```

Use `nm02 prepare --help` and `nm02 evaluate --help` for controls. Default backend ref `b9222` is a known llama.cpp version used by the third-party GGUF distributor; you can override it via `--llama-ref` and the exact checked-out SHA is recorded in the report. Quantized model artifacts are from `bartowski/Qwen_Qwen3.5-0.8B-GGUF`, derived from Qwen's official checkpoint; the variants were made with an importance matrix (imatrix).

## Features in this PR

- End-to-end inference through optimized native llama.cpp (not Python per-operator hot path).
- BF16 reference + Q4/Q5/Q8/Q3 variants, full-model PPL and native throughput measurement.
- CPU flags, backend commit, GGUF hash, held-out corpus hash, peak process RSS recorded.
- Request-shape-aware constrained selector: full-model PPL gate, RSS budget, empirically measured throughput and optional model reload switching cost.
- Actual `llama-cli` generation with selected model, unit tests for safety and selection behavior.

## Not implemented or claimed

No end-to-end Xeon measurements have yet been made. The proposed **MLIR/LLVM compilation passes**, **runtime activation Inspector**, **token-level same-loaded-model executor dispatch**, **QEP error compensation**, **T-MAC LUT kernels**, **KV/recurrent-state precision switching**, **energy monitoring**, **task accuracy**, and **statistical uncertainty studies** remain open research and engineering work. Current selector is per request, not per token. Model reload is expensive and is not hidden. PPL alone does not certify task accuracy.

See [research methodology and remaining validation](docs/METHODOLOGY.md). The strongest quality-feasible static quantized baseline, rather than BF16 alone, must be used when claiming benefits from adaptation.
