# Research contract, validity and gaps

## Status

This repository is a **working end-to-end benchmarking and request-level precision-selection foundation**, not the entire proposed compiler-directed token-level adaptive runtime. It uses stock optimized llama.cpp CPU executors for Qwen3.5-0.8B hybrid Gated DeltaNet/attention, not a custom MLIR/LLVM code-generated kernel. Do not call this an implemented T-MAC or QEP system.

## Established techniques to evaluate

1. Optimized ggml/llama.cpp kernels implement a defensible native CPU baseline, with multiple actual full-model weight precisions.
2. QEP (Arai & Ichikawa, NeurIPS 2025) informs propagation-aware sensitivity profiling; the paper's compensation algorithm is **not** implemented here. Future work requires a genuine integration at layer boundaries with held-out validation.
3. T-MAC (Wei et al., EuroSys 2025) informs LUT-based low-bit kernel selection; integrating it requires compatible kernels, packing, ABI and CPU benchmarks; the T-MAC optimization is **not** present in stock llama.cpp.
4. Inspector–Executor: current inspection is request-level policy gating using **measured model-quality, throughput and memory**. No runtime activation guard or token-level precision switch exists.
5. MDE: current cost planner can account for a measured model-reload switching penalty and different prompt/decode work. Monitoring thermal state, frequency/energy, OS pressure, and real resident model switches is future work.
6. KV quantization is deliberately held constant: Qwen3.5's hybrid attention+DeltaNet states must not be treated as conventional transformer KV everywhere.

## Methodology

**Offline**: Download verifiable variant artifacts from one GGUF supplier; freeze backend SHA, corpus hash, CPU identity, affinity and thread count; measure BF16-relative PPL, prompt throughput, generation throughput, model file bytes and peak RSS. Use disjoint text for calibration and evaluation in future policy fitting; currently no threshold is learned from calibration.

**Selection**: Accept only variants with PPL <= (1 + epsilon) * BF16 PPL and peak RSS <= budget; predict request time from measured prompt/decode tokens/s. If switching away from a resident variant, include measured model reload cost. No accuracy certification for unseen inputs.

**Evaluation**: Use held-out, properly sourced WikiText-2 raw test text (supplied by operator), fixed length/batch/context, identical thread affinity and repeated native benchmarks. Compare every quant against BF16 and strongest static baseline *that passes the same constraints*. Report total campaign wall time separately from warm native inference. Record host load and memory availability if undertaking stressed tests. Qwen3.5 is multimodal; this study tests text-only input.

**Threats to validity**: A GGUF provider's mixed-precision recipes may differ between variants and may use importance matrices; comparison is of *artifacts*, not pure weight-bit effect. Perplexity on one corpus is not task accuracy. Shared VM scheduling and NUMA may distort time. Sampling /proc VmHWM misses memory from grandchildren. llama-bench reports throughput from distinct microbenchmark workloads: the cost estimator is not a validated exact E2E latency. Request-level switching by launching llama-cli is expensive; zero transition cost is valid only when no switch is needed or when measuring steady-state independent sessions.

## Explicit acceptance requirements still outstanding

- Execute actual Qwen3.5 GGUF inference on the Xeon VM with correct CPU-only backend.
- Persist real report.json, toolchain commit and model SHA; verify data is genuinely from VM.
- Confirm llama-bench JSON/perplexity CLI options against the pinned build.
- Add held-out full-model *task accuracy* benchmarks and bootstrap confidence intervals.
- Implement sensitivity/propagation analysis and compare a genuinely propagation-aware PTQ candidate.
- Implement MLIR/LLVM generated operator(s), prepared executor registry, lightweight activation Inspector, shared MDE planner and same-loaded-model hot dispatch; measure dispatch+inspection <5% of per-token time.
- Implement KV/state-aware adaptation only after Qwen3.5 compatibility and numerical correctness are demonstrated.
- Collect calibrated per-token energy where hardware counters permit, otherwise mark unavailable.
- Compare with native BF16, Q8, Q5, Q4, Q3, strongest quality-feasible static, and any genuinely integrated T-MAC path.
- Evaluate stress cases, input drift, fallback, controller ablations, transitions, 95% CIs and energy/quality/memory trade-offs.

A claimed >=1.2x speedup must be **measured relative to the strongest feasible static comparator**, not assumed.

References:
- https://proceedings.neurips.cc/paper_files/paper/2025/hash/df2034a516cbd617a96492cc476276c9-Abstract-Conference.html
- https://github.com/microsoft/T-MAC
- https://github.com/ggml-org/llama.cpp
- https://huggingface.co/Qwen/Qwen3.5-0.8B
