# Stage 2: Xeon full-model native Inspector–Executor integration

## Research goal (unchanged)
Deploy **Qwen/Qwen3-0.6B** locally on the Intel Xeon E7-4820 v3 and improve
latency, resident memory and energy/token subject to measured quality constraints.
The target is an adaptive compiler/runtime system with offline sensitivity
characterization, prepared precision-specific executors, lightweight runtime
inspection, a shared Monitor–Decide–Execute controller and weight/activation/KV
precision handling. Improvements must be evaluated relative to the strongest
eligible static baseline, not assumed.

The original proposal's Qwen3.5-0.8B target was changed to Qwen3-0.6B at the
operator's request. This is a *model change*, not an objective change.

## What is working now
- Stock llama.cpp Qwen3-0.6B inference and BF16/Q4/Q5 baseline measurements
  have been run on the four-core Xeon setup; preserve their separate reports.
- A *separate, pinned* Prototype 01 native backend
  (`a525623778136e22370f051fe50260498fcc6300`) builds with LLVM/MLIR
  22.1.8 and GCC 13.4 on this VM.
- Native synthetic self-tests cover 21 forced W/A configurations, two decoder
  architectures, fallback and variant-loading mechanics. These are *not*
  evidence of real Qwen3-0.6B inference, task quality or an adaptive speedup.
- The native backend currently instruments four FFN gate/up projection layers.
  All remaining transformer operations use the regular full-model llama.cpp path.

## First real-checkpoint gate (before long calibration)

```bash
git pull --ff-only
taskset -c 0-3 python tools/stage2.py smoke --threads 4 --context 512 --tokens 12
cat results/stage2-smoke/real_model_smoke.json
```

This fetches and converts the *official* Qwen3-0.6B checkpoint to a BF16
reference and a deployment Q4 GGUF using the pinned backend, then executes
three actual full-model decode modes under a fixed prompt: stock Q4, forced
FP32 activation path on the selected projections, forced A8 path on those
projections. It reports per-run decode throughput and process peak RSS with
backend/model hashes. It does *not* execute a calibrated adaptive policy.

The first invocation needs network access, checkpoint downloads, Torch CPU
conversion dependencies and disk space. It may have significant one-time
setup cost. Its native traces are cached for exact repeated inputs.
`results/stage2-smoke` is separate from `results/stage2` to prevent results
identity conflicts. Do not overwrite, edit or publish benchmark numbers
without their run provenance.

**Pass criteria:** all three modes complete 12 decode steps, all outputs are
finite, no unsupported-model/shape/quantization errors occur and the native
trace/report is written. **Fail:** stop and fix the native compatibility
problem rather than starting hours of calibration.

## Subsequent research stages
1. **Actual-model precision calibration:** run `stage2.py prepare` and then
   `stage2.py quick` for the original multi-precision fitting/held-out
   campaign. This profile is *not a fast smoke check*: it prepares multiple
   additional original-weight variants and evaluates many candidate paths.
2. **Cost-controlled experimental redesign:** narrow the candidate set after
   profiling and use a staged, resumable and statistically controlled
   campaign. Do not exhaustively evaluate 21 modes for every early debug.
3. **Sensitivity and error propagation:** measure layer and downstream quality
   changes on disjoint calibration/holdout inputs; implement and validate
   a genuine propagation-aware method if comparing with QEP.
4. **Unified policy:** combine calibration safety, live activation statistics,
   hardware load, cost and transition overhead in one controller. Measure
   inspector+dispatch overhead versus end-to-end decode.
5. **Extended precision:** full-layer/subgraph selection and validated KV
   alternatives; preserve model-specific Qwen3 KV semantics.
6. **Evidence:** repeated paired prompt/decode latency, Joules/token where
   counters are accessible, RSS, file/memory overhead, perplexity, task
   accuracy, CIs, ablations and quality-feasible static competitors.

## Methodological warnings
- Existing Q4/K/quantized artifact comparisons confound recipes and bit width.
- A few operator-local error thresholds cannot certify global accuracy.
- A forced A8/FP32 execution mode does not show that the runtime dynamically
  switches precision on real inputs; calibrate and demonstrate multi-scored
  decisions separately.
- QEP and T-MAC are literature **candidates**, not implemented features.
  T-MAC's LUT packing and kernel ABI need integration and a fair AVX2 comparison.
- Do not claim a 1.2x speedup, 5% overhead bound, energy efficiency or
  memory improvement without measured real-model evidence.

References: QEP (NeurIPS 2025),
https://proceedings.neurips.cc/paper_files/paper/2025/hash/df2034a516cbd617a96492cc476276c9-Abstract-Conference.html;
T-MAC, https://github.com/microsoft/T-MAC/.
