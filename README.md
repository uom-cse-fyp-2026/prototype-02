# NeuroMinds — Prototype 02

Compiler-Directed Adaptive Quantization for Edge LLMs

University of Moratuwa · Department of Computer Science and Engineering

**Status:** Experimental research prototype — December 2026 progress review.

Prototype 02 runs Qwen3-0.6B end to end on an Intel Xeon CPU and demonstrates native, hardware-dependent precision selection during decoding. It investigates whether offline sensitivity analysis, compiler-assisted executors and runtime decisions can improve inference efficiency while respecting numerical quality and memory constraints.

The prototype demonstrates adaptive execution, but does **not** yet meet the global quality or efficiency targets.

## Architecture

```mermaid
flowchart TD
    A[Official Qwen3 checkpoint] --> B[Offline sensitivity and candidate screening]
    A --> C[Native weight variants and MLIR/LLVM executors]
    B --> D[Experimental global precision allocation]
    C --> E[Native calibration and measured executor registry]
    E --> F[Request-level monitor and selector]
    E --> G[Per-token inspector and precision selection]
    G --> H[Native FFN projection execution]
    H --> I[Full-model quality and performance evaluation]
    F --> J[Stock or custom executor dispatch]
```

The request-admission and per-token workflows are separate executable paths; their unified integration remains outstanding. The sensitivity shortlist and simulated global allocation are experimental analyses, not deployed native precision plans.

## Experimental platform

| Item | Configuration |
|---|---|
| Model | Qwen/Qwen3-0.6B |
| Transformer layers | 28 |
| Hidden / FFN width | 1024 / 3072 |
| CPU | Intel Xeon E7-4820 v3, AVX2/FMA/F16C |
| Execution | CPU only, 4 threads, context 512 |
| Adaptive scope | FFN gate and up projections in layers 0, 9, 18, 27 |
| Native backend | Pinned Prototype 01 multi-precision runtime, patched llama.cpp, MLIR/LLVM |
| Quality corpus | WikiText-2 subsets |

The machine is shared; CPU affinity reduces but does not eliminate interference. No AVX-512, VNNI or AMX is available on this CPU.

## Implementation and experiments

| Stage | Implementation | Purpose |
|---|---|---|
| 1 | `nm02` | Static model baseline and request-level model selection |
| 2 | `tools/stage2.py` | Native backend setup, build and validation |
| 3 | `tools/stage3_*.py` | Sensitivity, pruning, joint evaluation and global allocation |
| 4 | `tools/stage4.py`, `tools/stage4_bench.py` | Optional fused gate/up executor and benchmark |
| 5 | `tools/stage5_native.py` | Native quality screen and measured executor registry |
| 6 | `tools/stage6_select.py` | Quality- and memory-constrained executor selection |
| 7 | `tools/stage7_demo.py` | Request-level memory monitoring and inference dispatch |
| 8 | `tools/stage8_adaptive.py` | Focused native calibration and per-token adaptive execution |
| 9 | `tools/stage9_quality.py` | End-to-end teacher-forced perplexity evaluation |

## Results

### Static baseline (initial smoke test)

| Model | Decode tokens/s | Perplexity | Peak RSS (MiB) |
|---|---:|---:|---:|
| BF16 | 6.64 | 23.0757 | 1777.19 |
| Q4_K_M | 22.22 | 24.0639 | 1002.76 |
| Q5_K_M | 16.75 | 23.5606 | 864.02 |

Q4_K_M achieved 3.34x decode throughput relative to BF16. This is a **static quantization benefit**, not an adaptive speedup. These initial results use a different backend build and corpus subset from the later native experiments.

### Offline sensitivity and global allocation

- Screened six simulated weight/activation combinations across all 28 layers (168 candidates).
- Retained 83, marked 6 for retesting and deferred 79.
- All four tested joint plans failed at least one global quality criterion.
- Greedy allocation selected six W4A8 layers but failed the subsequent disjoint-window audit: maximum KL divergence 0.010468 against a 0.01 limit.

Simulation uses quantize/dequantize with FP32 arithmetic, not native GGUF kernels. The screening and audit windows are from the same corpus subset; they do not constitute independent final validation.

### Native executor benchmark

| Executor | Median decode tokens/s | Peak RSS (MiB, quality run) | Max mean NLL increase vs stock |
|---|---:|---:|---:|
| Stock | 25.05 | 781.24 | 0 |
| Unfused | 19.62 | 580.94 | 0.01332 |
| Fused | 19.74 | 580.88 | 0.01332 |

Fusion improved throughput by 0.64% over the unfused custom executor, but remained slower than stock. Measured RSS was approximately 25.6% lower for the fused executor; this is workload-specific and not a guaranteed memory bound. Generation-timing traces do not establish generated-text equivalence.

### Native per-token adaptation

| Condition | Stock tokens/s | Adaptive tokens/s | W4A8 decisions | WFP32AFP32 decisions |
|---|---:|---:|---:|---:|
| Idle | 24.5686 | 17.9677 | 175 | 113 |
| Contended | 0.4761 | 0.4854 | 248 | 40 |

Three prompts, 12 decode tokens each, four adaptive layers and two projections yield 288 decisions per condition. W4A8 selection increased from 60.8% to 86.1% under contention. W4AFP32 was calibrated but not selected. Adaptive throughput was 26.9% lower under idle conditions and 1.95% higher under contention; the latter is not a statistically established improvement.

### End-to-end quality

Four WikiText-2 sequences, 32 scored tokens each, per configuration and condition. Lower perplexity is better.

| Condition | BF16 | Stock Q4 | Adaptive | Adaptive degradation vs BF16 |
|---|---:|---:|---:|---:|
| Idle | 38.2947 | 45.7059 | 45.1653 | +17.94% |
| Contended | 38.2947 | 45.7059 | 46.2602 | +20.80% |

The 5% relative perplexity criterion failed for both stock Q4 and adaptive execution. Adaptive perplexity was 1.18% lower than stock in idle conditions and 1.21% higher under contention. The quality run recorded 2,048 adaptive projection decisions. A local projection-error budget (10%) does not guarantee a global perplexity bound.

These are small screening experiments, not full-corpus or task-accuracy validation.

## Reproduction

Run from the repository root on Linux x86-64. Python 3.10+ is required for the baseline CLI; the native toolchain and conversion environment are prepared separately. On older systems, use a user-local Python installation rather than replacing system Python.

```bash
uv python install 3.12
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e . pytest huggingface_hub
python -m pytest -q

nm02 prepare --jobs 4 --variants BF16 Q4_K_M Q5_K_M
mkdir -p datasets
curl -fL https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip -o datasets/wikitext.zip
unzip -o datasets/wikitext.zip -d datasets
head -c 50000 datasets/wikitext-2-raw/wiki.test.raw > datasets/wiki.smoke.raw
```

Choose four available physical cores on one NUMA node. The following affinity is specific to the measured machine; adjust it on other hosts.

```bash
CPUS=30,34,37,38
taskset -c "$CPUS" nm02 evaluate --corpus datasets/wiki.smoke.raw --threads 4 --context 512 --prompt-tokens 128 --generated-tokens 64 --repetitions 3 --variants BF16 Q4_K_M Q5_K_M --out results/smoke

python tools/stage2.py configure
python tools/stage2.py setup
python tools/stage2.py build --jobs 4
taskset -c "$CPUS" python tools/stage2.py validate
taskset -c "$CPUS" python tools/stage2.py smoke --threads 4 --context 512 --tokens 12 --results results/native-smoke

PY=$(find .deps/adaptive-native/.deps/llm-envs -path '*/convert-*/bin/python' -print -quit)
test -n "$PY"
taskset -c "$CPUS" "$PY" tools/stage3_sensitivity.py --corpus datasets/wiki.smoke.raw --threads 4 --tokens 64 --samples 2 --layers all --out results/stage3/sensitivity_all.json
python tools/stage3_prune.py --input results/stage3/sensitivity_all.json --out results/stage3/shortlist_all.json
taskset -c "$CPUS" "$PY" tools/stage3_joint.py --corpus datasets/wiki.smoke.raw --threads 4 --tokens 64 --samples 4
taskset -c "$CPUS" "$PY" tools/stage3_allocate.py --corpus datasets/wiki.smoke.raw --threads 4 --tokens 64 --samples 2 --max-trials 56

python tools/stage4.py install --jobs 4
taskset -c "$CPUS" python tools/stage2.py validate
NM02_FUSE_W4A8=1 taskset -c "$CPUS" python tools/stage2.py validate
taskset -c "$CPUS" "$PY" tools/stage4_bench.py --threads 4 --context 512 --tokens 32 --repetitions 3
taskset -c "$CPUS" "$PY" tools/stage5_native.py --corpus datasets/wikitext-2-raw/wiki.valid.raw --threads 4 --context 512 --tokens 32

python tools/stage6_select.py --memory-mib 1024
python tools/stage6_select.py --memory-mib 650
python tools/stage6_select.py --memory-mib 650 --max-nll 0.01
taskset -c "$CPUS" "$PY" tools/stage7_demo.py --memory-mib 1024 --results results/demo-normal
taskset -c "$CPUS" "$PY" tools/stage7_demo.py --memory-mib 650 --results results/demo-restricted

taskset -c "$CPUS" "$PY" tools/stage8_adaptive.py --threads 4 --context 512
taskset -c "$CPUS" "$PY" tools/stage9_quality.py --corpus datasets/wikitext-2-raw/wiki.test.raw --threads 4 --context 512 --tokens 32 --samples 4
```

Use fresh output directories for repeated experiments. Preserve the same binary, model artifacts, affinity and calibration policy when comparing results. The native setup downloads dependencies and model assets; initial preparation and contended evaluation may take considerable time. The 650 MiB demonstration is a software admission budget, not an enforced operating-system memory limit.

## Evidence and provenance

- [Static baseline report](results/baselines/xeon_4threads_smoke.json)
- [All-layer sensitivity](results/stage3/sensitivity_all.json)
- [Joint precision plans](results/stage3/joint.json)
- [Global allocation audit](results/stage3/allocation.json)
- [Native executor benchmark](results/stage4/report.json)
- [Measured executor registry](results/stage5/registry.json)
- [End-to-end quality report](results/stage9/quality-report.json)

Stage 8 measurements above are from the completed terminal run; its report and policy should also be archived at `results/stage8/focused-report.json` and `results/stage8/focused-policy.txt`. Stage 7 demonstration outputs have not been independently verified.

## Research status and limitations

- **Demonstrated:** full-model CPU inference, native MLIR/LLVM executor integration, sensitivity screening, per-token weight/activation precision decisions and hardware-dependent selection.
- **Implemented, verification pending:** request-level monitor, constrained selector and dispatch demonstration.
- **Not achieved:** global quality constraint, 1.2x efficiency improvement over the strongest feasible static baseline.
- **Remaining:** unified request/per-token runtime, broader native adaptive coverage, globally validated precision plans, lower-overhead executors, KV-cache adaptation, energy and task-accuracy evaluation, repeated controlled benchmarks and uncertainty estimates.
- QEP compensation and T-MAC LUT kernels are research directions, not implemented features.

The strongest quality-feasible static baseline must be used for final efficiency claims. The current experiments do not establish an adaptive energy or performance advantage.

## Related documentation

- [Methodology](docs/METHODOLOGY.md)
- [Native integration](docs/STAGE2_IMPLEMENTATION.md)
- [Prototype 01 multi-precision implementation](https://github.com/uom-cse-fyp-2026/prototype-01/pull/2)
- [Prototype 02 development PR](https://github.com/uom-cse-fyp-2026/prototype-02/pull/1)
