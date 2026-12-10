"""CLI for end-to-end GGUF inference, repeatable CPU benchmarks and bounded policies."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import statistics
import subprocess
import sys
import time

from .policy import Candidate, select

ROOT = Path(__file__).resolve().parents[1]
MODEL_REPO = "bartowski/Qwen_Qwen3.5-0.8B-GGUF"
FILES = {
    "BF16": "Qwen3.5-0.8B-bf16.gguf",
    "Q8_0": "Qwen3.5-0.8B-Q8_0.gguf",
    "Q5_K_M": "Qwen3.5-0.8B-Q5_K_M.gguf",
    "Q4_K_M": "Qwen3.5-0.8B-Q4_K_M.gguf",
    "Q3_K_M": "Qwen3.5-0.8B-Q3_K_M.gguf",
}
# llama.cpp b9222: the conversion release used by the GGUF provider, not a custom patch.
LLAMA_REF = "b9222"


def run_checked(command: list[str], *, timeout: int = 1800) -> tuple[str, float, float]:
    """Run command; measure wall clock and /proc RSS peak (Linux only)."""
    start = time.monotonic()
    peak = 0
    proc = subprocess.Popen(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        # communicate() is needed to drain pipes; /proc peak via sampled VmHWM in separate thread.
        import threading
        stop = threading.Event()
        def poll():
            nonlocal peak
            while not stop.wait(0.025):
                try:
                    for line in Path(f"/proc/{proc.pid}/status").read_text().splitlines():
                        if line.startswith("VmHWM:"):
                            peak = max(peak, int(line.split()[1]) / 1024)
                            break
                except (OSError, ValueError, IndexError):
                    pass
        watcher = threading.Thread(target=poll, daemon=True)
        watcher.start()
        try:
            out, err = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            out, err = proc.communicate()
            raise RuntimeError(f"Timeout executing {command[0]} ({timeout}s). stderr: {err[-1000:]}")
        finally:
            stop.set()
            watcher.join(timeout=1)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    if proc.returncode:
        raise RuntimeError(f"Command failed ({proc.returncode}): {command}\n{err[-3000:]}")
    return out + "\n" + err, time.monotonic() - start, peak


def _gguf_header(path: Path) -> bytes:\n    with path.open("rb") as f:\n        return f.read(4)\n\n\ndef sha256(path: Path) -> str:
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def binaries(source: Path) -> dict[str, Path]:
    base = source / "build" / "bin"
    names = {"bench": "llama-bench", "ppl": "llama-perplexity", "cli": "llama-cli"}
    result = {name: base / binary for name, binary in names.items()}
    missing = [str(binary) for binary in result.values() if not binary.is_file()]
    if missing:
        raise FileNotFoundError(f"Build llama.cpp first. Missing binaries: {missing}")
    return result


def prepare(args):
    source = args.source.resolve()
    if not (source / ".git").exists():
        source.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "https://github.com/ggml-org/llama.cpp", str(source)], check=True)
    subprocess.run(["git", "-C", str(source), "fetch", "--tags", "origin"], check=True)
    subprocess.run(["git", "-C", str(source), "checkout", args.llama_ref], check=True)
    subprocess.run(["cmake", "-S", str(source), "-B", str(source / "build"),
                    "-DCMAKE_BUILD_TYPE=Release", "-DGGML_CUDA=OFF", "-DGGML_NATIVE=ON"], check=True)
    subprocess.run(["cmake", "--build", str(source / "build"), "--parallel", str(args.jobs),
                    "--target", "llama-cli", "llama-bench", "llama-perplexity"], check=True)
    binaries(source)
    # Only fetch selected variants; no conversion, enormous PTQ search, or accidental whole-repo download.
    from huggingface_hub import hf_hub_download
    args.models.mkdir(parents=True, exist_ok=True)
    for name in args.variants:
        file = FILES[name]
        local = hf_hub_download(repo_id=MODEL_REPO, filename=file, local_dir=args.models)
        if not Path(local).is_file() or Path(local).stat().st_size < 1024 or _gguf_header(Path(local)) != b"GGUF":
            raise ValueError(f"Invalid GGUF header for {file}")
        print(f"{name}: {local} sha256={sha256(Path(local))}")
    print("Preparation finished. Record the Git SHA and model hashes in every experiment.")


def extract_bench(output: str) -> tuple[float, float]:
    """Parse native llama-bench JSON rows; fail closed on changed upstream output."""
    decoder = json.JSONDecoder()
    entries = None
    for index, char in enumerate(output):
        if char != "[":
            continue
        try:
            value, _ = decoder.raw_decode(output[index:])
            if isinstance(value, list) and value and isinstance(value[0], dict) and "avg_ts" in value[0]:
                entries = value
                break
        except (ValueError, TypeError):
            continue
    if entries is None:
        raise ValueError("llama-bench JSON output not found; check upstream CLI version")
    prefills = [float(row["avg_ts"]) for row in entries if int(row.get("n_prompt", 0)) > 0 and int(row.get("n_gen", 0)) == 0]
    decodes = [float(row["avg_ts"]) for row in entries if int(row.get("n_gen", 0)) > 0 and int(row.get("n_prompt", 0)) == 0]
    if not prefills or not decodes or min(*prefills, *decodes) <= 0:
        raise ValueError("Missing valid prompt and generation benchmark rows")
    return statistics.median(prefills), statistics.median(decodes)


def extract_ppl(output: str) -> float:
    matches = re.findall(r"Final estimate:\s*PPL\s*=\s*([0-9]+(?:\.[0-9]+)?)", output, flags=re.I)
    if not matches:
        raise ValueError("No final PPL estimate found; investigate llama-perplexity output")
    value = float(matches[-1])
    if not math.isfinite(value) or value <= 0:
        raise ValueError("Invalid perplexity")
    return value


def cpu_identity():
    cpu = Path("/proc/cpuinfo")
    lines = cpu.read_text().splitlines() if cpu.exists() else []
    names = [line.split(":", 1)[1].strip() for line in lines if line.startswith("model name")]
    flags = [line.split(":", 1)[1].strip() for line in lines if line.startswith("flags")]
    return {"platform": platform.platform(), "cpu": names[0] if names else "unknown",
            "flags": flags[0] if flags else "", "affinity": sorted(os.sched_getaffinity(0))
            if hasattr(os, "sched_getaffinity") else [], "python": sys.version.split()[0]}


def experiment(args):
    if args.threads < 1 or args.context < 256 or args.repetitions < 1:
        raise ValueError("Invalid benchmark configuration")
    if not args.corpus.is_file() or not args.corpus.read_text(encoding="utf-8").strip():
        raise ValueError("A real, nonempty held-out corpus file is required for full-model PPL")
    bins = binaries(args.source)
    args.out.mkdir(parents=True, exist_ok=True)
    commit = subprocess.check_output(["git", "-C", str(args.source), "rev-parse", "HEAD"], text=True).strip()
    corpus_hash = sha256(args.corpus)
    records = {}
    for variant in args.variants:
        model = args.models / FILES[variant]
        if not model.is_file() or model.stat().st_size < 1024 or _gguf_header(model) != b"GGUF":
            raise ValueError(f"Missing or malformed model {model}; use prepare")
        common = ["-m", str(model), "-t", str(args.threads), "-ngl", "0"]
        bench, bench_elapsed, bench_rss = run_checked([str(bins["bench"]), *common,
            "-p", str(args.prompt_tokens), "-n", str(args.generated_tokens),
            "-r", str(args.repetitions), "-o", "json"], timeout=args.timeout)
        pp, tg = extract_bench(bench)
        ppl_out, ppl_elapsed, ppl_rss = run_checked([str(bins["ppl"]), *common,
            "-f", str(args.corpus), "-c", str(args.context), "-b", str(args.context),
            "-ub", str(min(128, args.context))], timeout=args.timeout)
        ppl = extract_ppl(ppl_out)
        result = {
            "ppl": ppl, "prefill_tps": pp, "decode_tps": tg,
            "peak_rss_mib": max(bench_rss, ppl_rss), "artifact_mib": model.stat().st_size / 1048576,
            "bench_s": bench_elapsed, "ppl_s": ppl_elapsed, "model_sha256": sha256(model)}
        if result["peak_rss_mib"] <= 0:
            raise RuntimeError("Peak RSS not captured; this benchmark requires Linux /proc")
        records[variant] = result
        print(f"{variant}: PPL={ppl:.4f} prefill={pp:.2f} tok/s decode={tg:.2f} tok/s RSS={result['peak_rss_mib']:.1f} MiB", flush=True)
        # checkpoint after each finished variant; interrupted experiments can be inspected
        payload = {"status": "partial", "results": records}
        (args.out / "partial.json").write_text(json.dumps(payload, indent=2) + "\n")
    report = {
        "schema": 1, "status": "complete", "created_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": "Qwen/Qwen3.5-0.8B", "gguf_provider": MODEL_REPO, "llama_cpp_sha": commit,
        "cpu": cpu_identity(), "threads": args.threads, "context": args.context,
        "prompt_tokens": args.prompt_tokens, "generated_tokens": args.generated_tokens,
        "repetitions": args.repetitions, "corpus_sha256": corpus_hash,
        "results": records}
    target = args.out / "report.json"
    target.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Results: {target}")


def load_candidates(report: Path) -> dict[str, Candidate]:
    data = json.loads(report.read_text())
    if data.get("status") != "complete":
        raise ValueError("Refusing incomplete evaluation report")
    return {name: Candidate(name, **{key: row[key] for key in (
        "ppl", "prefill_tps", "decode_tps", "peak_rss_mib", "artifact_mib")})
        for name, row in data["results"].items()}


def choose(args):
    selected = select(load_candidates(args.report),
        max_relative_ppl=args.max_relative_ppl, memory_budget_mib=args.memory_budget_mib,
        prompt_tokens=args.prompt_tokens, generated_tokens=args.generated_tokens,
        resident=args.resident, transition_seconds=args.transition_seconds)
    print(json.dumps(selected, indent=2))
    if not selected["selected"]:
        raise SystemExit(2)
    return selected["selected"]


def generate(args):
    selected = choose(args)
    path = args.models / FILES[selected]
    if not path.is_file():
        raise FileNotFoundError(f"Missing selected GGUF: {path}")
    native = binaries(args.source)["cli"]
    # Explicit fresh-process model load. This is request-level dispatch, not per-token adaptive kernels.
    command = [str(native), "-m", str(path), "-t", str(args.threads),
               "-ngl", "0", "-c", str(args.context), "-n", str(args.generated_tokens),
               "--temp", "0", "-p", args.prompt]
    subprocess.run(command, check=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    prepare_p = sub.add_parser("prepare", help="build native CPU backend and fetch selected GGUFs")
    prepare_p.add_argument("--source", type=Path, default=ROOT / ".deps" / "llama.cpp")
    prepare_p.add_argument("--models", type=Path, default=ROOT / "models")
    prepare_p.add_argument("--llama-ref", default=LLAMA_REF)
    prepare_p.add_argument("--jobs", type=int, default=2)
    prepare_p.add_argument("--variants", nargs="+", choices=FILES, default=["BF16", "Q4_K_M", "Q5_K_M"])
    evaluate = sub.add_parser("evaluate", help="run actual full-model perplexity and native CPU speed")
    evaluate.add_argument("--source", type=Path, default=ROOT / ".deps" / "llama.cpp")
    evaluate.add_argument("--models", type=Path, default=ROOT / "models")
    evaluate.add_argument("--corpus", type=Path, required=True)
    evaluate.add_argument("--out", type=Path, default=ROOT / "results" / "campaign")
    evaluate.add_argument("--variants", nargs="+", choices=FILES, default=["BF16", "Q4_K_M", "Q5_K_M"])
    evaluate.add_argument("--threads", type=int, default=4)
    evaluate.add_argument("--context", type=int, default=512)
    evaluate.add_argument("--prompt-tokens", type=int, default=128)
    evaluate.add_argument("--generated-tokens", type=int, default=64)
    evaluate.add_argument("--repetitions", type=int, default=3)
    evaluate.add_argument("--timeout", type=int, default=3600)
    for command in ("select", "generate"):
        s = sub.add_parser(command)
        s.add_argument("--report", type=Path, required=True)
        s.add_argument("--max-relative-ppl", type=float, default=0.05)
        s.add_argument("--memory-budget-mib", type=float, default=4096)
        s.add_argument("--prompt-tokens", type=int, default=128)
        s.add_argument("--generated-tokens", type=int, default=64)
        s.add_argument("--resident", choices=FILES)
        s.add_argument("--transition-seconds", type=float, default=0.0)
        if command == "generate":
            s.add_argument("--prompt", required=True)
            s.add_argument("--source", type=Path, default=ROOT / ".deps" / "llama.cpp")
            s.add_argument("--models", type=Path, default=ROOT / "models")
            s.add_argument("--threads", type=int, default=4)
            s.add_argument("--context", type=int, default=512)
    return p


def main():
    args = parser().parse_args()
    if args.command == "prepare":
        prepare(args)
    elif args.command == "evaluate":
        experiment(args)
    elif args.command == "select":
        choose(args)
    elif args.command == "generate":
        generate(args)


if __name__ == "__main__":
    main()
