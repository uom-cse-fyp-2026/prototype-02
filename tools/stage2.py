"""Prepare the pinned Prototype 01 native adaptive backend without changing stock llama.cpp."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import shutil

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / ".deps" / "adaptive-native"
REV = "a525623778136e22370f051fe50260498fcc6300"
URL = "https://github.com/uom-cse-fyp-2026/prototype-01.git"
MODEL = "qwen3-0.6b"

def run(*args, cwd=BACKEND):
    subprocess.run([str(x) for x in args], cwd=cwd, check=True)

def configure():
    from huggingface_hub import HfApi, hf_hub_download
    if not BACKEND.exists():
        BACKEND.parent.mkdir(parents=True, exist_ok=True)
        run("git", "clone", "--no-checkout", URL, BACKEND, cwd=ROOT)
    run("git", "fetch", "origin", REV)
    run("git", "checkout", "--detach", REV)
    catalog = BACKEND / "configs/llm-models.json"
    data = json.loads(catalog.read_text())
    existing = data["models"].get(MODEL)
    revision = existing["revision"] if existing else HfApi().model_info("Qwen/Qwen3-0.6B").sha
    config = json.loads(Path(hf_hub_download("Qwen/Qwen3-0.6B", "config.json", revision=revision)).read_text())
    assert "Qwen3ForCausalLM" in config["architectures"]
    layers = config["num_hidden_layers"]
    data["models"][MODEL] = {
        "repo": "Qwen/Qwen3-0.6B", "revision": revision,
        "architecture": "Qwen3ForCausalLM", "gguf_architecture": "qwen3",
        "hidden": config["hidden_size"], "intermediate": config["intermediate_size"],
        "layers": layers, "projections": sorted({0, layers//3, 2*layers//3, layers-1}),
        "tokenizer": ["tokenizer.json", "tokenizer_config.json"],
    }
    catalog.write_text(json.dumps(data, indent=2) + "\n")
    print(json.dumps(data["models"][MODEL], indent=2))

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["configure", "setup", "build", "validate", "prepare", "calibrate", "benchmark", "quick", "smoke"])
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--context", type=int, default=512)
    p.add_argument("--results", type=Path)
    p.add_argument("--tokens", type=int, default=12, help="Decode steps for real-model smoke")
    a = p.parse_args()
    if a.results is None:
        a.results = ROOT / ("results/stage2-smoke" if a.command == "smoke" else "results/stage2")
    if a.command == "configure":
        configure()
        return
    if not (BACKEND / "configs/llm-models.json").is_file():
        p.error("Run configure first")
    if a.command == "setup":
        run("bash", "scripts/setup_toolchain.sh")
        return
    bin_dir = BACKEND / ".deps/toolchain/bin"
    python = bin_dir / "python"
    if not python.exists():
        p.error("Run setup first")
    os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ["PATH"]
    if a.command == "build":
        cc = bin_dir / "x86_64-conda-linux-gnu-cc"
        cxx = bin_dir / "x86_64-conda-linux-gnu-c++"
        if not cc.exists():
            cc = bin_dir / "x86_64-conda-linux-gnu-gcc"
        if not cxx.exists():
            cxx = bin_dir / "x86_64-conda-linux-gnu-g++"
        if not cc.exists() or not cxx.exists():
            p.error("Conda GCC/G++ missing; run setup")
        os.environ["CC"] = str(cc)
        os.environ["CXX"] = str(cxx)
        build = BACKEND / "build/llm"
        cache = build / "CMakeCache.txt"
        if cache.exists() and f"CMAKE_CXX_COMPILER:FILEPATH={cxx}" not in cache.read_text():
            shutil.rmtree(build)
        run(python, "tools/llm_assets.py", "build", "--jobs", a.jobs, "--llvm-bin", bin_dir)
    else:
        if not (BACKEND / "build/llm/bin/nm-llm").is_file():
            p.error("Native executable missing; run build successfully first")
        if a.command == "smoke":
            run(python, ROOT / "tools/stage2_smoke.py", "--backend", BACKEND,
                "--model", MODEL, "--threads", a.threads, "--context", a.context,
                "--tokens", a.tokens, "--results", a.results.resolve())
        else:
            run(python, "tools/multi_precision.py", a.command, "--model", MODEL,
                "--threads", a.threads, "--context", a.context, "--results", a.results.resolve())

if __name__ == "__main__":
    main()
