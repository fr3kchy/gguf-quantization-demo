#!/usr/bin/env python3
"""
bench.py — Measure size, perplexity, tokens/sec, and peak VRAM for each .gguf in a directory.

Outputs: results.json with one record per quant.

Requires llama.cpp binaries:
  - llama-perplexity
  - llama-cli
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path


FIXED_PROMPT = "Write a detailed explanation of how transformer language models work."
N_PREDICT = 512
SPEED_RUNS = 3


def find_binary(name: str, llama_dir: Path) -> Path:
    candidates = [
        llama_dir / "build" / "bin" / name,
        llama_dir / name,
    ]
    for c in candidates:
        if c.exists():
            return c
    found = shutil.which(name)
    if found:
        return Path(found)
    sys.exit(f"binary not found: {name}")


def parse_quant_label(path: Path) -> str:
    # e.g. qwen2.5-7b-instruct-Q4_K_M.gguf  →  Q4_K_M
    m = re.search(r"-(F16|Q\d[\w_]*)\.gguf$", path.name, re.IGNORECASE)
    return m.group(1).upper() if m else path.stem


def measure_perplexity(perplexity_bin: Path, model: Path, wiki: Path, ngl: int) -> float | None:
    cmd = [
        str(perplexity_bin),
        "-m", str(model),
        "-f", str(wiki),
        "-c", "512",
        "-b", "512",
        "--n-gpu-layers", str(ngl),
    ]
    print(f"\n$ {' '.join(cmd)}", flush=True)
    p = subprocess.run(cmd, capture_output=True, text=True)
    out = p.stdout + "\n" + p.stderr
    # llama-perplexity prints lines like:  "[1]4.8732,[2]5.1233,..." and a final "Final estimate: PPL = 6.41 +/- 0.04"
    m = re.search(r"Final estimate:\s*PPL\s*=\s*([\d.]+)", out)
    if m:
        return float(m.group(1))
    # fallback: last comma-separated value on the last numeric line
    nums = re.findall(r"\[\d+\]([\d.]+)", out)
    return float(nums[-1]) if nums else None


def measure_speed(cli_bin: Path, model: Path, ngl: int) -> float | None:
    """Return median tokens/sec across SPEED_RUNS runs."""
    rates: list[float] = []
    for i in range(SPEED_RUNS):
        cmd = [
            str(cli_bin),
            "-m", str(model),
            "-p", FIXED_PROMPT,
            "-n", str(N_PREDICT),
            "--n-gpu-layers", str(ngl),
            "--temp", "0",
            "-no-cnv",
        ]
        print(f"\n[run {i+1}/{SPEED_RUNS}] $ {' '.join(cmd)}", flush=True)
        p = subprocess.run(cmd, capture_output=True, text=True)
        out = p.stdout + "\n" + p.stderr
        # llama-cli prints timing lines like:  "eval time = 8500.12 ms / 512 runs (16.60 ms per token, 60.24 tokens per second)"
        m = re.search(r"eval time =.*?([\d.]+)\s*tokens per second", out)
        if m:
            rates.append(float(m.group(1)))
    return statistics.median(rates) if rates else None


def nvidia_smi_used_mb() -> int | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
        )
        return int(out.strip().splitlines()[0])
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None


class VRAMProbe:
    def __init__(self, interval: float = 0.2):
        self.interval = interval
        self.peak = 0
        self.baseline = nvidia_smi_used_mb() or 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        def loop() -> None:
            while not self._stop.is_set():
                used = nvidia_smi_used_mb()
                if used is not None and used > self.peak:
                    self.peak = used
                time.sleep(self.interval)
        self._thread = threading.Thread(target=loop, daemon=True)
        self._thread.start()

    def stop(self) -> int:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)
        return max(0, self.peak - self.baseline)


def bench_one(model: Path, perplexity_bin: Path, cli_bin: Path, wiki: Path, ngl: int) -> dict:
    label = parse_quant_label(model)
    size_gb = model.stat().st_size / (1024 ** 3)
    print(f"\n=== {label} ({size_gb:.2f} GB) ===")

    probe = VRAMProbe()
    probe.start()
    try:
        tok_per_s = measure_speed(cli_bin, model, ngl)
    finally:
        vram_delta = probe.stop()

    ppl = measure_perplexity(perplexity_bin, model, wiki, ngl) if wiki.exists() else None

    return {
        "quant": label,
        "file": model.name,
        "size_gb": round(size_gb, 3),
        "perplexity": ppl,
        "tokens_per_sec": tok_per_s,
        "vram_mb": vram_delta if vram_delta > 0 else None,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf-dir", default="./gguf")
    ap.add_argument("--wikitext", default="./data/wiki.test.raw",
                    help="Path to wikitext-2 test slice (plain text)")
    ap.add_argument("--llama-cpp-dir", default=os.environ.get("LLAMA_CPP_DIR", ""))
    ap.add_argument("--ngl", type=int, default=99,
                    help="--n-gpu-layers to pass through (default 99 = all)")
    ap.add_argument("--only", help="Run only this quant label (e.g. Q4_K_M)")
    ap.add_argument("--out", default="results.json")
    args = ap.parse_args()

    if not args.llama_cpp_dir:
        sys.exit("Set --llama-cpp-dir or $LLAMA_CPP_DIR")
    llama_dir = Path(args.llama_cpp_dir).expanduser().resolve()
    perp_bin = find_binary("llama-perplexity", llama_dir)
    cli_bin = find_binary("llama-cli", llama_dir)

    gguf_dir = Path(args.gguf_dir).resolve()
    models = sorted(gguf_dir.glob("*.gguf"))
    if args.only:
        models = [m for m in models if parse_quant_label(m) == args.only.upper()]
    if not models:
        sys.exit(f"no .gguf files found in {gguf_dir}")

    wiki = Path(args.wikitext).resolve()
    if not wiki.exists():
        print(f"[warn] wikitext not found at {wiki}; skipping perplexity")

    results = []
    for m in models:
        try:
            results.append(bench_one(m, perp_bin, cli_bin, wiki, args.ngl))
        except Exception as e:  # noqa: BLE001
            print(f"[error] {m.name}: {e}")
            results.append({"quant": parse_quant_label(m), "file": m.name, "error": str(e)})

    Path(args.out).write_text(json.dumps(results, indent=2))
    print(f"\nWrote {args.out}")
    for r in results:
        print(f"  {r.get('quant'):8s}  size={r.get('size_gb')}GB  "
              f"ppl={r.get('perplexity')}  tok/s={r.get('tokens_per_sec')}  "
              f"vram={r.get('vram_mb')}MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
