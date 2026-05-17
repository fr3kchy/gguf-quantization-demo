#!/usr/bin/env python3
"""
quantize.py — Download a base HuggingFace model and produce a sweep of GGUF quants.

Pipeline:
  1. snapshot_download() the HF model
  2. llama.cpp convert_hf_to_gguf.py  → fp16.gguf
  3. llama-quantize fp16.gguf model-{TYPE}.gguf  for each TYPE in QUANTS

Requires:
  - llama.cpp built locally (set LLAMA_CPP_DIR env var or pass --llama-cpp-dir)
  - convert_hf_to_gguf.py in the llama.cpp repo root
  - llama-quantize binary in $LLAMA_CPP_DIR/build/bin/
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

# Order matters: FP16 first (it's the source for all subsequent quants).
QUANTS = ["Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "Q3_K_M", "Q2_K"]


def run(cmd: list[str], cwd: Path | None = None) -> None:
    print(f"\n$ {' '.join(str(c) for c in cmd)}", flush=True)
    rc = subprocess.call(cmd, cwd=cwd)
    if rc != 0:
        sys.exit(f"command failed (rc={rc})")


def snapshot(model_id: str, dest: Path) -> Path:
    from huggingface_hub import snapshot_download
    print(f"Downloading {model_id} → {dest}")
    path = snapshot_download(
        repo_id=model_id,
        local_dir=str(dest),
        local_dir_use_symlinks=False,
        token=os.environ.get("HF_TOKEN"),
    )
    return Path(path)


def convert_to_fp16(llama_dir: Path, hf_dir: Path, out: Path) -> None:
    convert = llama_dir / "convert_hf_to_gguf.py"
    if not convert.exists():
        sys.exit(f"convert_hf_to_gguf.py not found in {llama_dir}")
    run([sys.executable, str(convert), str(hf_dir), "--outfile", str(out), "--outtype", "f16"])


def quantize(llama_dir: Path, src_fp16: Path, out: Path, qtype: str) -> None:
    binary = llama_dir / "build" / "bin" / "llama-quantize"
    if not binary.exists():
        binary = shutil.which("llama-quantize")
        if binary is None:
            sys.exit("llama-quantize binary not found")
        binary = Path(binary)
    run([str(binary), str(src_fp16), str(out), qtype])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct",
                    help="HF model id (default: Qwen/Qwen2.5-7B-Instruct)")
    ap.add_argument("--out", default="./gguf", help="Output directory for .gguf files")
    ap.add_argument("--hf-cache", default="./hf_cache", help="Local HF snapshot directory")
    ap.add_argument("--llama-cpp-dir", default=os.environ.get("LLAMA_CPP_DIR", ""),
                    help="Path to llama.cpp checkout (also honors $LLAMA_CPP_DIR)")
    ap.add_argument("--quants", nargs="+", default=QUANTS,
                    help=f"Quant types to produce (default: {' '.join(QUANTS)})")
    ap.add_argument("--keep-fp16", action="store_true",
                    help="Keep the fp16 source after quantization (default: keep)")
    args = ap.parse_args()

    if not args.llama_cpp_dir:
        sys.exit("Set --llama-cpp-dir or $LLAMA_CPP_DIR")
    llama_dir = Path(args.llama_cpp_dir).expanduser().resolve()

    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    hf_dir = Path(args.hf_cache).resolve()
    hf_dir.mkdir(parents=True, exist_ok=True)

    # 1. download
    snapshot(args.model, hf_dir)

    # 2. convert to fp16
    safe_name = args.model.split("/")[-1].lower()
    fp16_path = out_dir / f"{safe_name}-f16.gguf"
    if not fp16_path.exists():
        convert_to_fp16(llama_dir, hf_dir, fp16_path)
    else:
        print(f"[skip] fp16 already exists at {fp16_path}")

    # 3. quantize each target
    for qtype in args.quants:
        out_path = out_dir / f"{safe_name}-{qtype}.gguf"
        if out_path.exists():
            print(f"[skip] {out_path.name} already exists")
            continue
        quantize(llama_dir, fp16_path, out_path, qtype)

    print("\nDone. Produced:")
    for p in sorted(out_dir.glob("*.gguf")):
        gb = p.stat().st_size / (1024 ** 3)
        print(f"  {p.name:40s}  {gb:6.2f} GB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
