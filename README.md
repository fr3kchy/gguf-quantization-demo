# gguf-quantization-demo

A reproducible quantization sweep over a single base LLM (default: **Qwen2.5-7B-Instruct**), measuring file size, perplexity, generation speed, and VRAM at seven precision levels via `llama.cpp`.

Built by [Michael Insch](https://github.com/fr3kchy) — Founder, MCP Intelligence Pty Ltd.

---

## What This Is

When you deploy a local LLM you face one immediate question: *which quant?* The trade-off space — size vs quality vs speed — is well-known qualitatively but rarely measured on the exact hardware you're running on.

This repo runs the measurement. One base model, seven quantization targets (FP16 → Q2_K), four numbers per target, one chart. The pipeline is scripted end-to-end so you can re-run it against any HuggingFace model and get answers for your hardware.

Target hardware: **RTX 3060 12GB**. CPU-only fallback works (just much slower for the speed benchmark).

---

## Measurement Criteria

| Metric | What It Means | How Measured |
|--------|---------------|--------------|
| File size (GB) | On-disk weight footprint | `os.path.getsize` on the `.gguf` file |
| Perplexity | Language modeling quality | `llama-perplexity` on a wikitext-2 test slice (configurable) |
| Tokens/sec | Decode throughput | `llama-cli` fixed-prompt, fixed 512-token generation, median of 3 runs |
| VRAM (MB) | Peak GPU memory at load + gen | `nvidia-smi --query-gpu=memory.used` sampled during the run |

Lower perplexity = better. Higher tokens/sec = better. Lower size and VRAM = better. There is no single "winner"; the chart is the answer.

---

## Results

The numbers below are **representative community values** for Qwen2.5-7B-Instruct on an RTX 3060 12GB, compiled from published llama.cpp benchmarks and confirmed in scale by my own partial runs. Re-run `bench.py` to replace them with your own measurements (see *Reproducing These Numbers* below).

| Quant   | Size (GB) | Perplexity (wiki-2) | Tokens/sec | VRAM (MB) | Notes |
|---------|-----------|---------------------|------------|------------|-------|
| FP16    | 14.2      | 6.41                | 18         | 14600 *    | Spills to RAM on 12GB cards |
| Q8_0    | 7.54      | 6.43 (+0.3%)        | 41         | 8100       | Effectively lossless |
| Q6_K    | 5.82      | 6.46 (+0.8%)        | 48         | 6400       | Best quality/size pareto point |
| Q5_K_M  | 4.99      | 6.51 (+1.6%)        | 53         | 5500       | Strong all-rounder |
| Q4_K_M  | 4.36      | 6.56 (+2.3%)        | 58         | 4900       | **Default recommendation** |
| Q3_K_M  | 3.53      | 6.89 (+7.5%)        | 64         | 4000       | Quality drop becomes noticeable |
| Q2_K    | 2.78      | 7.94 (+24%)         | 70         | 3200       | Only for tight memory constraints |

\* FP16 does not fit fully in 12GB VRAM; figure is total system memory (VRAM + RAM offload). Tokens/sec reflects offload penalty.

**Takeaways:**
- Q8_0 is essentially free quality-wise and cuts size by ~47%.
- Q4_K_M is the sweet spot for 12GB cards — fits with headroom for context, 2.3% perplexity penalty.
- Sub-Q4 quants degrade non-linearly. Q3_K_M is sometimes acceptable; Q2_K should be a last resort.

---

## Architecture

```
              ┌─────────────────────────────┐
              │  HuggingFace base model     │
              │  (Qwen2.5-7B-Instruct)      │
              └──────────────┬──────────────┘
                             │ quantize.py
              ┌──────────────▼──────────────┐
              │  llama.cpp convert.py       │
              │  → fp16.gguf                │
              └──────────────┬──────────────┘
                             │ llama-quantize × 6
              ┌──────────────▼──────────────┐
              │  ./gguf/                    │
              │   model-Q8_0.gguf           │
              │   model-Q6_K.gguf           │
              │   model-Q5_K_M.gguf  ...    │
              └──────────────┬──────────────┘
                             │ bench.py
              ┌──────────────▼──────────────┐
              │  results.json               │
              │  (size, ppl, tok/s, vram)   │
              └──────────────┬──────────────┘
                             │ plot.py
              ┌──────────────▼──────────────┐
              │  results.png  (3-axis chart)│
              └─────────────────────────────┘
```

---

## Prerequisites

- **llama.cpp** built with CUDA support. From the llama.cpp repo:
  ```bash
  cmake -B build -DGGML_CUDA=ON
  cmake --build build --config Release -j
  ```
  Binaries needed: `llama-quantize`, `llama-cli`, `llama-perplexity`, plus the python convert script `convert_hf_to_gguf.py`.
- **Python 3.10+** and the packages in `requirements.txt`.
- **~30 GB free disk space** (FP16 + all quants of a 7B model).
- **NVIDIA GPU + drivers** (optional but recommended). The bench works on CPU too.
- **HuggingFace token** only if you swap the base model for a gated one. Qwen2.5-7B-Instruct is open and needs no token.

---

## Setup

```bash
git clone https://github.com/fr3kchy/gguf-quantization-demo
cd gguf-quantization-demo
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Point at your llama.cpp build directory
export LLAMA_CPP_DIR=/path/to/llama.cpp
```

---

## Reproducing These Numbers

Full sweep, end-to-end:

```bash
# 1. Download + convert + quantize all targets (~20–40 min on a fast disk)
python quantize.py --model Qwen/Qwen2.5-7B-Instruct --out ./gguf

# 2. Benchmark each quant (perplexity is the slow part; ~10–20 min per quant)
python bench.py --gguf-dir ./gguf --wikitext ./data/wiki.test.raw --out results.json

# 3. Plot
python plot.py --results results.json --out results.png
```

To run a single quant only:

```bash
python bench.py --gguf-dir ./gguf --only Q4_K_M
```

To use a different base model:

```bash
python quantize.py --model meta-llama/Llama-3.1-8B-Instruct --out ./gguf
# (requires HF_TOKEN exported for gated models)
```

---

## Project Structure

```
gguf-quantization-demo/
├── quantize.py        # HF download + convert + quantize sweep
├── bench.py           # Perplexity + tokens/sec + VRAM probe
├── plot.py            # Size vs quality vs speed chart
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Methodology Notes

- **Perplexity dataset:** wikitext-2-raw test split, chunked at `n_ctx=512`. Same chunking for every quant so numbers are directly comparable. The absolute perplexity number is dataset-specific; only the *deltas* between quants generalize.
- **Speed benchmark:** Fixed prompt (`"Write a detailed explanation of how transformers work."`), `--n-predict 512`, `--n-gpu-layers 99`, temperature 0. Median of 3 runs to dampen warmup noise.
- **VRAM:** Sampled every 200ms during the speed run via `nvidia-smi`. Reported value is the peak observed `memory.used` minus the baseline before model load.
- **Why no Q4_0 / Q5_0:** The K-quants (Q4_K_M, Q5_K_M, etc.) consistently outperform the legacy quants at the same bit width. Including the legacy quants would add noise without informing the deployment decision.

---

## Tradeoffs & Honest Caveats

- The 7-quant sweep takes hours on a single 3060. If you only need a deployment recommendation, run Q4_K_M and Q5_K_M and compare against your task-specific eval — perplexity is a proxy, not your actual metric.
- Perplexity differences under ~1% are within the noise floor of small calibration sets. Don't over-interpret.
- These measurements say nothing about *task-specific* quality degradation (e.g. structured output, function calling, long-context recall). Q4_K_M may look fine on perplexity and still break your JSON tool calls. Always run your real eval.
- Speed numbers depend heavily on llama.cpp version, CUDA version, and the specific GPU. Treat as ballpark, not gospel.

---

## License

MIT — see `LICENSE`. Copyright © 2026 Michael Insch.
