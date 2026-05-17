#!/usr/bin/env python3
"""
plot.py — Render a size / quality / speed chart from bench.py output.

X axis = file size (GB)
Y axis = quality (1 / perplexity, normalized to FP16 = 1.0)
Bubble size = tokens/sec
Annotation = quant label
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


QUANT_ORDER = ["F16", "Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "Q3_K_M", "Q2_K"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results.json")
    ap.add_argument("--out", default="results.png")
    ap.add_argument("--title", default="GGUF quantization sweep — size vs quality vs speed")
    args = ap.parse_args()

    data = json.loads(Path(args.results).read_text())
    data = [r for r in data if r.get("perplexity") and r.get("size_gb")]
    if not data:
        raise SystemExit("no usable records in results.json")

    # normalize quality so FP16 (or best ppl) = 1.0
    best_ppl = min(r["perplexity"] for r in data)
    for r in data:
        r["quality"] = best_ppl / r["perplexity"]

    # sort by canonical quant order for stable colors
    order = {q: i for i, q in enumerate(QUANT_ORDER)}
    data.sort(key=lambda r: order.get(r["quant"], 99))

    xs = [r["size_gb"] for r in data]
    ys = [r["quality"] for r in data]
    speeds = [r.get("tokens_per_sec") or 1.0 for r in data]
    labels = [r["quant"] for r in data]

    fig, ax = plt.subplots(figsize=(10, 6.5))
    # scale bubble area by speed
    sizes = [max(50, s * 40) for s in speeds]
    sc = ax.scatter(xs, ys, s=sizes, c=range(len(xs)), cmap="viridis",
                    alpha=0.75, edgecolors="black", linewidths=0.6)

    for x, y, label, speed in zip(xs, ys, labels, speeds):
        ax.annotate(f"{label}\n{speed:.0f} tok/s",
                    (x, y), textcoords="offset points", xytext=(10, 6),
                    fontsize=9)

    ax.set_xlabel("File size (GB) — lower is better")
    ax.set_ylabel("Relative quality (1 / perplexity, normalized to best)")
    ax.set_title(args.title)
    ax.grid(True, alpha=0.3)

    # connect pareto frontier
    ax.plot(xs, ys, color="gray", alpha=0.4, linestyle="--", linewidth=1)

    fig.tight_layout()
    fig.savefig(args.out, dpi=140)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
