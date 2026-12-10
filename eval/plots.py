"""Regenerate every chart and table in the README from runs/ and results/.

python -m eval.plots            # writes results/*.png and results/ablation.md
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _f(v):
    return float(v) if v not in ("", None) else None


def read_metrics(path: str) -> tuple[list, list]:
    train, val = [], []
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            tokens = _f(row["tokens"]) or 0.0
            if row["lr"]:
                train.append((tokens, _f(row["train_loss"])))
            elif row["val_loss"]:
                val.append((tokens, _f(row["val_loss"])))
    return train, val


def loss_curves(runs_dir: str, out_dir: str) -> str | None:
    paths = sorted(glob.glob(os.path.join(runs_dir, "*", "metrics.csv")))
    if not paths:
        return None
    plt = _plt()
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, p in enumerate(paths):
        name = os.path.basename(os.path.dirname(p))
        train, val = read_metrics(p)
        color = f"C{i % 10}"
        if train:
            ax.plot(
                [t / 1e6 for t, _ in train], [v for _, v in train], color=color, alpha=0.35, lw=1
            )
        if val:
            ax.plot(
                [t / 1e6 for t, _ in val],
                [v for _, v in val],
                color=color,
                lw=2,
                marker="o",
                ms=3,
                label=f"{name} (val)",
            )
    ax.set_xlabel("tokens seen (millions)")
    ax.set_ylabel("cross-entropy loss (nats)")
    ax.set_title("Training (thin) and validation (thick) loss")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    out = os.path.join(out_dir, "loss_curves.png")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def _load(pattern: str) -> dict[str, dict]:
    out = {}
    for p in sorted(glob.glob(pattern)):
        with open(p, encoding="utf-8") as f:
            out[os.path.splitext(os.path.basename(p))[0]] = json.load(f)
    return out


def ablation_table(results_dir: str) -> str | None:
    ppl = _load(os.path.join(results_dir, "perplexity_ablation_*.json"))
    if not ppl:
        return None
    bench = _load(os.path.join(results_dir, "benchmark_train_ablation_*.json"))
    lines = [
        "| Run | Val loss | Perplexity | Bits/byte | Train tok/s | Peak mem (MB) |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for key, r in ppl.items():
        name = key.replace("perplexity_ablation_", "")
        b = bench.get(f"benchmark_train_ablation_{name}", {})
        tps = f"{b['tok_per_s']:,.0f}" if b.get("tok_per_s") else "–"
        mem = f"{b['peak_mem_mb']:,.0f}" if isinstance(b.get("peak_mem_mb"), (int, float)) else "–"
        lines.append(
            f"| {name} | {r['val_loss']:.4f} | {r['perplexity']:.2f} | {r['bits_per_byte']:.4f} "
            f"| {tps} | {mem} |"
        )
    out = os.path.join(results_dir, "ablation.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return out


def kv_cache_chart(results_dir: str) -> str | None:
    runs = _load(os.path.join(results_dir, "benchmark_generate_*.json"))
    if not runs:
        return None
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for i, (name, r) in enumerate(runs.items()):
        n = [row["new_tokens"] for row in r["rows"]]
        label = name.replace("benchmark_generate_", "")
        ax.plot(
            n,
            [row["cached_tok_s"] for row in r["rows"]],
            marker="o",
            color=f"C{i}",
            label=f"{label}: KV-cache",
        )
        ax.plot(
            n,
            [row["uncached_tok_s"] for row in r["rows"]],
            marker="o",
            ls="--",
            color=f"C{i}",
            label=f"{label}: no cache",
        )
    ax.set_xlabel("new tokens generated")
    ax.set_ylabel("tokens / second (batch 1)")
    ax.set_title("Generation throughput with and without KV-cache")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    out = os.path.join(results_dir, "kv_cache.png")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def lora_chart(runs_dir: str, results_dir: str) -> str | None:
    lora, full = [], []
    for p in glob.glob(os.path.join(runs_dir, "*", "finetune_summary.json")):
        with open(p, encoding="utf-8") as f:
            s = json.load(f)
        if s["mode"] == "full":
            full.append(s["best_val_loss"])
        else:
            lora.append((s["lora"]["r"], s["best_val_loss"], len(s["lora"]["targets"]) > 2))
    if not lora:
        return None
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for mlp, label, color in (
        (False, "LoRA: attention", "C0"),
        (True, "LoRA: attention + MLP", "C1"),
    ):
        pts = sorted((r, v) for r, v, m in lora if m == mlp)
        if pts:
            ax.plot([r for r, _ in pts], [v for _, v in pts], marker="o", color=color, label=label)
    if full:
        ax.axhline(min(full), color="k", ls="--", label="full fine-tuning")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("LoRA rank r")
    ax.set_ylabel("domain validation loss (nats)")
    ax.set_title("Domain validation loss vs LoRA rank")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    out = os.path.join(results_dir, "lora_rank.png")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--results-dir", default="results")
    args = ap.parse_args(argv)
    os.makedirs(args.results_dir, exist_ok=True)
    for fn, a in (
        (loss_curves, (args.runs_dir, args.results_dir)),
        (ablation_table, (args.results_dir,)),
        (kv_cache_chart, (args.results_dir,)),
        (lora_chart, (args.runs_dir, args.results_dir)),
    ):
        out = fn(*a)
        print(f"{fn.__name__}: {out or 'no inputs yet, skipped'}")


if __name__ == "__main__":
    main()
