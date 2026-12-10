"""Throughput and memory benchmarks.

# generation tokens/s with and without KV-cache (batch 1, 64-token prompt)
python -m eval.benchmark generate --ckpt runs/small/best.pt
python -m eval.benchmark generate --config configs/small.yaml        # random weights are fine
# training tokens/s and peak memory, averaged over steps 100-600
python -m eval.benchmark train --config configs/ablation_sdpa.yaml
# manual vs fused attention at several sequence lengths
python -m eval.benchmark attn --config configs/small.yaml
"""

from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402

from common import load_config, load_model, pick_device, pick_dtype  # noqa: E402
from eval.util import write_result  # noqa: E402
from model import GPT, GPTConfig  # noqa: E402


def _sync(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize()


def _peak_mb(device: str) -> float | None:
    return torch.cuda.max_memory_allocated() / 2**20 if device.startswith("cuda") else None


def _reset_peak(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()


def _model_from_args(args, device):
    if args.ckpt:
        model, _, _ = load_model(args.ckpt, device)
        return model
    cfg = load_config(args.config, args.overrides)
    mcfg = dict(cfg["model"])
    mcfg.setdefault("vocab_size", 8192)
    return GPT(GPTConfig.from_dict(mcfg)).to(device).eval()


@torch.no_grad()
def bench_generate(model, device, lengths, prompt_len=64, repeats=1) -> list[dict]:
    V = model.cfg.vocab_size
    g = torch.Generator().manual_seed(0)
    prompt = torch.randint(V, (1, prompt_len), generator=g).to(device)
    rows = []
    model.generate(prompt, 8, temperature=0)  # warm-up
    for n in lengths:
        row = {"new_tokens": n}
        for use_cache in (False, True):
            times = []
            for _ in range(repeats):
                _sync(device)
                t0 = time.perf_counter()
                model.generate(prompt, n, temperature=0, use_cache=use_cache)
                _sync(device)
                times.append(time.perf_counter() - t0)
            row["cached_tok_s" if use_cache else "uncached_tok_s"] = n / min(times)
        row["speedup"] = row["cached_tok_s"] / row["uncached_tok_s"]
        print(
            f"{n:>5} new tokens: uncached {row['uncached_tok_s']:8.1f} tok/s | "
            f"cached {row['cached_tok_s']:8.1f} tok/s | {row['speedup']:.2f}x"
        )
        rows.append(row)
    return rows


def bench_train(model, device, dtype, batch_size, warmup_steps, measure_steps) -> dict:
    model.train()
    V, T = model.cfg.vocab_size, model.cfg.block_size
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=device.startswith("cuda"))
    scaler = torch.amp.GradScaler(
        "cuda", enabled=dtype == torch.float16 and device.startswith("cuda")
    )
    x = torch.randint(V, (batch_size, T), device=device)
    y = torch.randint(V, (batch_size, T), device=device)
    dev_type = device.split(":")[0]
    _reset_peak(device)
    t0 = None
    for step in range(warmup_steps + measure_steps):
        if step == warmup_steps:
            _sync(device)
            t0 = time.perf_counter()
        with torch.autocast(dev_type, dtype=dtype, enabled=dtype != torch.float32):
            _, loss = model(x, y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
    _sync(device)
    dt = time.perf_counter() - t0
    return {
        "block_size": T,
        "batch_size": batch_size,
        "tok_per_s": batch_size * T * measure_steps / dt,
        "peak_mem_mb": _peak_mb(device),
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("mode", choices=["generate", "train", "attn"])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--ckpt")
    src.add_argument("--config")
    ap.add_argument("--lengths", default="128,512,1024")
    ap.add_argument("--block-sizes", default="512,1024,2048")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--warmup-steps", type=int, default=100)
    ap.add_argument("--measure-steps", type=int, default=500)
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args(argv)
    device = pick_device(args.device)
    dtype = pick_dtype(args.dtype, device)
    source = args.ckpt or args.config
    res = {"mode": args.mode, "source": source, "device": device, "dtype": str(dtype)}
    if device.startswith("cuda"):
        res["gpu"] = torch.cuda.get_device_name()

    if args.mode == "generate":
        model = _model_from_args(args, device)
        lengths = [int(n) for n in args.lengths.split(",")]
        res["prompt_tokens"] = 64
        res["rows"] = bench_generate(model, device, lengths)
    elif args.mode == "train":
        model = _model_from_args(args, device)
        res.update(
            bench_train(
                model, device, dtype, args.batch_size, args.warmup_steps, args.measure_steps
            )
        )
        print(res)
    else:  # attn: manual vs SDPA at several sequence lengths
        if not args.config:
            raise SystemExit("attn mode needs --config")
        rows = []
        for T in (int(b) for b in args.block_sizes.split(",")):
            for impl in ("manual", "sdpa"):
                cfg = load_config(args.config, args.overrides)
                mcfg = {**cfg["model"], "block_size": T, "attn_impl": impl}
                mcfg.setdefault("vocab_size", 8192)
                model = GPT(GPTConfig.from_dict(mcfg)).to(device)
                try:
                    r = bench_train(
                        model, device, dtype, args.batch_size, args.warmup_steps, args.measure_steps
                    )
                except torch.OutOfMemoryError:
                    r = {"block_size": T, "tok_per_s": None, "peak_mem_mb": "OOM"}
                r["attn_impl"] = impl
                print(r)
                rows.append(r)
                del model
                if device.startswith("cuda"):
                    torch.cuda.empty_cache()
        res["rows"] = rows
    write_result(res, args.out, f"benchmark_{args.mode}", source)


if __name__ == "__main__":
    main()
