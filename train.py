"""Pretraining entry point.

python train.py --config configs/tiny.yaml
python train.py --config configs/small.yaml train.max_steps=2000 data.dir=data/tinystories
python train.py --config configs/small.yaml --resume auto     # continue from the latest ckpt
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import math
import os
import random
import shutil
import time

import numpy as np
import torch

from common import (
    gpu_peak_flops,
    latest_checkpoint,
    list_checkpoints,
    load_config,
    pick_device,
    pick_dtype,
    seed_everything,
)
from data.loader import BatchSampler, get_batch, load_meta
from model import GPT, GPTConfig
from tokenizer import BPETokenizer

TRAIN_DEFAULTS = {
    "out_dir": "runs/default",
    "batch_size": 32,
    "grad_accum": 32,
    "max_steps": 600,
    "lr": 6e-4,
    "min_lr": None,  # default: 10% of lr
    "warmup_frac": 0.02,
    "warmup_min": 200,
    "weight_decay": 0.1,
    "betas": [0.9, 0.95],
    "eps": 1e-8,
    "grad_clip": 1.0,
    "dtype": "auto",
    "compile": False,
    "eval_interval": 250,
    "eval_iters": 50,
    "num_samples": 3,
    "sample_tokens": 128,
    "ckpt_interval": 1000,
    "keep_last": 3,
    "seed": 1337,
    "early_stop_patience": 5,
    "log_interval": 10,
    "tensorboard": False,
    "wandb": False,
    "wandb_project": "tinygpt",
    "device": "auto",
    "peak_flops": None,
}

CSV_FIELDS = [
    "step",
    "tokens",
    "train_loss",
    "val_loss",
    "lr",
    "grad_norm",
    "tok_per_s",
    "mem_mb",
    "mfu",
    "elapsed_s",
]


class Trainer:
    def __init__(
        self,
        cfg: dict,
        model: GPT | None = None,
        extra_ckpt: dict | None = None,
        resume: str | None = None,
        verbose: bool = True,
    ) -> None:
        self.cfg = cfg
        self.tc = {**TRAIN_DEFAULTS, **cfg.get("train", {})}
        self.verbose = verbose
        tc = self.tc
        self.extra_ckpt = extra_ckpt or {}
        self.data_dir = cfg["data"]["dir"]
        self.meta = load_meta(self.data_dir)
        self.out_dir = tc["out_dir"]
        os.makedirs(self.out_dir, exist_ok=True)

        self.device = pick_device(tc["device"])
        self.dtype = pick_dtype(tc["dtype"], self.device)
        self.device_type = self.device.split(":")[0]
        seed_everything(tc["seed"])

        if model is None:
            mcfg = dict(cfg["model"])
            mcfg.setdefault("vocab_size", self.meta["vocab_size"])
            model = GPT(GPTConfig.from_dict(mcfg))
        if model.cfg.vocab_size < self.meta["vocab_size"]:
            raise ValueError(
                f"model vocab {model.cfg.vocab_size} < dataset vocab {self.meta['vocab_size']}"
            )
        self.raw_model = model.to(self.device)
        self.model = torch.compile(self.raw_model) if tc["compile"] else self.raw_model

        groups = self.raw_model.optim_groups(tc["weight_decay"])
        self.params = [p for g in groups for p in g["params"]]
        fused = self.device_type == "cuda"
        self.optimizer = torch.optim.AdamW(
            groups, lr=tc["lr"], betas=tuple(tc["betas"]), eps=tc["eps"], fused=fused
        )
        self.scaler = torch.amp.GradScaler(
            "cuda", enabled=(self.dtype == torch.float16 and self.device_type == "cuda")
        )
        self.sampler = BatchSampler(
            self.data_dir, tc["batch_size"], model.cfg.block_size, self.device, tc["seed"]
        )

        self.max_steps = int(tc["max_steps"])
        self.warmup = int(max(tc["warmup_frac"] * self.max_steps, tc["warmup_min"]))
        self.min_lr = tc["min_lr"] if tc["min_lr"] is not None else 0.1 * tc["lr"]
        self.tokens_per_step = tc["batch_size"] * tc["grad_accum"] * model.cfg.block_size
        self.peak_flops = gpu_peak_flops(self.device, tc["peak_flops"])

        self.step = 0
        self.tokens_seen = 0
        self.best_val = float("inf")
        self.prev_val: float | None = None
        self.bad_evals = 0
        self.last_loss = float("nan")

        tok_src = os.path.join(self.data_dir, "tokenizer.json")
        if os.path.exists(tok_src):
            tok_dst = os.path.join(self.out_dir, "tokenizer.json")
            if os.path.abspath(tok_src) != os.path.abspath(tok_dst):
                shutil.copyfile(tok_src, tok_dst)
            self.tokenizer = BPETokenizer.load(tok_src)
        else:
            self.tokenizer = None

        if resume:
            path = latest_checkpoint(self.out_dir) if resume == "auto" else resume
            if path:
                self.load(path)
            elif verbose:
                print("no checkpoint to resume from; starting fresh")

        self._csv = None
        self._tb = None
        self._wandb = None

    # ------------------------------------------------------------- schedule
    def get_lr(self, step: int) -> float:
        lr = self.tc["lr"]
        if step < self.warmup:
            return lr * (step + 1) / self.warmup
        if step >= self.max_steps:
            return self.min_lr
        progress = (step - self.warmup) / max(1, self.max_steps - self.warmup)
        return self.min_lr + 0.5 * (1.0 + math.cos(math.pi * progress)) * (lr - self.min_lr)

    def autocast(self):
        if self.dtype == torch.float32:
            return contextlib.nullcontext()
        return torch.autocast(device_type=self.device_type, dtype=self.dtype)

    # ----------------------------------------------------------------- step
    def train_step(self) -> dict:
        tc = self.tc
        lr = self.get_lr(self.step)
        for g in self.optimizer.param_groups:
            g["lr"] = lr
        self.model.train()
        t0 = time.perf_counter()
        total = 0.0
        for _ in range(tc["grad_accum"]):
            x, y = self.sampler.get_batch("train")
            with self.autocast():
                _, loss = self.model(x, y)
            loss = loss / tc["grad_accum"]  # average over micro-steps
            self.scaler.scale(loss).backward()
            total += loss.item()
        self.scaler.unscale_(self.optimizer)
        max_norm = tc["grad_clip"] if tc["grad_clip"] else float("inf")
        grad_norm = torch.nn.utils.clip_grad_norm_(self.params, max_norm).item()
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.optimizer.zero_grad(set_to_none=True)
        if self.device_type == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0

        self.step += 1
        self.tokens_seen += self.tokens_per_step
        self.last_loss = total
        tps = self.tokens_per_step / dt
        mfu = self.raw_model.flops_per_token() * tps / self.peak_flops if self.peak_flops else None
        mem = torch.cuda.memory_allocated() / 2**20 if self.device_type == "cuda" else None
        return {
            "step": self.step,
            "tokens": self.tokens_seen,
            "train_loss": total,
            "lr": lr,
            "grad_norm": grad_norm,
            "tok_per_s": tps,
            "mem_mb": mem,
            "mfu": mfu,
        }

    @torch.no_grad()
    def evaluate(self, iters: int | None = None) -> dict:
        """Mean loss over a fixed set of random windows (same windows every eval)."""
        iters = iters or self.tc["eval_iters"]
        self.model.eval()
        gen = torch.Generator().manual_seed(self.tc["seed"] + 1)
        out = {}
        for split in ("train", "val"):
            losses = []
            for _ in range(iters):
                x, y = get_batch(
                    split,
                    self.tc["batch_size"],
                    self.raw_model.cfg.block_size,
                    self.device,
                    self.data_dir,
                    gen,
                )
                with self.autocast():
                    _, loss = self.model(x, y)
                losses.append(loss.item())
            out[split] = float(np.mean(losses))
        return out

    @torch.no_grad()
    def write_samples(self) -> list[str]:
        if self.tokenizer is None or not self.tc["num_samples"]:
            return []
        self.raw_model.eval()
        gen = torch.Generator(device=self.device).manual_seed(self.tc["seed"] + 2)
        texts = []
        for _ in range(self.tc["num_samples"]):
            idx = torch.tensor([[self.tokenizer.eot_id]], device=self.device)
            out = self.raw_model.generate(
                idx,
                self.tc["sample_tokens"],
                temperature=0.8,
                top_k=50,
                eos_id=self.tokenizer.eot_id,
                generator=gen,
            )
            texts.append(self.tokenizer.decode(out[0, 1:].tolist()))
        with open(os.path.join(self.out_dir, "samples.txt"), "a", encoding="utf-8") as f:
            f.write(f"===== step {self.step} =====\n")
            for t in texts:
                f.write(t.strip() + "\n-----\n")
        return texts

    # ---------------------------------------------------------- checkpoints
    def state_dict(self) -> dict:
        rng = {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        }
        return {
            "model": self.raw_model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scaler": self.scaler.state_dict(),
            "config": self.raw_model.cfg.to_dict(),
            "train_config": self.tc,
            "step": self.step,
            "tokens_seen": self.tokens_seen,
            "best_val_loss": self.best_val,
            "prev_val_loss": self.prev_val,
            "bad_evals": self.bad_evals,
            "rng": rng,
            "sampler": self.sampler.state_dict(),
            "tokenizer_hash": self.meta.get("tokenizer_hash"),
            "dataset_hash": self.meta.get("dataset_hash"),
            **self.extra_ckpt,
        }

    def save(self, path: str) -> None:
        tmp = path + ".tmp"
        torch.save(self.state_dict(), tmp)
        os.replace(tmp, path)

    def save_periodic(self) -> None:
        self.save(os.path.join(self.out_dir, f"ckpt_{self.step:07d}.pt"))
        for old in list_checkpoints(self.out_dir)[: -self.tc["keep_last"]]:
            os.remove(old)

    def load(self, path: str) -> None:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        if ckpt.get("tokenizer_hash") != self.meta.get("tokenizer_hash"):
            raise ValueError("checkpoint was trained with a different tokenizer")
        self.raw_model.load_state_dict(ckpt["model"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.scaler.load_state_dict(ckpt["scaler"])
        self.step = ckpt["step"]
        self.tokens_seen = ckpt["tokens_seen"]
        self.best_val = ckpt["best_val_loss"]
        self.prev_val = ckpt["prev_val_loss"]
        self.bad_evals = ckpt["bad_evals"]
        self.sampler.load_state_dict(ckpt["sampler"])
        rng = ckpt["rng"]
        random.setstate(rng["python"])
        np.random.set_state(rng["numpy"])
        torch.set_rng_state(rng["torch"])
        if rng.get("cuda") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(rng["cuda"])
        if self.verbose:
            print(f"resumed from {path} at step {self.step}")

    # -------------------------------------------------------------- logging
    def _open_logs(self) -> None:
        path = os.path.join(self.out_dir, "metrics.csv")
        new = not os.path.exists(path) or self.step == 0
        self._csv_file = open(path, "w" if new else "a", newline="", encoding="utf-8")
        self._csv = csv.DictWriter(self._csv_file, fieldnames=CSV_FIELDS)
        if new:
            self._csv.writeheader()
        if self.tc["tensorboard"]:
            from torch.utils.tensorboard import SummaryWriter

            self._tb = SummaryWriter(os.path.join(self.out_dir, "tb"))
        if self.tc["wandb"]:
            import wandb

            self._wandb = wandb.init(
                project=self.tc["wandb_project"],
                name=os.path.basename(self.out_dir.rstrip("/\\")),
                config=self.cfg,
                resume="allow",
            )

    def log(self, row: dict) -> None:
        row = {k: row.get(k) for k in CSV_FIELDS}
        row["elapsed_s"] = round(time.time() - self._t_start, 1)
        self._csv.writerow({k: ("" if v is None else v) for k, v in row.items()})
        self._csv_file.flush()
        for k, v in row.items():
            if v is None or k == "step":
                continue
            if self._tb:
                self._tb.add_scalar(k, v, row["step"])
        if self._wandb:
            self._wandb.log({k: v for k, v in row.items() if v is not None}, step=row["step"])

    # ----------------------------------------------------------------- loop
    def run(self) -> dict:
        tc = self.tc
        self._t_start = time.time()
        self._open_logs()
        if self.verbose:
            n = self.raw_model.num_params()
            nt = self.raw_model.num_params(trainable_only=True)
            print(
                f"device={self.device} dtype={self.dtype} params={n / 1e6:.2f}M "
                f"trainable={nt / 1e6:.3f}M tokens/step={self.tokens_per_step:,} "
                f"steps={self.max_steps} warmup={self.warmup}"
            )
            if self.step == 0:
                print(f"expected step-0 loss ln(V) = {math.log(self.raw_model.cfg.vocab_size):.3f}")
        stopped_early = False
        try:
            while True:
                at_end = self.step >= self.max_steps
                if self.step % tc["eval_interval"] == 0 or at_end:
                    stopped_early = self._eval_and_maybe_stop()
                    if stopped_early:
                        break
                if at_end:
                    break
                m = self.train_step()
                if self.step % tc["log_interval"] == 0 or self.step == 1:
                    self.log(m)
                    if self.verbose:
                        extra = f" mfu {m['mfu'] * 100:.1f}%" if m["mfu"] else ""
                        print(
                            f"step {self.step:>6} | loss {m['train_loss']:.4f} | lr {m['lr']:.2e}"
                            f" | gnorm {m['grad_norm']:.2f} | {m['tok_per_s']:,.0f} tok/s{extra}"
                        )
                if not math.isfinite(m["train_loss"]):
                    raise FloatingPointError(f"loss is {m['train_loss']} at step {self.step}")
                if self.step % tc["ckpt_interval"] == 0:
                    self.save_periodic()
            self.save_periodic()
        finally:
            if self._csv:
                self._csv_file.close()
            if self._tb:
                self._tb.close()
            if self._wandb:
                self._wandb.finish()
        return {
            "step": self.step,
            "best_val_loss": self.best_val,
            "last_train_loss": self.last_loss,
            "stopped_early": stopped_early,
        }

    def _eval_and_maybe_stop(self) -> bool:
        losses = self.evaluate()
        self.log(
            {
                "step": self.step,
                "tokens": self.tokens_seen,
                "val_loss": losses["val"],
                "train_loss": losses["train"],
            }
        )
        if self.verbose:
            print(f"eval step {self.step}: train {losses['train']:.4f} val {losses['val']:.4f}")
        samples = self.write_samples()
        if self.verbose and samples:
            print("sample:", samples[0][:200].replace("\n", " "))
        if losses["val"] < self.best_val:
            self.best_val = losses["val"]
            self.save(os.path.join(self.out_dir, "best.pt"))
        if self.prev_val is not None and losses["val"] > self.prev_val:
            self.bad_evals += 1
        else:
            self.bad_evals = 0
        self.prev_val = losses["val"]
        if self.bad_evals >= self.tc["early_stop_patience"]:
            if self.verbose:
                print(f"early stop: val loss rose {self.bad_evals} evals in a row")
            return True
        return False


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--resume", help='"auto" (latest in out_dir) or a checkpoint path')
    ap.add_argument("overrides", nargs="*", help="dotted overrides, e.g. train.max_steps=100")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    result = Trainer(cfg, resume=args.resume).run()
    print(result)


if __name__ == "__main__":
    main()
