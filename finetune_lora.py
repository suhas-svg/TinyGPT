"""LoRA (or full) fine-tuning of a pretrained checkpoint on a domain corpus.

    python finetune_lora.py --config configs/lora_domain.yaml --base runs/small/best.pt
    python finetune_lora.py --config configs/lora_domain.yaml --base runs/small/best.pt lora.r=16
    python finetune_lora.py --config configs/lora_domain.yaml --base runs/small/best.pt --full

The domain data must be tokenized with the base model's tokenizer:
    python -m data.prepare --dataset text --input corpus/ --out data/domain \
        --tokenizer data/tinystories/tokenizer.json
"""

from __future__ import annotations

import argparse
import json
import os

import torch

from common import load_config
from model import GPT, GPTConfig, apply_lora, lora_state_dict
from train import Trainer

LORA_DEFAULTS = {"r": 8, "alpha": 16, "dropout": 0.05, "targets": ["attn.qkv", "attn.proj"]}


def build_model(base_ckpt: dict, lora: dict | None) -> tuple[GPT, list[str]]:
    model = GPT(GPTConfig.from_dict(base_ckpt["config"]))
    if base_ckpt.get("lora"):
        raise ValueError("base checkpoint is itself a LoRA run; merge it first")
    model.load_state_dict(base_ckpt["model"])
    if lora is None:
        return model, []
    wrapped = apply_lora(
        model,
        targets=tuple(lora["targets"]),
        r=lora["r"],
        alpha=lora["alpha"],
        dropout=lora["dropout"],
    )
    return model, wrapped


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--base", required=True, help="pretrained checkpoint (e.g. runs/small/best.pt)")
    ap.add_argument("--full", action="store_true", help="full fine-tuning baseline instead of LoRA")
    ap.add_argument("--resume", help='"auto" or a checkpoint path')
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args(argv)

    cfg = load_config(args.config, args.overrides)
    lora = None if args.full else {**LORA_DEFAULTS, **cfg.get("lora", {})}
    if lora:
        lora["targets"] = list(lora["targets"])
    base = torch.load(args.base, map_location="cpu", weights_only=False)

    from data.loader import load_meta

    meta = load_meta(cfg["data"]["dir"])
    if base.get("tokenizer_hash") != meta.get("tokenizer_hash"):
        raise SystemExit(
            "domain data was tokenized with a different tokenizer than the base model; "
            "re-run data.prepare with --tokenizer <base tokenizer.json>"
        )

    model, wrapped = build_model(base, lora)
    total = model.num_params()
    trainable = model.num_params(trainable_only=True)
    print(f"trainable params: {trainable:,} / {total:,} ({100 * trainable / total:.2f}%)")
    if wrapped:
        print(f"LoRA on {len(wrapped)} layers: {wrapped[:4]}{' ...' if len(wrapped) > 4 else ''}")

    extra = {"base_checkpoint": os.path.abspath(args.base)}
    if lora:
        extra["lora"] = {k: lora[k] for k in ("targets", "r", "alpha", "dropout")}
    trainer = Trainer(cfg, model=model, extra_ckpt=extra, resume=args.resume)
    result = trainer.run()

    out_dir = trainer.out_dir
    summary = {
        "mode": "full" if args.full else "lora",
        "lora": extra.get("lora"),
        "trainable_params": trainable,
        "total_params": total,
        "trainable_pct": 100 * trainable / total,
        **result,
    }
    if lora:
        # Adapter alone: a few hundred KB instead of a full checkpoint.
        best = torch.load(os.path.join(out_dir, "best.pt"), map_location="cpu", weights_only=False)
        model.load_state_dict(best["model"])
        adapter_path = os.path.join(out_dir, "adapter.pt")
        torch.save(
            {
                "lora": extra["lora"],
                "state": lora_state_dict(model),
                "tokenizer_hash": meta.get("tokenizer_hash"),
                "base_checkpoint": extra["base_checkpoint"],
                "best_val_loss": best["best_val_loss"],
            },
            adapter_path,
        )
        summary["adapter_bytes"] = os.path.getsize(adapter_path)
        print(f"adapter saved to {adapter_path} ({summary['adapter_bytes'] / 1024:.0f} KB)")
    with open(os.path.join(out_dir, "finetune_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
