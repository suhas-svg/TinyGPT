"""Shared helpers: config loading, device/precision selection, checkpoint loading."""

from __future__ import annotations

import copy
import glob
import os
import random
import re
import sys

import numpy as np
import torch
import yaml

from model import GPT, GPTConfig, apply_lora, load_lora_state_dict
from tokenizer import BPETokenizer

# Generated text can contain any Unicode; Windows consoles default to cp1252.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure") and (_stream.encoding or "").lower() != "utf-8":
        _stream.reconfigure(encoding="utf-8", errors="replace")

# ------------------------------------------------------------------ configs


def _deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: str, overrides: list[str] | None = None) -> dict:
    """Load a YAML config. A top-level `base:` key names a parent file (relative path) whose
    values are inherited. Overrides use dotted keys: train.max_steps=100 model.n_layer=2."""
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    parent = cfg.pop("base", None)
    if parent:
        cfg = _deep_merge(load_config(os.path.join(os.path.dirname(path), parent)), cfg)
    for ov in overrides or []:
        key, _, raw = ov.partition("=")
        if not _:
            raise ValueError(f"override must look like a.b=value, got {ov!r}")
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        value = yaml.safe_load(raw)
        if isinstance(value, str):  # YAML 1.1 reads "2e-3" (no dot) as a string
            try:
                value = float(value)
            except ValueError:
                pass
        node[parts[-1]] = value
    return cfg


# --------------------------------------------------------------- runtime


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pick_device(requested: str | None = None) -> str:
    if requested and requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def pick_dtype(requested: str, device: str) -> torch.dtype:
    """bf16 where supported, fp16 (+ GradScaler) on older GPUs such as the T4, fp32 on CPU."""
    table = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}
    if requested != "auto":
        return table[requested]
    if device.startswith("cuda"):
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float32


# Dense fp16/bf16 tensor-core peaks, for MFU. Unknown GPUs report MFU as blank.
GPU_PEAK_FLOPS = {
    "A100": 312e12,
    "H100": 989e12,
    "L4": 121e12,
    "T4": 65e12,
    "V100": 125e12,
    "RTX 3060": 51e12,
    "RTX 3090": 71e12,
    "RTX 4090": 165e12,
    "GTX 1050": 1.9e12,  # no tensor cores; fp32 peak
}


def gpu_peak_flops(device: str, override: float | None = None) -> float | None:
    if override:
        return float(override)
    if not device.startswith("cuda"):
        return None
    name = torch.cuda.get_device_name()
    for key, flops in GPU_PEAK_FLOPS.items():
        if key in name:
            return flops
    return None


# ------------------------------------------------------------- checkpoints

_CKPT_RE = re.compile(r"ckpt_(\d+)\.pt$")


def list_checkpoints(out_dir: str) -> list[str]:
    paths = [p for p in glob.glob(os.path.join(out_dir, "ckpt_*.pt")) if _CKPT_RE.search(p)]
    return sorted(paths, key=lambda p: int(_CKPT_RE.search(p).group(1)))


def latest_checkpoint(out_dir: str) -> str | None:
    paths = list_checkpoints(out_dir)
    return paths[-1] if paths else None


def find_tokenizer(ckpt_path: str, tokenizer_path: str | None = None) -> BPETokenizer:
    candidates = [tokenizer_path] if tokenizer_path else []
    candidates.append(os.path.join(os.path.dirname(ckpt_path), "tokenizer.json"))
    for c in candidates:
        if c and os.path.exists(c):
            return BPETokenizer.load(c)
    raise FileNotFoundError(f"no tokenizer.json found next to {ckpt_path}; pass --tokenizer")


def load_model(
    ckpt_path: str,
    device: str = "cpu",
    tokenizer_path: str | None = None,
    adapter_path: str | None = None,
    merge: bool = True,
) -> tuple[GPT, BPETokenizer, dict]:
    """Load a model checkpoint (pretrained, full fine-tune or LoRA run) and its tokenizer.
    Refuses to pair a model with a tokenizer whose hash differs from the one it was trained on."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    tok = find_tokenizer(ckpt_path, tokenizer_path)
    if ckpt.get("tokenizer_hash") and ckpt["tokenizer_hash"] != tok.hash():
        raise ValueError(
            f"tokenizer hash {tok.hash()} does not match checkpoint {ckpt['tokenizer_hash']}"
        )
    model = GPT(GPTConfig.from_dict(ckpt["config"]))
    lora_cfg = ckpt.get("lora")
    if lora_cfg:  # checkpoint written by a LoRA fine-tuning run
        apply_lora(model, **lora_cfg)
    model.load_state_dict(ckpt["model"])
    if adapter_path:
        adapter = torch.load(adapter_path, map_location="cpu", weights_only=False)
        if adapter.get("tokenizer_hash") and adapter["tokenizer_hash"] != tok.hash():
            raise ValueError("adapter was trained with a different tokenizer")
        apply_lora(model, **adapter["lora"])
        load_lora_state_dict(model, adapter["state"])
        lora_cfg = adapter["lora"]
    if lora_cfg and merge:
        from model import merge_lora

        merge_lora(model)
    model.to(device).eval()
    return model, tok, ckpt
