"""Memory-mapped token loader: random windows from train.bin / val.bin."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator

import numpy as np
import torch


def load_meta(data_dir: str) -> dict:
    with open(os.path.join(data_dir, "meta.json"), encoding="utf-8") as f:
        return json.load(f)


def _memmap(data_dir: str, split: str) -> np.memmap:
    return np.memmap(os.path.join(data_dir, f"{split}.bin"), dtype=np.uint16, mode="r")


def _to_device(x: torch.Tensor, y: torch.Tensor, device: str):
    if str(device).startswith("cuda"):
        return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(
            device, non_blocking=True
        )
    return x.to(device), y.to(device)


def get_batch(
    split: str,
    batch_size: int,
    block_size: int,
    device: str,
    data_dir: str = ".",
    generator: torch.Generator | None = None,
):
    """Sample batch_size random windows. Targets are the inputs shifted by one token.
    Windows may span document boundaries; <|endoftext|> marks where one ends."""
    data = _memmap(data_dir, split)
    if len(data) <= block_size + 1:
        raise ValueError(f"{split}.bin has {len(data)} tokens, need more than block_size + 1")
    ix = torch.randint(len(data) - block_size - 1, (batch_size,), generator=generator)
    x = torch.stack([torch.from_numpy(data[i : i + block_size].astype(np.int64)) for i in ix])
    y = torch.stack(
        [torch.from_numpy(data[i + 1 : i + 1 + block_size].astype(np.int64)) for i in ix]
    )
    return _to_device(x, y, device)


class BatchSampler:
    """Random-window sampler with its own RNG, so the data position can be checkpointed
    and restored exactly."""

    def __init__(self, data_dir: str, batch_size: int, block_size: int, device: str, seed: int):
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.block_size = block_size
        self.device = device
        self.gen = torch.Generator().manual_seed(seed)
        self.meta = load_meta(data_dir)

    def get_batch(self, split: str = "train"):
        return get_batch(
            split, self.batch_size, self.block_size, self.device, self.data_dir, self.gen
        )

    def state_dict(self) -> dict:
        return {"gen": self.gen.get_state()}

    def load_state_dict(self, state: dict) -> None:
        self.gen.set_state(state["gen"])


def iter_windows(
    data_dir: str,
    split: str,
    block_size: int,
    batch_size: int,
    device: str,
    max_tokens: int | None = None,
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Fixed, non-overlapping windows over a whole split (for exact validation loss)."""
    data = _memmap(data_dir, split)
    n = len(data) - 1
    if max_tokens is not None:
        n = min(n, max_tokens)
    starts = list(range(0, n - block_size + 1, block_size))
    for b in range(0, len(starts), batch_size):
        chunk = starts[b : b + batch_size]
        x = torch.stack(
            [torch.from_numpy(data[i : i + block_size].astype(np.int64)) for i in chunk]
        )
        y = torch.stack(
            [torch.from_numpy(data[i + 1 : i + 1 + block_size].astype(np.int64)) for i in chunk]
        )
        yield _to_device(x, y, device)


def pad_batch(
    seqs: list[list[int]], block_size: int, pad_id: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Right-pad token sequences for fine-tuning. Padding positions get label -100 so they
    are excluded from the loss."""
    B = len(seqs)
    x = torch.full((B, block_size), pad_id, dtype=torch.long)
    y = torch.full((B, block_size), -100, dtype=torch.long)
    for i, s in enumerate(seqs):
        s = s[: block_size + 1]
        n = len(s) - 1
        if n <= 0:
            continue
        x[i, :n] = torch.tensor(s[:-1])
        y[i, :n] = torch.tensor(s[1:])
    return x, y
