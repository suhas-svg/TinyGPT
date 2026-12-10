import json
import os
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from model import GPTConfig  # noqa: E402
from tokenizer import BPETokenizer  # noqa: E402

CORPUS = (
    "The quick brown fox jumps over the lazy dog. The dog sleeps; the fox runs away!\n"
    "Once upon a time, there was a little girl named Lily. She loved to play outside.\n"
    "def add(a, b):\n    return a + b\n\nfor i in range(10):\n    print(add(i, i * 2))\n"
    "भारत एक विशाल देश है। हिन्दी भाषा बहुत सुंदर है। नमस्ते दुनिया!\n"
    "தமிழ் ஒரு அழகான மொழி. வணக்கம் உலகம்!\n"
    "Emoji test: 😀🚀🎉 👋🏽 family: 👨‍👩‍👧‍👦 flags: 🇮🇳\n"
    "Numbers 1234567890 and 3.14159, dates 2026-12-10, money $42.00.\n"
) * 20


@pytest.fixture(scope="session")
def corpus() -> str:
    return CORPUS


@pytest.fixture(scope="session")
def tokenizer(corpus) -> BPETokenizer:
    tok = BPETokenizer()
    tok.train(corpus, vocab_size=512)
    return tok


def tiny_cfg(**kw) -> GPTConfig:
    base = dict(vocab_size=97, block_size=96, n_layer=2, n_head=4, d_model=64, dropout=0.0)
    base.update(kw)
    return GPTConfig(**base)


FLAG_COMBOS = [
    dict(pos_encoding=p, norm=n, mlp=m, attn_impl=a)
    for p in ("learned", "rope")
    for n in ("layernorm", "rmsnorm")
    for m in ("gelu", "swiglu")
    for a in ("manual", "sdpa")
]


def write_token_dataset(path, vocab_size=64, n_train=20_000, n_val=4_000, seed=0, structured=True):
    """Synthetic dataset directory with train.bin, val.bin, meta.json."""
    os.makedirs(path, exist_ok=True)
    rng = np.random.default_rng(seed)
    motifs = rng.integers(0, vocab_size, size=(16, 8))  # shared by train and val

    def make(n):
        if structured:  # a learnable pattern: repeated short random motifs
            seq = motifs[rng.integers(0, 16, size=n // 8 + 1)].reshape(-1)[:n]
        else:
            seq = rng.integers(0, vocab_size, size=n)
        return seq.astype(np.uint16)

    make(n_train).tofile(os.path.join(path, "train.bin"))
    make(n_val).tofile(os.path.join(path, "val.bin"))
    meta = {
        "vocab_size": vocab_size,
        "eot_id": vocab_size - 2,
        "pad_id": vocab_size - 1,
        "train_tokens": n_train,
        "val_tokens": n_val,
        "train_bytes": n_train * 4,
        "val_bytes": n_val * 4,
        "train_docs": 1,
        "val_docs": 1,
        "tokenizer_hash": "synthetic",
        "dataset_hash": "synthetic",
    }
    with open(os.path.join(path, "meta.json"), "w") as f:
        json.dump(meta, f)
    return path


@pytest.fixture(autouse=True)
def _deterministic():
    torch.manual_seed(0)
    yield
