import json
import os

import numpy as np
import torch
from conftest import write_token_dataset

from data import prepare
from data.loader import BatchSampler, get_batch, iter_windows, pad_batch
from tokenizer import BPETokenizer


def test_get_batch_targets_are_shifted(tmp_path):
    d = write_token_dataset(str(tmp_path / "ds"), structured=False)
    x, y = get_batch("train", 8, 32, "cpu", d, torch.Generator().manual_seed(0))
    assert x.shape == y.shape == (8, 32)
    assert x.dtype == torch.int64
    data = np.fromfile(os.path.join(d, "train.bin"), dtype=np.uint16)
    for row_x, row_y in zip(x, y):
        # find the window start and confirm y is x shifted by one
        assert torch.equal(row_x[1:], row_y[:-1])
        starts = np.where(data[: len(data) - 33] == row_x[0].item())[0]
        assert any(
            np.array_equal(data[s : s + 33], torch.cat([row_x, row_y[-1:]]).numpy()) for s in starts
        )


def test_sampler_state_restores_position(tmp_path):
    d = write_token_dataset(str(tmp_path / "ds"))
    s = BatchSampler(d, 4, 16, "cpu", seed=1)
    s.get_batch()
    state = s.state_dict()
    a = s.get_batch()
    s2 = BatchSampler(d, 4, 16, "cpu", seed=999)
    s2.load_state_dict(state)
    b = s2.get_batch()
    assert torch.equal(a[0], b[0])


def test_iter_windows_covers_split(tmp_path):
    d = write_token_dataset(str(tmp_path / "ds"), n_val=1000)
    n = sum(y.numel() for _, y in iter_windows(d, "val", 100, 3, "cpu"))
    assert n == 900  # 9 full windows of 100 (the 10th would need token 1000)


def test_pad_batch_masks_padding():
    x, y = pad_batch([[1, 2, 3, 4], [5, 6]], block_size=5, pad_id=0)
    assert x.tolist() == [[1, 2, 3, 0, 0], [5, 0, 0, 0, 0]]
    assert y.tolist() == [[2, 3, 4, -100, -100], [6, -100, -100, -100, -100]]


def test_prepare_end_to_end(tmp_path, corpus):
    src = tmp_path / "corpus"
    src.mkdir()
    docs = [corpus[i : i + 400] for i in range(0, 8000, 400)]
    for i, d in enumerate(docs):
        (src / f"doc{i:02d}.txt").write_text(d, encoding="utf-8")
    out = tmp_path / "out"
    prepare.main(
        [
            "--dataset",
            "text",
            "--input",
            str(src),
            "--out",
            str(out),
            "--vocab-size",
            "400",
            "--workers",
            "1",
        ]
    )
    meta = json.loads((out / "meta.json").read_text())
    tok = BPETokenizer.load(str(out / "tokenizer.json"))
    assert meta["tokenizer_hash"] == tok.hash()
    assert meta["vocab_size"] == 400
    train = np.fromfile(out / "train.bin", dtype=np.uint16)
    val = np.fromfile(out / "val.bin", dtype=np.uint16)
    assert len(train) == meta["train_tokens"] and len(val) == meta["val_tokens"]
    assert (train == tok.eot_id).sum() == meta["train_docs"]
    # Every document round-trips through the binary file.
    text = tok.decode(np.concatenate([train, val]).tolist())
    got = sorted(t for t in text.split("<|endoftext|>") if t)
    assert got == sorted(docs)
