import csv
import math
import os

import torch
from conftest import tiny_cfg, write_token_dataset

from model import GPT
from train import Trainer


def make_cfg(tmp_path, **train):
    data = write_token_dataset(str(tmp_path / "data"))
    t = dict(
        out_dir=str(tmp_path / "run"),
        batch_size=4,
        grad_accum=2,
        max_steps=20,
        lr=3e-3,
        warmup_min=2,
        eval_interval=10,
        eval_iters=2,
        ckpt_interval=10,
        log_interval=1,
        device="cpu",
        dtype="fp32",
        num_samples=0,
    )
    t.update(train)
    return {
        "model": dict(block_size=32, n_layer=2, n_head=2, d_model=32, dropout=0.1),
        "data": {"dir": data},
        "train": t,
    }


def test_fixed_batch_loss_halves():
    torch.manual_seed(0)
    model = GPT(tiny_cfg(block_size=32))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    x = torch.randint(97, (4, 32))
    y = torch.randint(97, (4, 32))
    first = None
    for _ in range(200):
        _, loss = model(x, y)
        first = first if first is not None else loss.item()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() <= 0.5 * first


def test_single_batch_overfit():
    """Debugging protocol step 2: one batch of 4 sequences to loss < 0.1 within 500 steps."""
    torch.manual_seed(0)
    model = GPT(tiny_cfg(block_size=32))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    x = torch.randint(97, (4, 32))
    y = torch.randint(97, (4, 32))
    for step in range(500):  # noqa: B007 (used in the failure message)
        _, loss = model(x, y)
        if loss.item() < 0.1:
            break
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.1, f"loss {loss.item():.3f} after {step} steps"


def test_resume_is_exact(tmp_path):
    cfg = make_cfg(tmp_path)
    t1 = Trainer(cfg, verbose=False)
    for _ in range(3):
        t1.train_step()
    path = str(tmp_path / "mid.pt")
    t1.save(path)
    next1 = t1.train_step()["train_loss"]
    after1 = t1.train_step()["train_loss"]

    torch.manual_seed(12345)  # disturb global RNG; resume must restore it
    t2 = Trainer(cfg, resume=path, verbose=False)
    assert t2.step == 3
    next2 = t2.train_step()["train_loss"]
    after2 = t2.train_step()["train_loss"]
    assert abs(next1 - next2) < 1e-6
    assert abs(after1 - after2) < 1e-6


def test_full_run_writes_artifacts(tmp_path):
    cfg = make_cfg(tmp_path, max_steps=20)
    res = Trainer(cfg, verbose=False).run()
    run = tmp_path / "run"
    assert res["step"] == 20
    assert (run / "best.pt").exists()
    assert (run / "ckpt_0000020.pt").exists()
    with open(run / "metrics.csv") as f:
        rows = list(csv.DictReader(f))
    train_rows = [r for r in rows if r["lr"]]
    val_rows = [r for r in rows if r["val_loss"]]
    assert len(train_rows) == 20 and len(val_rows) == 3  # evals at 0, 10, 20
    assert float(val_rows[-1]["val_loss"]) < float(val_rows[0]["val_loss"])
    # resume "auto" picks up the latest checkpoint and has nothing left to do
    t = Trainer(cfg, resume="auto", verbose=False)
    assert t.step == 20


def test_keep_last_checkpoints(tmp_path):
    cfg = make_cfg(tmp_path, max_steps=8, ckpt_interval=2, keep_last=2, eval_interval=100)
    Trainer(cfg, verbose=False).run()
    ckpts = sorted(p for p in os.listdir(tmp_path / "run") if p.startswith("ckpt_"))
    assert ckpts == ["ckpt_0000006.pt", "ckpt_0000008.pt"]


def test_lr_schedule(tmp_path):
    cfg = make_cfg(tmp_path, max_steps=100, warmup_min=10, lr=1e-3)
    t = Trainer(cfg, verbose=False)
    assert math.isclose(t.get_lr(0), 1e-4)
    assert math.isclose(t.get_lr(9), 1e-3)
    assert math.isclose(t.get_lr(10), 1e-3)
    assert math.isclose(t.get_lr(100), 1e-4)
    assert t.get_lr(55) < t.get_lr(20)


def test_weight_decay_groups():
    model = GPT(tiny_cfg())
    decay, no_decay = model.optim_groups(0.1)
    names = {id(p): n for n, p in model.named_parameters()}
    assert all(p.dim() == 2 and "emb" not in names[id(p)] for p in decay["params"])
    assert any("emb" in names[id(p)] for p in no_decay["params"])
    assert no_decay["weight_decay"] == 0.0
