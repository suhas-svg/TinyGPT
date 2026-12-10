import torch
from conftest import tiny_cfg

from model import (
    GPT,
    GPTConfig,
    LoRALinear,
    apply_lora,
    load_lora_state_dict,
    lora_state_dict,
    merge_lora,
)


def test_fresh_lora_is_identity():
    model = GPT(tiny_cfg()).eval()
    idx = torch.randint(97, (2, 20))
    with torch.no_grad():
        before, _ = model(idx)
    apply_lora(model, targets=("attn.qkv", "attn.proj", "mlp.up", "mlp.down"))
    model.eval()
    with torch.no_grad():
        after, _ = model(idx)
    assert torch.equal(before, after)


def test_only_adapters_trainable():
    model = GPT(tiny_cfg())
    names = apply_lora(model, r=4, alpha=8)
    assert len(names) == 2 * model.cfg.n_layer
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert trainable and all(n.endswith((".A", ".B")) for n in trainable)


def test_merge_matches_unmerged():
    model = GPT(tiny_cfg()).eval()
    apply_lora(model, r=4, alpha=8, dropout=0.0)
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, LoRALinear):
                m.B.normal_(0, 0.05)
    idx = torch.randint(97, (2, 20))
    with torch.no_grad():
        unmerged, _ = model(idx)
        merge_lora(model)
        merged, _ = model(idx)
    assert not any(isinstance(m, LoRALinear) for m in model.modules())
    assert (merged - unmerged).abs().max().item() < 1e-5


def test_adapter_state_round_trip():
    base = GPT(tiny_cfg()).eval()
    base_state = {k: v.clone() for k, v in base.state_dict().items()}
    apply_lora(base, r=4, dropout=0.0)
    with torch.no_grad():
        for m in base.modules():
            if isinstance(m, LoRALinear):
                m.B.normal_(0, 0.05)
    state = lora_state_dict(base)
    assert state and all(k.endswith((".A", ".B")) for k in state)

    fresh = GPT(tiny_cfg()).eval()
    fresh.load_state_dict(base_state)
    apply_lora(fresh, r=4, dropout=0.0)
    load_lora_state_dict(fresh, state)
    idx = torch.randint(97, (1, 16))
    with torch.no_grad():
        assert torch.equal(base(idx)[0], fresh(idx)[0])


def test_trainable_fraction_small_config():
    cfg = GPTConfig(vocab_size=8192, n_layer=6, n_head=6, d_model=384, block_size=512)
    model = GPT(cfg)
    apply_lora(model, r=8, alpha=16)
    frac = model.num_params(trainable_only=True) / model.num_params()
    assert frac < 0.02


def test_lora_learns_and_base_stays_frozen():
    torch.manual_seed(0)
    model = GPT(tiny_cfg())
    base = {k: v.clone() for k, v in model.state_dict().items()}
    apply_lora(model, r=8, alpha=16, dropout=0.0)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    x = torch.randint(97, (4, 32))
    first = None
    for _ in range(60):
        _, loss = model(x, x)
        first = first if first is not None else loss.item()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < first * 0.95
    state = model.state_dict()
    for k, v in base.items():
        k2 = k if k in state else k.replace(".weight", ".base.weight")
        assert torch.equal(state[k2], v), k
