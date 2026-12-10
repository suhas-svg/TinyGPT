import math

import pytest
import torch
import torch.nn.functional as F
from conftest import FLAG_COMBOS, tiny_cfg

from model import GPT, GPTConfig, count_params
from model.norms import RMSNorm
from model.rope import RotaryEmbedding

SPEC_CONFIGS = {
    "tiny": dict(n_layer=4, n_head=4, d_model=256, block_size=256),
    "small": dict(n_layer=6, n_head=6, d_model=384, block_size=512),
    "medium": dict(n_layer=8, n_head=8, d_model=512, block_size=1024),
}
SPEC_PARAMS_M = {"tiny": 5.3, "small": 14.0, "medium": 29.9}


@pytest.mark.parametrize("flags", FLAG_COMBOS, ids=lambda f: "-".join(f.values()))
def test_output_shapes(flags):
    model = GPT(tiny_cfg(**flags)).eval()
    idx = torch.randint(97, (3, 17))
    logits, loss = model(idx, idx)
    assert logits.shape == (3, 17, 97)
    assert loss.ndim == 0 and torch.isfinite(loss)


@pytest.mark.parametrize("flags", FLAG_COMBOS, ids=lambda f: "-".join(f.values()))
def test_causality(flags):
    model = GPT(tiny_cfg(**flags)).eval()
    idx = torch.randint(97, (2, 24))
    t = 11
    idx2 = idx.clone()
    idx2[:, t + 1 :] = torch.randint(97, idx2[:, t + 1 :].shape)
    with torch.no_grad():
        a, _ = model(idx)
        b, _ = model(idx2)
    assert (a[:, : t + 1] - b[:, : t + 1]).abs().max().item() == 0.0


def test_step0_loss_near_ln_vocab():
    cfg = GPTConfig(vocab_size=8192, **SPEC_CONFIGS["tiny"])
    model = GPT(cfg).eval()
    idx = torch.randint(cfg.vocab_size, (4, 128))
    tgt = torch.randint(cfg.vocab_size, (4, 128))
    with torch.no_grad():
        _, loss = model(idx, tgt)
    expected = math.log(cfg.vocab_size)
    assert abs(loss.item() - expected) / expected < 0.05


@pytest.mark.parametrize("name", sorted(SPEC_CONFIGS))
@pytest.mark.parametrize("flags", [FLAG_COMBOS[0], FLAG_COMBOS[-1]], ids=["baseline", "all"])
def test_param_count_matches_formula(name, flags):
    cfg = GPTConfig(vocab_size=8192, **SPEC_CONFIGS[name], **flags)
    model = GPT(cfg)
    assert model.num_params() == count_params(cfg)


@pytest.mark.parametrize("name", sorted(SPEC_CONFIGS))
def test_param_count_matches_spec_table(name):
    cfg = GPTConfig(vocab_size=8192, **SPEC_CONFIGS[name])
    assert abs(count_params(cfg, include_norms=False) / 1e6 - SPEC_PARAMS_M[name]) < 0.1


def test_swiglu_param_parity_small():
    gelu = GPTConfig(vocab_size=8192, **SPEC_CONFIGS["small"])
    swi = GPTConfig(vocab_size=8192, mlp="swiglu", **SPEC_CONFIGS["small"])
    assert abs(count_params(swi) - count_params(gelu)) / count_params(gelu) < 0.01


def test_manual_vs_sdpa_attention():
    torch.manual_seed(1)
    m1 = GPT(tiny_cfg(attn_impl="manual")).eval()
    m2 = GPT(tiny_cfg(attn_impl="sdpa")).eval()
    m2.load_state_dict(m1.state_dict())
    idx = torch.randint(97, (2, 40))
    with torch.no_grad():
        a, _ = m1(idx)
        b, _ = m2(idx)
    assert (a - b).abs().max().item() < 1e-5


@pytest.mark.parametrize("flags", FLAG_COMBOS, ids=lambda f: "-".join(f.values()))
def test_kv_cache_matches_uncached(flags):
    model = GPT(tiny_cfg(**flags)).eval()
    prompt = torch.randint(97, (2, 8))
    full = model.generate(prompt, 64, temperature=0, use_cache=False)
    caches = model.make_caches(2)
    with torch.no_grad():
        logits_c, _ = model(full[:, :8], caches=caches)
        ref, _ = model(full[:, :8])
        assert (logits_c - ref).abs().max().item() < 1e-4
        for t in range(8, full.size(1)):
            step_logits, _ = model(full[:, t : t + 1], caches=caches)
            ref, _ = model(full[:, : t + 1])
            assert (step_logits[:, -1] - ref[:, -1]).abs().max().item() < 1e-4
    cached = model.generate(prompt, 64, temperature=0, use_cache=True)
    assert torch.equal(cached, full)


def test_kv_cache_multi_token_chunk():
    """A chunk of several tokens after a prefill needs an offset causal mask."""
    for impl in ("manual", "sdpa"):
        model = GPT(tiny_cfg(attn_impl=impl, pos_encoding="rope")).eval()
        idx = torch.randint(97, (1, 30))
        caches = model.make_caches(1)
        with torch.no_grad():
            model(idx[:, :10], caches=caches)
            chunk, _ = model(idx[:, 10:30], caches=caches)
            ref, _ = model(idx)
        assert (chunk - ref[:, 10:30]).abs().max().item() < 1e-4


def test_generation_past_block_size():
    model = GPT(tiny_cfg(block_size=32)).eval()
    out = model.generate(torch.randint(97, (1, 5)), 80, temperature=0, use_cache=True)
    assert out.shape == (1, 85)
    out2 = model.generate(torch.randint(97, (1, 5)), 80, temperature=0, use_cache=False)
    assert out2.shape == (1, 85)


def test_rope_properties():
    rope = RotaryEmbedding(head_dim=16, max_pos=64)
    x = torch.randn(1, 1, 64, 16)
    y = rope(x)
    assert torch.allclose(x.norm(dim=-1), y.norm(dim=-1), atol=1e-5)
    q = torch.randn(1, 1, 1, 16).expand(1, 1, 64, 16)
    k = torch.randn(1, 1, 1, 16).expand(1, 1, 64, 16)
    rq, rk = rope(q), rope(k)
    for m, n, s in [(5, 2, 7), (20, 20, 13), (3, 9, 40)]:
        d1 = (rq[0, 0, m] * rk[0, 0, n]).sum()
        d2 = (rq[0, 0, m + s] * rk[0, 0, n + s]).sum()
        assert abs(d1 - d2).item() < 1e-5
    assert torch.allclose(rope(x[:, :, 10:20], start_pos=10), y[:, :, 10:20], atol=1e-6)


def test_rmsnorm_reference():
    norm = RMSNorm(32)
    with torch.no_grad():
        norm.weight.uniform_(0.5, 1.5)
    x = torch.randn(4, 7, 32)
    ref = x / torch.sqrt((x**2).mean(-1, keepdim=True) + 1e-6) * norm.weight
    assert torch.allclose(norm(x), ref, atol=1e-6)


def test_sampling_controls():
    logits = torch.tensor([[0.0, 3.0, 1.0, 2.0]])
    assert GPT.sample_next(logits, temperature=0).item() == 1
    g = torch.Generator().manual_seed(0)
    for _ in range(20):
        assert GPT.sample_next(logits, top_k=1, generator=g).item() == 1
        assert GPT.sample_next(logits, top_p=0.01, generator=g).item() == 1
        assert GPT.sample_next(logits, top_k=2, generator=g).item() in (1, 3)
    probs = F.softmax(logits, -1)[0]
    p_top2 = (probs[1] + probs[3]).item()
    for _ in range(20):
        assert GPT.sample_next(logits, top_p=p_top2 - 1e-3, generator=g).item() in (1, 3)


def test_generate_stops_at_eos():
    model = GPT(tiny_cfg()).eval()
    prompt = torch.randint(97, (1, 4))
    first = model.generate(prompt, 1, temperature=0)[0, -1].item()
    out = model.generate(prompt, 50, temperature=0, eos_id=first)
    assert out.shape == (1, 5)


def test_residual_init_scaling():
    cfg = tiny_cfg(n_layer=8, d_model=128)
    model = GPT(cfg)
    std_proj = model.blocks[0].attn.proj.weight.std().item()
    std_qkv = model.blocks[0].attn.qkv.weight.std().item()
    assert abs(std_qkv - 0.02) < 0.002
    assert abs(std_proj - 0.02 / math.sqrt(2 * 8)) < 0.001
    assert model.lm_head.weight is model.tok_emb.weight
