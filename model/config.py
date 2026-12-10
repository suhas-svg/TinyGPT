from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Literal


@dataclass
class GPTConfig:
    vocab_size: int = 8192
    block_size: int = 512
    n_layer: int = 6
    n_head: int = 6
    d_model: int = 384
    dropout: float = 0.0
    pos_encoding: Literal["learned", "rope"] = "learned"
    norm: Literal["layernorm", "rmsnorm"] = "layernorm"
    mlp: Literal["gelu", "swiglu"] = "gelu"
    attn_impl: Literal["manual", "sdpa"] = "manual"
    rope_theta: float = 10000.0

    def __post_init__(self) -> None:
        if self.d_model % self.n_head:
            raise ValueError("d_model must be divisible by n_head")
        if self.pos_encoding == "rope" and self.head_dim % 2:
            raise ValueError("RoPE needs an even head_dim")
        for name, allowed in (
            ("pos_encoding", ("learned", "rope")),
            ("norm", ("layernorm", "rmsnorm")),
            ("mlp", ("gelu", "swiglu")),
            ("attn_impl", ("manual", "sdpa")),
        ):
            if getattr(self, name) not in allowed:
                raise ValueError(f"{name} must be one of {allowed}")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_head

    @property
    def mlp_hidden(self) -> int:
        if self.mlp == "gelu":
            return 4 * self.d_model
        # SwiGLU has three matrices instead of two; 8d/3 keeps the parameter count
        # equal to the GELU MLP. Round to a multiple of 64 for efficient kernels.
        return max(64, int(round(8 * self.d_model / 3 / 64)) * 64)

    @classmethod
    def from_dict(cls, d: dict) -> GPTConfig:
        names = {f.name for f in fields(cls)}
        unknown = set(d) - names
        if unknown:
            raise ValueError(f"unknown model config keys: {sorted(unknown)}")
        return cls(**d)

    def to_dict(self) -> dict:
        return asdict(self)


def count_params(cfg: GPTConfig, include_norms: bool = True) -> int:
    """Analytic parameter count (tied embeddings, no biases)."""
    d, L, V = cfg.d_model, cfg.n_layer, cfg.vocab_size
    attn = 4 * d * d  # qkv (3d^2) + proj (d^2)
    if cfg.mlp == "gelu":
        mlp = 2 * d * cfg.mlp_hidden
    else:
        mlp = 3 * d * cfg.mlp_hidden
    norms_per_block = 2 * d if include_norms else 0
    total = V * d + L * (attn + mlp + norms_per_block)
    if cfg.pos_encoding == "learned":
        total += cfg.block_size * d
    if include_norms:
        total += d  # final norm
    return total
