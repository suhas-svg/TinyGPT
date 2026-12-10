from torch import nn

from .attention import CausalSelfAttention
from .config import GPTConfig
from .mlp import make_mlp
from .norms import make_norm


class Block(nn.Module):
    """Pre-norm transformer block: x + attn(norm1(x)), then x + mlp(norm2(x))."""

    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.norm1 = make_norm(cfg.norm, cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.norm2 = make_norm(cfg.norm, cfg.d_model)
        self.mlp = make_mlp(cfg)

    def forward(self, x, rope=None, cache=None):
        x = x + self.attn(self.norm1(x), rope=rope, cache=cache)
        x = x + self.mlp(self.norm2(x))
        return x
