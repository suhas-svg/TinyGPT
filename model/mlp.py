import torch.nn.functional as F
from torch import nn

from .config import GPTConfig


class GeluMLP(nn.Module):
    """Linear(d, 4d) -> GELU -> Linear(4d, d)."""

    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.up = nn.Linear(cfg.d_model, cfg.mlp_hidden, bias=False)
        self.down = nn.Linear(cfg.mlp_hidden, cfg.d_model, bias=False)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        return self.drop(self.down(F.gelu(self.up(x))))


class SwiGLU(nn.Module):
    """down(silu(gate(x)) * up(x)), hidden ~ 8d/3."""

    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.gate = nn.Linear(cfg.d_model, cfg.mlp_hidden, bias=False)
        self.up = nn.Linear(cfg.d_model, cfg.mlp_hidden, bias=False)
        self.down = nn.Linear(cfg.mlp_hidden, cfg.d_model, bias=False)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        return self.drop(self.down(F.silu(self.gate(x)) * self.up(x)))


def make_mlp(cfg: GPTConfig) -> nn.Module:
    return SwiGLU(cfg) if cfg.mlp == "swiglu" else GeluMLP(cfg)
