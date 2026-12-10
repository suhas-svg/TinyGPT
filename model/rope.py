"""Rotary position embeddings (RoPE).

Each pair of dimensions (2i, 2i+1) of a query/key vector at position m is rotated
by the angle m * theta^(-2i/d). The dot product of a rotated query at position m
and a rotated key at position n then depends only on m - n.
"""

import torch
from torch import nn


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, max_pos: int, theta: float = 10000.0) -> None:
        super().__init__()
        if head_dim % 2:
            raise ValueError("head_dim must be even for RoPE")
        self.head_dim = head_dim
        self.theta = theta
        self._build(max_pos)

    def _build(self, max_pos: int, device=None) -> None:
        inv_freq = 1.0 / (
            self.theta ** (torch.arange(0, self.head_dim, 2, device=device).float() / self.head_dim)
        )
        t = torch.arange(max_pos, device=device).float()
        freqs = torch.outer(t, inv_freq)  # (max_pos, head_dim/2)
        self.register_buffer("cos", freqs.cos(), persistent=False)
        self.register_buffer("sin", freqs.sin(), persistent=False)

    def forward(self, x: torch.Tensor, start_pos: int = 0) -> torch.Tensor:
        """Rotate x of shape (B, H, T, head_dim) for positions start_pos..start_pos+T-1."""
        T = x.size(-2)
        end = start_pos + T
        if end > self.cos.size(0):  # extend for length-extrapolation evals
            self._build(max(end, 2 * self.cos.size(0)), device=self.cos.device)
        cos = self.cos[start_pos:end]
        sin = self.sin[start_pos:end]
        xf = x.float()
        x1, x2 = xf[..., 0::2], xf[..., 1::2]
        out = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)
        return out.type_as(x)
