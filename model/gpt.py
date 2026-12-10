from __future__ import annotations

import math
from collections.abc import Iterator

import torch
import torch.nn.functional as F
from torch import nn

from .attention import KVCache
from .block import Block
from .config import GPTConfig
from .norms import make_norm
from .rope import RotaryEmbedding


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = (
            nn.Embedding(cfg.block_size, cfg.d_model) if cfg.pos_encoding == "learned" else None
        )
        self.rope = (
            RotaryEmbedding(cfg.head_dim, 2 * cfg.block_size, cfg.rope_theta)
            if cfg.pos_encoding == "rope"
            else None
        )
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.norm_f = make_norm(cfg.norm, cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # weight tying
        self.reset_parameters()

    def reset_parameters(self) -> None:
        resid_std = 0.02 / math.sqrt(2 * self.cfg.n_layer)
        for name, m in self.named_modules():
            if isinstance(m, nn.Linear):
                std = resid_std if name.endswith(("attn.proj", "mlp.down")) else 0.02
                nn.init.normal_(m.weight, mean=0.0, std=std)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
        # The tied lm_head shares tok_emb's weight; re-initialise it from the embedding rule.
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)

    def num_params(self, trainable_only: bool = False) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad or not trainable_only)

    # ---------------------------------------------------------------- forward
    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        caches: list[KVCache] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, T = idx.shape
        start = caches[0].pos if caches is not None else 0
        if self.pos_emb is not None and start + T > self.cfg.block_size:
            raise ValueError(
                f"sequence length {start + T} exceeds block_size {self.cfg.block_size}"
            )
        x = self.tok_emb(idx)
        if self.pos_emb is not None:
            pos = torch.arange(start, start + T, device=idx.device)
            x = x + self.pos_emb(pos)
        x = self.drop(x)
        for i, block in enumerate(self.blocks):
            x = block(x, rope=self.rope, cache=caches[i] if caches is not None else None)
        x = self.norm_f(x)
        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.float().view(-1, logits.size(-1)), targets.view(-1), ignore_index=-100
            )
        return logits, loss

    def make_caches(self, batch_size: int, max_len: int | None = None) -> list[KVCache]:
        p = self.tok_emb.weight
        return [
            KVCache(
                batch_size,
                self.cfg.n_head,
                max_len or self.cfg.block_size,
                self.cfg.head_dim,
                p.device,
                p.dtype,
            )
            for _ in range(self.cfg.n_layer)
        ]

    # --------------------------------------------------------------- sampling
    @staticmethod
    def sample_next(
        logits: torch.Tensor,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """logits: (B, V) -> next ids (B, 1)."""
        if temperature == 0:
            return logits.argmax(dim=-1, keepdim=True)
        logits = logits.float() / temperature
        if top_k is not None and top_k > 0:
            k = min(top_k, logits.size(-1))
            kth = torch.topk(logits, k).values[:, -1:]
            logits = logits.masked_fill(logits < kth, float("-inf"))
        if top_p is not None and top_p < 1.0:
            sorted_logits, sorted_idx = torch.sort(logits, descending=True)
            probs = F.softmax(sorted_logits, dim=-1)
            cum = probs.cumsum(dim=-1)
            # Drop a token if the tokens before it already reach top_p.
            remove = (cum - probs) >= top_p
            sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
            logits = torch.full_like(logits, float("-inf")).scatter(1, sorted_idx, sorted_logits)
        probs = F.softmax(logits, dim=-1)
        return torch.multinomial(probs, num_samples=1, generator=generator)

    @torch.no_grad()
    def generate_stream(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
        use_cache: bool = True,
        eos_id: int | None = None,
        generator: torch.Generator | None = None,
    ) -> Iterator[torch.Tensor]:
        """Yield next-token ids of shape (B, 1) one step at a time."""
        block = self.cfg.block_size
        caches = None
        cond = idx[:, -block:]
        finished = torch.zeros(idx.size(0), dtype=torch.bool, device=idx.device)
        for _ in range(max_new_tokens):
            if use_cache:
                if caches is None or caches[0].pos + cond.size(1) > block:
                    # (Re)prefill. When the window is full, keep the most recent half
                    # so the cost of re-prefilling is amortised over block/2 steps.
                    if caches is not None:
                        cond = idx[:, -(block // 2) :]
                    caches = self.make_caches(idx.size(0))
                    logits, _ = self(cond, caches=caches)
                else:
                    logits, _ = self(cond, caches=caches)
            else:
                logits, _ = self(idx[:, -block:])
            nxt = self.sample_next(logits[:, -1, :], temperature, top_k, top_p, generator)
            if eos_id is not None:
                nxt = torch.where(finished[:, None], torch.full_like(nxt, eos_id), nxt)
            idx = torch.cat([idx, nxt], dim=1)
            cond = nxt
            yield nxt
            if eos_id is not None:
                finished |= nxt[:, 0] == eos_id
                if bool(finished.all()):
                    return

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int, **kwargs) -> torch.Tensor:
        """Return idx extended with up to max_new_tokens generated ids."""
        out = [idx]
        for nxt in self.generate_stream(idx, max_new_tokens, **kwargs):
            out.append(nxt)
        return torch.cat(out, dim=1)

    # -------------------------------------------------------------- optimiser
    def optim_groups(self, weight_decay: float) -> list[dict]:
        """Weight decay on 2-D weights only; none on norms, biases or embeddings."""
        decay, no_decay = [], []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if p.dim() >= 2 and "emb" not in name:
                decay.append(p)
            else:
                no_decay.append(p)
        return [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]

    def flops_per_token(self) -> float:
        """Training FLOPs per token (PaLM appendix B): 6N + 12 * L * d * T."""
        c = self.cfg
        n = self.num_params() - (self.pos_emb.weight.numel() if self.pos_emb is not None else 0)
        return 6 * n + 12 * c.n_layer * c.d_model * c.block_size
