"""
MemoryLM — Transformer Language Model with Persistent Neural Memory.

Architecture overview
---------------------
1.  Token + positional embeddings (standard).
2.  N transformer blocks, each containing:
      a. Causal multi-head self-attention
      b. Memory read cross-attention (gated)
      c. Feed-forward network
3.  A memory write head that compresses the final hidden states into
    (key, value) pairs and stores them in the persistent MemoryBank.
4.  Language-modelling head (tied weights with the embedding).

The MemoryBank lives *outside* the normal parameter set — it is a
persistent buffer that accumulates knowledge across forward passes,
giving the model cross-conversation memory that no standard LLM has.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .memory import MemoryBank, MemoryReadHead, MemoryWriteHead


# ── Configuration ────────────────────────────────────────────────────

@dataclass
class MemoryLMConfig:
    vocab_size: int = 8192
    max_seq_len: int = 512
    dim: int = 256
    num_layers: int = 6
    num_heads: int = 8
    ff_mult: int = 4
    dropout: float = 0.1
    # Memory-specific
    memory_slots: int = 128
    memory_heads: int = 4
    memory_write_slots: int = 4
    memory_decay: float = 0.99
    # Which layers get memory read heads (every k-th layer)
    memory_layer_interval: int = 2

    @property
    def ff_dim(self) -> int:
        return self.dim * self.ff_mult


# ── Building blocks ─────────────────────────────────────────────────

class RMSNorm(nn.Module):
    """Root-Mean-Square Layer Normalisation (more stable than LayerNorm)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return x / rms * self.weight


class CausalSelfAttention(nn.Module):
    def __init__(self, config: MemoryLMConfig):
        super().__init__()
        assert config.dim % config.num_heads == 0
        self.num_heads = config.num_heads
        self.head_dim = config.dim // config.num_heads

        self.qkv_proj = nn.Linear(config.dim, 3 * config.dim, bias=False)
        self.out_proj = nn.Linear(config.dim, config.dim, bias=False)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

        # Causal mask
        self.register_buffer(
            "causal_mask",
            torch.tril(torch.ones(config.max_seq_len, config.max_seq_len))
            .unsqueeze(0).unsqueeze(0),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        H, Dh = self.num_heads, self.head_dim

        qkv = self.qkv_proj(x).view(B, T, 3, H, Dh).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # each [B, H, T, Dh]

        scale = math.sqrt(Dh)
        scores = torch.matmul(q, k.transpose(-1, -2)) / scale
        scores = scores.masked_fill(
            self.causal_mask[:, :, :T, :T] == 0, float("-inf")
        )
        attn = F.softmax(scores, dim=-1)
        attn = self.attn_dropout(attn)

        out = torch.matmul(attn, v)  # [B, H, T, Dh]
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        return self.resid_dropout(self.out_proj(out))


class FeedForward(nn.Module):
    """SwiGLU-style feed-forward (used in LLaMA / Mistral)."""

    def __init__(self, config: MemoryLMConfig):
        super().__init__()
        hidden = config.ff_dim
        self.w1 = nn.Linear(config.dim, hidden, bias=False)
        self.w2 = nn.Linear(hidden, config.dim, bias=False)
        self.w3 = nn.Linear(config.dim, hidden, bias=False)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.w2(F.silu(self.w1(x)) * self.w3(x)))


class TransformerBlock(nn.Module):
    def __init__(self, config: MemoryLMConfig, has_memory: bool = False):
        super().__init__()
        self.norm1 = RMSNorm(config.dim)
        self.attn = CausalSelfAttention(config)
        self.norm2 = RMSNorm(config.dim)
        self.ff = FeedForward(config)

        self.has_memory = has_memory
        if has_memory:
            self.norm_mem = RMSNorm(config.dim)
            self.memory_read = MemoryReadHead(config.dim, config.memory_heads)

    def forward(
        self,
        x: torch.Tensor,
        memory_bank: Optional[MemoryBank] = None,
    ) -> torch.Tensor:
        # Self-attention
        x = x + self.attn(self.norm1(x))

        # Memory cross-attention (only on designated layers)
        if self.has_memory and memory_bank is not None:
            x = self.memory_read(self.norm_mem(x), memory_bank)

        # Feed-forward
        x = x + self.ff(self.norm2(x))
        return x


# ── Full model ───────────────────────────────────────────────────────

class MemoryLM(nn.Module):
    """Transformer LM with Persistent Neural Memory.

    Unique features vs. standard LLMs:
      • Persistent MemoryBank that survives across forward passes.
      • Gated cross-attention read heads every k-th layer.
      • Write head that compresses each sequence into memory entries.
      • Age-based decay so stale memory naturally fades.
    """

    def __init__(self, config: MemoryLMConfig):
        super().__init__()
        self.config = config

        # Embeddings
        self.tok_emb = nn.Embedding(config.vocab_size, config.dim)
        self.pos_emb = nn.Embedding(config.max_seq_len, config.dim)
        self.emb_dropout = nn.Dropout(config.dropout)

        # Transformer blocks
        self.blocks = nn.ModuleList()
        for i in range(config.num_layers):
            has_memory = (i % config.memory_layer_interval == 0)
            self.blocks.append(TransformerBlock(config, has_memory=has_memory))

        # Final norm + LM head (weight-tied with embedding)
        self.norm = RMSNorm(config.dim)
        self.lm_head = nn.Linear(config.dim, config.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # weight tying

        # Memory subsystem
        self.memory_bank = MemoryBank(
            config.memory_slots, config.dim, config.memory_decay
        )
        self.write_head = MemoryWriteHead(config.dim, config.memory_write_slots)

        # Init weights
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        update_memory: bool = True,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Parameters
        ----------
        input_ids : Tensor[B, T]
            Token indices.
        targets : Tensor[B, T], optional
            Target token indices for computing cross-entropy loss.
        update_memory : bool
            Whether to write new entries to the memory bank after this pass.

        Returns
        -------
        logits : Tensor[B, T, V]
        loss : Tensor (scalar) or None
        """
        B, T = input_ids.shape
        assert T <= self.config.max_seq_len, (
            f"Sequence length {T} exceeds max {self.config.max_seq_len}"
        )

        positions = torch.arange(T, device=input_ids.device).unsqueeze(0)
        x = self.emb_dropout(
            self.tok_emb(input_ids) + self.pos_emb(positions)
        )

        for block in self.blocks:
            x = block(x, memory_bank=self.memory_bank)

        x = self.norm(x)

        # Write to memory (after forward, using final hidden states)
        if update_memory:
            new_keys, new_values = self.write_head(x.detach())
            self.memory_bank.write(new_keys, new_values)

        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, self.config.vocab_size),
                targets.view(-1),
                ignore_index=-1,
            )

        return logits, loss

    def reset_memory(self) -> None:
        """Clear the persistent memory bank."""
        self.memory_bank.reset()

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 200,
        temperature: float = 0.8,
        top_k: int = 50,
        top_p: float = 0.9,
    ) -> torch.Tensor:
        """Auto-regressive generation with persistent memory.

        The memory bank is read (and optionally written to) at every step,
        so the model can leverage previously stored context.
        """
        self.eval()
        for _ in range(max_new_tokens):
            # Crop to max_seq_len
            idx_cond = input_ids[:, -self.config.max_seq_len:]
            logits, _ = self(idx_cond, update_memory=False)
            logits = logits[:, -1, :] / temperature

            # Top-k filtering
            if top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")

            # Top-p (nucleus) filtering
            if top_p < 1.0:
                sorted_logits, sorted_idx = torch.sort(logits, descending=True)
                cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                mask = cum_probs - F.softmax(sorted_logits, dim=-1) > top_p
                sorted_logits[mask] = float("-inf")
                logits = sorted_logits.scatter(1, sorted_idx, sorted_logits)

            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            input_ids = torch.cat([input_ids, next_token], dim=1)

        return input_ids

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
