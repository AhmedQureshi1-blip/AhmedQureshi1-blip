"""
Persistent Neural Memory Module for MemoryLM.

This module implements a differentiable external memory bank that the model
can read from and write to during generation. The memory persists across
forward passes, enabling cross-conversation context retention.

Key ideas:
  - The memory bank is a learned (key, value) store of fixed capacity.
  - A gated cross-attention layer lets every token attend over the memory.
  - After each forward pass an optional *write head* updates the memory
    with a summary of the current context (controlled by a learned gate).
  - Memory slots use LRU-style age tracking so stale entries decay.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class MemoryBank(nn.Module):
    """Fixed-capacity (key, value) memory with age-based decay.

    Parameters
    ----------
    num_slots : int
        Number of memory slots.
    dim : int
        Dimensionality of each key / value vector.
    decay : float
        Per-step multiplicative decay applied to slot ages.  Older slots
        are down-weighted during reads.
    """

    def __init__(self, num_slots: int, dim: int, decay: float = 0.99):
        super().__init__()
        self.num_slots = num_slots
        self.dim = dim
        self.decay = decay

        # Persistent buffers — survive .to(device) and state_dict but are
        # *not* parameters (no gradient).
        self.register_buffer("keys", torch.randn(num_slots, dim) * 0.02)
        self.register_buffer("values", torch.randn(num_slots, dim) * 0.02)
        self.register_buffer("ages", torch.ones(num_slots))

    # ------------------------------------------------------------------
    # Public helpers
    # ------------------------------------------------------------------

    def read(self, query: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Content-based read.

        Parameters
        ----------
        query : Tensor[B, T, D]
            Query vectors (one per token position).

        Returns
        -------
        retrieved : Tensor[B, T, D]
            Weighted sum of memory values.
        attn_weights : Tensor[B, T, S]
            Attention weights over memory slots (S = num_slots).
        """
        # keys: [S, D] -> [1, S, D]
        keys = self.keys.unsqueeze(0)  # broadcast over batch
        # Scaled dot-product attention
        scale = math.sqrt(self.dim)
        # query: [B, T, D],  keys^T: [1, D, S]
        scores = torch.matmul(query, keys.transpose(-1, -2)) / scale  # [B, T, S]

        # Age weighting — older (lower age) slots are slightly penalised
        age_weight = self.ages.unsqueeze(0).unsqueeze(0)  # [1, 1, S]
        scores = scores + torch.log(age_weight + 1e-8)

        attn_weights = F.softmax(scores, dim=-1)  # [B, T, S]

        values = self.values.unsqueeze(0)  # [1, S, D]
        retrieved = torch.matmul(attn_weights, values)  # [B, T, D]
        return retrieved, attn_weights

    @torch.no_grad()
    def write(self, new_keys: torch.Tensor, new_values: torch.Tensor) -> None:
        """Write new entries into the memory, overwriting the oldest slots.

        Parameters
        ----------
        new_keys : Tensor[N, D]
            Key vectors to store (N ≤ num_slots).
        new_values : Tensor[N, D]
            Corresponding value vectors.
        """
        n = min(new_keys.size(0), self.num_slots)

        # Identify the N oldest slots
        _, oldest_idx = self.ages.topk(n, largest=False)

        self.keys[oldest_idx] = new_keys[:n].detach()
        self.values[oldest_idx] = new_values[:n].detach()
        self.ages[oldest_idx] = 1.0  # reset age

        # Decay all ages
        self.ages.mul_(self.decay)

    @torch.no_grad()
    def reset(self) -> None:
        """Clear the memory bank."""
        nn.init.normal_(self.keys, std=0.02)
        nn.init.normal_(self.values, std=0.02)
        self.ages.fill_(1.0)


class MemoryReadHead(nn.Module):
    """Cross-attention layer that lets the model read from the memory bank.

    Uses multi-head attention with a learned gating scalar so the model
    can smoothly interpolate between *with-memory* and *without-memory*
    representations.
    """

    def __init__(self, dim: int, num_heads: int = 4):
        super().__init__()
        assert dim % num_heads == 0, "dim must be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)

        # Learned gate initialised near zero → model starts without memory
        self.gate = nn.Parameter(torch.tensor(-2.0))

    def forward(
        self,
        hidden: torch.Tensor,
        memory_bank: MemoryBank,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        hidden : Tensor[B, T, D]
            Current hidden states from the transformer block.
        memory_bank : MemoryBank
            The persistent memory to attend over.

        Returns
        -------
        output : Tensor[B, T, D]
            Memory-augmented hidden states.
        """
        B, T, D = hidden.shape
        H, Dh = self.num_heads, self.head_dim

        q = self.q_proj(hidden).view(B, T, H, Dh).transpose(1, 2)  # [B, H, T, Dh]

        # Memory keys / values
        mk = self.k_proj(memory_bank.keys.unsqueeze(0).expand(B, -1, -1))
        mv = self.v_proj(memory_bank.values.unsqueeze(0).expand(B, -1, -1))
        S = mk.size(1)
        mk = mk.view(B, S, H, Dh).transpose(1, 2)  # [B, H, S, Dh]
        mv = mv.view(B, S, H, Dh).transpose(1, 2)

        # Attention
        scale = math.sqrt(Dh)
        scores = torch.matmul(q, mk.transpose(-1, -2)) / scale  # [B, H, T, S]
        attn = F.softmax(scores, dim=-1)
        ctx = torch.matmul(attn, mv)  # [B, H, T, Dh]
        ctx = ctx.transpose(1, 2).contiguous().view(B, T, D)
        ctx = self.out_proj(ctx)

        # Gated residual
        g = torch.sigmoid(self.gate)
        return hidden + g * ctx


class MemoryWriteHead(nn.Module):
    """Produces summary vectors that get written into the memory bank.

    After each forward pass the write head compresses the hidden states
    into a small number of (key, value) pairs and stores them.
    """

    def __init__(self, dim: int, num_write: int = 4):
        super().__init__()
        self.num_write = num_write
        self.key_proj = nn.Linear(dim, dim)
        self.value_proj = nn.Linear(dim, dim)
        # Learned query vectors that attend over the sequence to produce summaries
        self.summary_queries = nn.Parameter(torch.randn(num_write, dim) * 0.02)

    def forward(self, hidden: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Parameters
        ----------
        hidden : Tensor[B, T, D]
            Hidden states of the current sequence.

        Returns
        -------
        keys : Tensor[num_write, D]
            Summary key vectors (averaged over batch).
        values : Tensor[num_write, D]
            Summary value vectors (averaged over batch).
        """
        # Cross-attend summary queries over the sequence
        scale = math.sqrt(hidden.size(-1))
        q = self.summary_queries.unsqueeze(0)  # [1, W, D]
        scores = torch.matmul(q, hidden.transpose(-1, -2)) / scale  # [B, W, T]
        attn = F.softmax(scores, dim=-1)
        summary = torch.matmul(attn, hidden)  # [B, W, D]

        keys = self.key_proj(summary).mean(dim=0)      # [W, D]
        values = self.value_proj(summary).mean(dim=0)  # [W, D]
        return keys, values
