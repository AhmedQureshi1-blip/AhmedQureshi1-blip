"""
Dataset utilities for MemoryLM.

Provides a simple text dataset that chunks raw text into fixed-length
sequences suitable for causal language-model training.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Union

import torch
from torch.utils.data import Dataset


class TextDataset(Dataset):
    """Converts a flat list of token ids into (input, target) pairs.

    Each sample is a contiguous chunk of `seq_len` tokens.  The target
    is the same chunk shifted right by one position.
    """

    def __init__(
        self,
        token_ids: List[int],
        seq_len: int = 512,
    ) -> None:
        self.seq_len = seq_len
        self.data = torch.tensor(token_ids, dtype=torch.long)
        self.num_samples = max(0, (len(self.data) - 1) // seq_len)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int):
        start = idx * self.seq_len
        end = start + self.seq_len + 1
        chunk = self.data[start:end]
        x = chunk[:-1]
        y = chunk[1:]
        return x, y


def load_text_file(path: Union[str, Path]) -> str:
    """Read a plain-text file."""
    return Path(path).read_text(encoding="utf-8", errors="replace")


def prepare_dataset(
    text: str,
    tokenizer,
    seq_len: int = 512,
) -> TextDataset:
    """Tokenise raw text and wrap it in a TextDataset."""
    ids = tokenizer.encode(text, add_special=False)
    return TextDataset(ids, seq_len=seq_len)
