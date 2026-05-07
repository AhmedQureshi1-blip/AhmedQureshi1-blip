"""
Simple character-level and BPE tokenizer for MemoryLM.

Provides two tokenizer implementations:
  - CharTokenizer : character-level (no external dependencies).
  - BPETokenizer  : byte-pair encoding built from scratch.

Both expose the same interface: encode / decode / vocab_size.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple


class CharTokenizer:
    """Character-level tokenizer.

    Reserves ids 0-3 for special tokens: <pad>, <unk>, <bos>, <eos>.
    Remaining ids map 1-to-1 to characters observed in the training corpus.
    """

    PAD = "<pad>"
    UNK = "<unk>"
    BOS = "<bos>"
    EOS = "<eos>"

    SPECIAL_TOKENS = [PAD, UNK, BOS, EOS]

    def __init__(self) -> None:
        self._char2id: Dict[str, int] = {}
        self._id2char: Dict[int, str] = {}
        self._fitted = False

    # ── Fit / save / load ────────────────────────────────────────────

    def fit(self, text: str) -> "CharTokenizer":
        chars = sorted(set(text))
        self._char2id = {tok: i for i, tok in enumerate(self.SPECIAL_TOKENS)}
        offset = len(self.SPECIAL_TOKENS)
        for i, ch in enumerate(chars):
            if ch not in self._char2id:
                self._char2id[ch] = offset + i
        self._id2char = {v: k for k, v in self._char2id.items()}
        self._fitted = True
        return self

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self._char2id, ensure_ascii=False))

    @classmethod
    def load(cls, path: str | Path) -> "CharTokenizer":
        tok = cls()
        tok._char2id = json.loads(Path(path).read_text())
        tok._id2char = {v: k for k, v in tok._char2id.items()}
        tok._fitted = True
        return tok

    # ── Encode / decode ──────────────────────────────────────────────

    @property
    def vocab_size(self) -> int:
        return len(self._char2id)

    @property
    def bos_id(self) -> int:
        return self._char2id[self.BOS]

    @property
    def eos_id(self) -> int:
        return self._char2id[self.EOS]

    @property
    def pad_id(self) -> int:
        return self._char2id[self.PAD]

    def encode(self, text: str, add_special: bool = True) -> List[int]:
        unk = self._char2id[self.UNK]
        ids = [self._char2id.get(ch, unk) for ch in text]
        if add_special:
            ids = [self.bos_id] + ids + [self.eos_id]
        return ids

    def decode(self, ids: List[int], skip_special: bool = True) -> str:
        special_ids = {self._char2id[t] for t in self.SPECIAL_TOKENS}
        chars = []
        for i in ids:
            if skip_special and i in special_ids:
                continue
            chars.append(self._id2char.get(i, ""))
            if i == self.eos_id and skip_special:
                break
        return "".join(chars)


class BPETokenizer:
    """Minimal byte-pair encoding tokenizer built from scratch.

    Algorithm:
      1. Start with a character-level vocabulary.
      2. Iteratively merge the most frequent adjacent pair until the
         desired vocabulary size is reached.
    """

    PAD = "<pad>"
    UNK = "<unk>"
    BOS = "<bos>"
    EOS = "<eos>"
    SPECIAL_TOKENS = [PAD, UNK, BOS, EOS]

    def __init__(self) -> None:
        self._token2id: Dict[str, int] = {}
        self._id2token: Dict[int, str] = {}
        self._merges: List[Tuple[str, str]] = []
        self._fitted = False

    def fit(self, text: str, target_vocab_size: int = 8192) -> "BPETokenizer":
        # Build initial character vocab
        self._token2id = {tok: i for i, tok in enumerate(self.SPECIAL_TOKENS)}
        offset = len(self.SPECIAL_TOKENS)
        chars = sorted(set(text))
        for i, ch in enumerate(chars):
            if ch not in self._token2id:
                self._token2id[ch] = offset + i

        # Tokenise the corpus into character-level tokens
        words = re.findall(r"\S+|\s", text)
        word_tokens = [list(w) for w in words]

        while len(self._token2id) < target_vocab_size:
            # Count adjacent pairs
            pair_counts: Counter[Tuple[str, str]] = Counter()
            for tokens in word_tokens:
                for a, b in zip(tokens, tokens[1:]):
                    pair_counts[(a, b)] += 1

            if not pair_counts:
                break

            best_pair = pair_counts.most_common(1)[0][0]
            merged = best_pair[0] + best_pair[1]
            if merged not in self._token2id:
                self._token2id[merged] = len(self._token2id)
            self._merges.append(best_pair)

            # Apply merge
            new_word_tokens = []
            for tokens in word_tokens:
                new_tokens: List[str] = []
                i = 0
                while i < len(tokens):
                    if (
                        i + 1 < len(tokens)
                        and tokens[i] == best_pair[0]
                        and tokens[i + 1] == best_pair[1]
                    ):
                        new_tokens.append(merged)
                        i += 2
                    else:
                        new_tokens.append(tokens[i])
                        i += 1
                new_word_tokens.append(new_tokens)
            word_tokens = new_word_tokens

        self._id2token = {v: k for k, v in self._token2id.items()}
        self._fitted = True
        return self

    def save(self, path: str | Path) -> None:
        data = {
            "token2id": self._token2id,
            "merges": self._merges,
        }
        Path(path).write_text(json.dumps(data, ensure_ascii=False))

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        tok = cls()
        data = json.loads(Path(path).read_text())
        tok._token2id = data["token2id"]
        tok._merges = [tuple(m) for m in data["merges"]]
        tok._id2token = {v: k for k, v in tok._token2id.items()}
        tok._fitted = True
        return tok

    @property
    def vocab_size(self) -> int:
        return len(self._token2id)

    @property
    def bos_id(self) -> int:
        return self._token2id[self.BOS]

    @property
    def eos_id(self) -> int:
        return self._token2id[self.EOS]

    @property
    def pad_id(self) -> int:
        return self._token2id[self.PAD]

    def _apply_merges(self, tokens: List[str]) -> List[str]:
        for a, b in self._merges:
            merged = a + b
            new_tokens: List[str] = []
            i = 0
            while i < len(tokens):
                if i + 1 < len(tokens) and tokens[i] == a and tokens[i + 1] == b:
                    new_tokens.append(merged)
                    i += 2
                else:
                    new_tokens.append(tokens[i])
                    i += 1
            tokens = new_tokens
        return tokens

    def encode(self, text: str, add_special: bool = True) -> List[int]:
        tokens = list(text)
        tokens = self._apply_merges(tokens)
        unk = self._token2id[self.UNK]
        ids = [self._token2id.get(t, unk) for t in tokens]
        if add_special:
            ids = [self.bos_id] + ids + [self.eos_id]
        return ids

    def decode(self, ids: List[int], skip_special: bool = True) -> str:
        special_ids = {self._token2id[t] for t in self.SPECIAL_TOKENS}
        parts = []
        for i in ids:
            if skip_special and i in special_ids:
                continue
            parts.append(self._id2token.get(i, ""))
            if i == self.eos_id and skip_special:
                break
        return "".join(parts)
