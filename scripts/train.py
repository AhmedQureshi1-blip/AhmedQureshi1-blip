#!/usr/bin/env python3
"""
Train a MemoryLM model from scratch.

Usage:
    python -m scripts.train --config configs/small.json
    python -m scripts.train --data data/corpus.txt --epochs 5
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from memorylm.model import MemoryLM, MemoryLMConfig
from memorylm.tokenizer import CharTokenizer, BPETokenizer
from memorylm.dataset import load_text_file, prepare_dataset
from memorylm.trainer import Trainer, TrainConfig


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MemoryLM")
    parser.add_argument("--config", type=str, default=None, help="JSON config file")
    parser.add_argument("--data", type=str, default="data/corpus.txt", help="Training text file")
    parser.add_argument("--tokenizer-type", choices=["char", "bpe"], default="char")
    parser.add_argument("--vocab-size", type=int, default=None, help="BPE vocab size")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--save-dir", type=str, default="checkpoints")
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    # ── Load config ──────────────────────────────────────────────────
    model_cfg = MemoryLMConfig()
    train_cfg = TrainConfig()

    if args.config:
        with open(args.config) as f:
            cfg = json.load(f)
        # Model config
        for k, v in cfg.get("model", {}).items():
            if hasattr(model_cfg, k):
                setattr(model_cfg, k, v)
        # Train config
        for k, v in cfg.get("training", {}).items():
            if hasattr(train_cfg, k):
                setattr(train_cfg, k, v)

    # CLI overrides
    if args.epochs is not None:
        train_cfg.epochs = args.epochs
    if args.batch_size is not None:
        train_cfg.batch_size = args.batch_size
    if args.lr is not None:
        train_cfg.learning_rate = args.lr
    if args.device:
        train_cfg.device = args.device
    train_cfg.save_dir = args.save_dir

    seq_len = args.seq_len or model_cfg.max_seq_len

    # ── Load data ────────────────────────────────────────────────────
    print(f"Loading data from {args.data}...")
    text = load_text_file(args.data)
    print(f"  Corpus size: {len(text):,} characters")

    # ── Build tokenizer ──────────────────────────────────────────────
    print(f"Building {args.tokenizer_type} tokenizer...")
    if args.tokenizer_type == "bpe":
        target_vs = args.vocab_size or model_cfg.vocab_size
        tokenizer = BPETokenizer().fit(text, target_vocab_size=target_vs)
    else:
        tokenizer = CharTokenizer().fit(text)

    model_cfg.vocab_size = tokenizer.vocab_size
    print(f"  Vocab size: {tokenizer.vocab_size}")

    # Save tokenizer
    save_dir = Path(train_cfg.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    tok_path = save_dir / "tokenizer.json"
    tokenizer.save(tok_path)
    print(f"  Tokenizer saved → {tok_path}")

    # ── Build dataset ────────────────────────────────────────────────
    dataset = prepare_dataset(text, tokenizer, seq_len=seq_len)
    print(f"  Dataset: {len(dataset)} samples of length {seq_len}")

    if len(dataset) == 0:
        print("ERROR: Not enough data to create even one sample. "
              "Provide more text or reduce --seq-len.")
        return

    # Split 90/10
    val_size = max(1, len(dataset) // 10)
    train_size = len(dataset) - val_size
    train_ds, val_ds = torch.utils.data.random_split(
        dataset, [train_size, val_size]
    )
    print(f"  Train: {train_size} | Val: {val_size}")

    # ── Build model ──────────────────────────────────────────────────
    model = MemoryLM(model_cfg)
    print(f"\n  Model parameters: {model.num_parameters():,}")

    # Save config
    cfg_path = save_dir / "config.json"
    cfg_path.write_text(json.dumps({
        "model": model_cfg.__dict__,
        "training": {
            "epochs": train_cfg.epochs,
            "batch_size": train_cfg.batch_size,
            "learning_rate": train_cfg.learning_rate,
            "weight_decay": train_cfg.weight_decay,
            "grad_clip": train_cfg.grad_clip,
            "warmup_steps": train_cfg.warmup_steps,
        }
    }, indent=2))

    # ── Train ────────────────────────────────────────────────────────
    trainer = Trainer(model, train_ds, train_cfg, val_dataset=val_ds)
    metrics = trainer.train()

    print(f"\n  Final loss: {metrics['final_loss']:.4f}")
    print(f"  Total steps: {metrics['steps']}")
    print(f"  Elapsed: {metrics['elapsed']:.1f}s")
    print(f"\n  Checkpoints saved in: {save_dir}/")
    print(f"  To chat: python -m memorylm.chat "
          f"--checkpoint {save_dir}/final.pt "
          f"--tokenizer {tok_path}")


if __name__ == "__main__":
    main()
