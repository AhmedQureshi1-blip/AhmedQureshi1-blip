#!/usr/bin/env python3
"""
End-to-end demo: train a small MemoryLM and run inference.

This script demonstrates the complete pipeline:
  1. Generate training data
  2. Build tokenizer
  3. Train the model
  4. Generate text with persistent memory
  5. Show memory statistics
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from memorylm.model import MemoryLM, MemoryLMConfig
from memorylm.tokenizer import CharTokenizer
from memorylm.dataset import prepare_dataset
from memorylm.trainer import Trainer, TrainConfig


def main() -> None:
    print("=" * 60)
    print("  MemoryLM — End-to-End Demo")
    print("=" * 60)

    # ── 1. Prepare data ─────────────────────────────────────────────
    print("\n[1/5] Generating demo corpus...")
    from scripts.generate_demo_data import DEMO_CORPUS
    text = DEMO_CORPUS.strip()
    text = "\n\n".join([text] * 2)  # duplicate for more data
    print(f"  Corpus: {len(text):,} characters")

    # ── 2. Build tokenizer ───────────────────────────────────────────
    print("\n[2/5] Building character tokenizer...")
    tokenizer = CharTokenizer().fit(text)
    print(f"  Vocab size: {tokenizer.vocab_size}")

    # ── 3. Create model ──────────────────────────────────────────────
    print("\n[3/5] Creating MemoryLM model...")
    config = MemoryLMConfig(
        vocab_size=tokenizer.vocab_size,
        max_seq_len=128,        # small for demo speed
        dim=128,                # small for demo
        num_layers=4,
        num_heads=4,
        ff_mult=4,
        dropout=0.1,
        memory_slots=64,
        memory_heads=4,
        memory_write_slots=4,
        memory_decay=0.99,
        memory_layer_interval=2,
    )
    model = MemoryLM(config)
    print(f"  Parameters: {model.num_parameters():,}")
    print(f"  Memory slots: {config.memory_slots}")

    # ── 4. Train ─────────────────────────────────────────────────────
    print("\n[4/5] Training (this will take a minute)...")
    dataset = prepare_dataset(text, tokenizer, seq_len=config.max_seq_len)
    print(f"  Samples: {len(dataset)}")

    train_cfg = TrainConfig(
        epochs=3,
        batch_size=8,
        learning_rate=3e-4,
        warmup_steps=20,
        log_every=20,
        save_every=0,  # skip checkpoints in demo
        save_dir="demo_checkpoints",
    )
    trainer = Trainer(model, dataset, train_cfg)
    metrics = trainer.train()

    # ── 5. Generate with memory ──────────────────────────────────────
    print("\n[5/5] Generating text with persistent memory...\n")
    model.eval()
    model.reset_memory()

    prompts = [
        "The transformer architecture",
        "MemoryLM is unique because",
        "In the research lab",
        "The memory bank stores",
    ]

    for i, prompt in enumerate(prompts, 1):
        ids = tokenizer.encode(prompt, add_special=False)
        input_ids = torch.tensor([ids], dtype=torch.long)

        if torch.cuda.is_available():
            input_ids = input_ids.cuda()

        output_ids = model.generate(
            input_ids,
            max_new_tokens=100,
            temperature=0.7,
            top_k=40,
        )

        # Write to memory after generation
        with torch.no_grad():
            truncated = output_ids[:, :config.max_seq_len]
            model(truncated, update_memory=True)

        generated = tokenizer.decode(output_ids[0].tolist(), skip_special=True)
        print(f"  Prompt {i}: \"{prompt}\"")
        print(f"  Output : {generated[:200]}")
        print()

    # Memory stats
    mb = model.memory_bank
    print(f"  Memory stats after {len(prompts)} turns:")
    print(f"    Avg age: {mb.ages.mean().item():.4f}")
    print(f"    Min age: {mb.ages.min().item():.4f}")
    print(f"    Max age: {mb.ages.max().item():.4f}")

    print(f"\n{'='*60}")
    print(f"  Demo complete!")
    print(f"  Final training loss: {metrics['final_loss']:.4f}")
    print(f"  Total training time: {metrics['elapsed']:.1f}s")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
