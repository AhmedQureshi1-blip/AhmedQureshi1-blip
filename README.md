# MemoryLM

**A transformer language model with Persistent Neural Memory.**

MemoryLM is a small GPT-style language model built from scratch in PyTorch with a genuinely unique architectural feature: a **Persistent Neural Memory Bank** that allows the model to store, retrieve, and accumulate knowledge across conversations.

## What Makes MemoryLM Unique

No mainstream LLM has persistent, learnable memory built into its architecture. Here's what sets MemoryLM apart:

| Feature | Standard LLMs | RAG Systems | **MemoryLM** |
|---------|--------------|-------------|-------------|
| Cross-conversation memory | ❌ | Partial (external DB) | ✅ Built-in |
| End-to-end learnable | ✅ | ❌ (retrieval is separate) | ✅ |
| Age-based memory decay | ❌ | ❌ | ✅ |
| Gated memory attention | ❌ | ❌ | ✅ |
| Zero external dependencies | ✅ | ❌ (needs vector DB) | ✅ |

### Architecture

```
Input Tokens
     │
     ▼
┌─────────────────────┐
│  Token + Position   │
│    Embeddings       │
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐     ┌──────────────────┐
│  Transformer Block  │◄────│  Memory Bank     │
│  ├─ Self-Attention  │     │  ├─ Keys [S, D]  │
│  ├─ Memory Read ◄───┼─────│  ├─ Values [S,D] │
│  │   (gated cross-  │     │  └─ Ages [S]     │
│  │    attention)     │     └──────────────────┘
│  └─ SwiGLU FFN      │              ▲
└─────────┬───────────┘              │
          │  (× N layers)           │
          ▼                          │
┌─────────────────────┐              │
│  Memory Write Head  │──────────────┘
│  (compress & store)  │   writes new (key, value)
└─────────┬───────────┘   pairs into oldest slots
          │
          ▼
┌─────────────────────┐
│   LM Head (logits)  │
└─────────────────────┘
```

**Key components:**

1. **Memory Bank** — A fixed-capacity `(key, value)` store with age-based decay. Older, unused entries naturally fade.
2. **Memory Read Head** — Gated multi-head cross-attention that lets each transformer layer attend over stored memories. A learned gate (initialized near zero) controls reliance on memory vs. context.
3. **Memory Write Head** — Compresses hidden states into summary `(key, value)` pairs and writes them to the bank, overwriting the oldest slots.

## Quick Start

### Install

```bash
pip install -r requirements.txt
```

### Run the Demo (Train + Generate)

```bash
# Generate demo training data
python -m scripts.generate_demo_data --output data/corpus.txt

# Run the full demo (train + generate with memory)
python -m scripts.demo
```

### Train on Your Own Data

```bash
# Using a config file
python -m scripts.train --config configs/small.json --data your_data.txt

# Or with CLI arguments
python -m scripts.train \
    --data your_data.txt \
    --epochs 10 \
    --batch-size 16 \
    --lr 3e-4 \
    --seq-len 256 \
    --save-dir checkpoints
```

### Interactive Chat

```bash
python -m memorylm.chat \
    --checkpoint checkpoints/final.pt \
    --tokenizer checkpoints/tokenizer.json
```

Chat commands:
- `/memory` — Show memory statistics
- `/reset` — Clear persistent memory
- `/quit` — Exit

## Project Structure

```
MemoryLM/
├── memorylm/
│   ├── __init__.py
│   ├── model.py          # Full MemoryLM architecture
│   ├── memory.py         # Memory Bank, Read/Write heads
│   ├── tokenizer.py      # Character-level & BPE tokenizers
│   ├── dataset.py        # Text dataset utilities
│   ├── trainer.py        # Training loop with LR scheduling
│   └── chat.py           # Interactive chat interface
├── scripts/
│   ├── train.py           # Training entry point
│   ├── demo.py            # End-to-end demo
│   └── generate_demo_data.py  # Demo corpus generator
├── configs/
│   ├── small.json         # ~10M param config
│   └── tiny.json          # ~2M param config (fast demo)
├── requirements.txt
├── setup.py
└── README.md
```

## Model Configurations

| Config | Params | Layers | Dim | Heads | Memory Slots | Use Case |
|--------|--------|--------|-----|-------|-------------|----------|
| `tiny.json` | ~2M | 4 | 128 | 4 | 64 | Quick demos, testing |
| `small.json` | ~10M | 6 | 256 | 8 | 128 | Serious training |

## How Persistent Memory Works

1. **During forward pass**: Every other transformer layer has a Memory Read Head that cross-attends over the Memory Bank. This lets the model incorporate stored knowledge.

2. **After forward pass**: The Memory Write Head compresses the final hidden states into 4 summary (key, value) pairs and writes them into the bank's oldest slots.

3. **Age decay**: Every write step decays all slot ages by 0.99×. Slots that haven't been refreshed gradually lose influence during reads.

4. **Across conversations**: The Memory Bank is a persistent buffer (not a parameter). It accumulates information across multiple `forward()` calls, giving the model genuine cross-conversation memory.

## Requirements

- Python ≥ 3.9
- PyTorch ≥ 2.0

No other dependencies required.

## License

MIT
