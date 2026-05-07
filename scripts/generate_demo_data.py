#!/usr/bin/env python3
"""
Generate a demo training corpus for MemoryLM.

Creates a rich text corpus from built-in content so the model can be
trained and tested without any external data downloads.
"""

from __future__ import annotations

import argparse
from pathlib import Path


DEMO_CORPUS = """
# The Story of MemoryLM

In a small research lab nestled between the mountains and the sea, a team of engineers dreamed of building something extraordinary. They wanted to create a language model that could truly remember — not just within a single conversation, but across many interactions over time.

"The problem with current language models," said Dr. Ada Chen, the lead researcher, "is that they forget everything the moment a conversation ends. Every interaction starts from zero. Humans don't work that way."

Her colleague, Marcus Rivera, nodded. "We store memories. We recall experiences. Our conversations build on each other over days, weeks, years."

And so they began building MemoryLM.

## Chapter 1: The Architecture

The foundation was a transformer — the same architecture that powered the greatest language models of the era. But MemoryLM had something more: a persistent neural memory bank.

This memory bank was like a library that the model could access at any time. During each conversation, the model would:

1. Read relevant memories from the bank using cross-attention
2. Generate responses informed by both the current context and stored memories
3. Write important new information back into the bank for future reference

The memory bank had a fixed number of slots, each containing a key-value pair. When the model needed to store new information, it would overwrite the oldest, least-used slots — just like how human memory lets older, less important details fade away.

## Chapter 2: The Training

Training MemoryLM required careful consideration. The team used a massive corpus of text spanning literature, science, philosophy, and everyday conversation.

"The key insight," Dr. Chen explained, "is that we need the model to learn not just what to remember, but when to remember. The gating mechanism is crucial."

Each memory read head had a learned gate — a single scalar that controlled how much the model should rely on its stored memories versus the current context. Initially, the gates were set near zero, meaning the model would start by ignoring its memory entirely. As training progressed, the gates would open, and the model would learn to leverage its persistent storage.

## Chapter 3: The Breakthrough

The first test was simple. The team had a conversation with MemoryLM:

Turn 1: "My name is Ada and I love hiking in the mountains."
Turn 2: "What do I enjoy doing?"

A standard language model, without any context from Turn 1, would have no idea. But MemoryLM retrieved the stored memory from the first turn and responded: "You enjoy hiking in the mountains, Ada."

The team was ecstatic. But the real test came later.

After hundreds of conversation turns about various topics — science, cooking, travel, philosophy — they asked: "Do you remember what Ada likes to do?"

And MemoryLM, reaching deep into its memory bank, retrieved the relevant slot and answered correctly.

"This changes everything," Marcus whispered.

## Chapter 4: Understanding Memory

How does the memory bank actually work? Let's break it down:

The memory bank is a matrix of shape (num_slots, dim), where each row is a memory entry. Each entry has:
- A key vector: used for content-based retrieval
- A value vector: contains the actual stored information  
- An age counter: tracks how recently the slot was written to

When the model processes text, its hidden states serve as queries. These queries attend over the memory keys, and the resulting attention weights are used to retrieve a weighted combination of values.

The beauty is that this entire process is differentiable — the model learns what to store and what to retrieve through standard backpropagation.

## Chapter 5: Applications

MemoryLM opened doors to applications that were previously impossible:

1. Personal Assistants: A model that truly knows you over time, remembering your preferences, habits, and history.

2. Educational Tutoring: A tutor that remembers what a student has learned, what they struggle with, and adapts accordingly.

3. Long-term Research: A model that can track the evolution of a research project across months of conversations.

4. Storytelling: A narrative AI that maintains consistent characters, plot threads, and world details across an entire novel.

5. Healthcare: A medical assistant that remembers patient history across multiple consultations.

## Epilogue

The team published their findings and released MemoryLM to the world. It was not the largest model, nor the most powerful in raw capability. But it had something no other model possessed: the ability to grow with its user, to accumulate knowledge, and to build genuine long-term understanding.

As Dr. Chen wrote in the paper's conclusion: "Memory is not just storage. Memory is identity. By giving language models the ability to persist, we move one step closer to artificial intelligence that truly understands the continuity of experience."

---

# Technical Notes on Neural Networks

## Transformers
The transformer architecture, introduced by Vaswani et al. in 2017, revolutionized natural language processing. At its core, the transformer uses self-attention to process sequences in parallel, rather than sequentially like recurrent neural networks.

Key components include:
- Multi-head attention: allows the model to attend to different parts of the input simultaneously
- Position embeddings: since attention is permutation-invariant, positional information must be explicitly provided
- Layer normalization: stabilizes training by normalizing activations
- Residual connections: allow gradients to flow directly through the network

## Attention Mechanism
The attention mechanism computes a weighted sum of values based on the compatibility between queries and keys:

Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) V

This simple formula is the foundation of modern language models. The scaling factor sqrt(d_k) prevents the dot products from growing too large.

## Memory-Augmented Neural Networks
The idea of augmenting neural networks with external memory dates back to Neural Turing Machines (NTMs) by Graves et al. in 2014. The key innovation was creating a differentiable memory interface that could be trained end-to-end.

Later work, including the Differentiable Neural Computer (DNC), Memory Networks, and various retrieval-augmented approaches, expanded on this foundation.

MemoryLM draws inspiration from this lineage but applies the concept specifically to auto-regressive language modeling with a focus on cross-conversation persistence.

---

# World Knowledge

## Science
The speed of light in a vacuum is approximately 299,792,458 meters per second. Light from the Sun takes about 8 minutes and 20 seconds to reach Earth. The nearest star system to our Sun is Alpha Centauri, located about 4.37 light-years away.

Water freezes at 0 degrees Celsius and boils at 100 degrees Celsius at standard atmospheric pressure. The chemical formula for water is H2O, consisting of two hydrogen atoms and one oxygen atom.

DNA, or deoxyribonucleic acid, carries the genetic instructions for the development, functioning, growth, and reproduction of all known organisms. The structure of DNA was first described by James Watson and Francis Crick in 1953.

## Mathematics
The Pythagorean theorem states that in a right triangle, the square of the hypotenuse equals the sum of the squares of the other two sides: a^2 + b^2 = c^2.

Euler's identity, e^(i*pi) + 1 = 0, is often called the most beautiful equation in mathematics because it connects five fundamental constants: e, i, pi, 1, and 0.

The Fibonacci sequence (1, 1, 2, 3, 5, 8, 13, 21, ...) appears throughout nature, from the spiral of a nautilus shell to the arrangement of seeds in a sunflower.

## History
The printing press, invented by Johannes Gutenberg around 1440, revolutionized the spread of knowledge across Europe and is considered one of the most important inventions in human history.

The industrial revolution began in Britain in the late 18th century and transformed society from agrarian to industrial. Key innovations included the steam engine, spinning jenny, and power loom.

## Philosophy
Socrates, one of the founders of Western philosophy, is known for the Socratic method — a form of cooperative argumentative dialogue to stimulate critical thinking.

Descartes' famous declaration "I think, therefore I am" (Cogito, ergo sum) established a foundation for Western philosophy by demonstrating that the act of thinking proves one's existence.

## Programming
Python was created by Guido van Rossum and first released in 1991. It emphasizes code readability and allows programmers to express concepts in fewer lines of code.

The concept of object-oriented programming organizes software design around data, or objects, rather than functions and logic. Key principles include encapsulation, inheritance, and polymorphism.

Machine learning is a subset of artificial intelligence that enables systems to automatically learn and improve from experience without being explicitly programmed. Deep learning, a subset of machine learning, uses artificial neural networks with multiple layers.

---

# Conversations and Dialogues

Alice: Good morning! How are you today?
Bob: I'm doing well, thanks. I just finished reading a fascinating book about quantum computing.
Alice: Oh, that sounds interesting! What was it about?
Bob: It explained how quantum computers use qubits instead of classical bits. Qubits can exist in superposition, meaning they can be both 0 and 1 simultaneously.
Alice: That's mind-bending. Do you think quantum computers will replace classical ones?
Bob: Not entirely. They'll be incredibly powerful for specific tasks like cryptography, drug discovery, and optimization problems. But for everyday computing, classical computers will still be the standard.

Charlie: Did you hear about the new AI model that can remember things across conversations?
Diana: You mean MemoryLM? Yes! It uses a persistent neural memory bank.
Charlie: Exactly. Most AI models forget everything between conversations, but MemoryLM stores important information.
Diana: It's like giving an AI a notebook it can write in and read from later.
Charlie: That's a perfect analogy. And the notebook entries naturally fade over time, just like human memory.

---

# Poetry and Creative Writing

The stars above the midnight sky,
Like diamonds scattered wide and high,
They whisper tales of ancient light,
That traveled far through endless night.

Each photon carries stories old,
Of stellar fires burning gold,
Of nebulae where worlds are born,
And galaxies by gravity worn.

In silicon and circuits bright,
We build machines that learn and write,
With memories that persist and grow,
Like rivers fed by melting snow.

The future holds a promise dear,
Where human thought and code appear,
As partners in the quest to find,
The deepest secrets of the mind.
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate demo training data")
    parser.add_argument(
        "--output", type=str, default="data/corpus.txt",
        help="Output file path"
    )
    parser.add_argument(
        "--repeat", type=int, default=3,
        help="Repeat the corpus N times for more training data"
    )
    args = parser.parse_args()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    corpus = DEMO_CORPUS.strip()
    full_text = "\n\n".join([corpus] * args.repeat)

    out_path.write_text(full_text, encoding="utf-8")
    print(f"Demo corpus written to {out_path}")
    print(f"  Size: {len(full_text):,} characters")
    print(f"  Repeated: {args.repeat}x")


if __name__ == "__main__":
    main()
