"""
Interactive chat / inference interface for MemoryLM.

This is where the *persistent memory* truly shines — the model
remembers context across conversations (turns), unlike any standard LLM.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

import torch

from .model import MemoryLM, MemoryLMConfig
from .tokenizer import CharTokenizer, BPETokenizer


def load_model(
    checkpoint_path: str,
    device: str = "auto",
) -> tuple[MemoryLM, torch.device]:
    """Load a trained MemoryLM from a checkpoint."""
    if device == "auto":
        if torch.cuda.is_available():
            dev = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            dev = torch.device("mps")
        else:
            dev = torch.device("cpu")
    else:
        dev = torch.device(device)

    ckpt = torch.load(checkpoint_path, map_location=dev, weights_only=False)
    config = ckpt["config"]
    model = MemoryLM(config)
    model.load_state_dict(ckpt["model_state"])
    model.to(dev)
    model.eval()
    return model, dev


def load_tokenizer(tokenizer_path: str):
    """Load a saved tokenizer (auto-detect type from file contents)."""
    import json
    data = json.loads(Path(tokenizer_path).read_text())
    if "merges" in data:
        return BPETokenizer.load(tokenizer_path)
    return CharTokenizer.load(tokenizer_path)


class MemoryChat:
    """Interactive chat session with persistent memory.

    The memory bank accumulates information across turns, so the model
    can reference things mentioned earlier in the conversation — even
    after the context window has slid past them.
    """

    def __init__(
        self,
        model: MemoryLM,
        tokenizer,
        device: torch.device,
        max_new_tokens: int = 200,
        temperature: float = 0.8,
        top_k: int = 50,
        top_p: float = 0.9,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_k = top_k
        self.top_p = top_p
        self.turn_count = 0

    def respond(self, user_input: str) -> str:
        """Generate a response, updating the persistent memory."""
        self.turn_count += 1

        prompt = f"User: {user_input}\nAssistant:"
        ids = self.tokenizer.encode(prompt, add_special=False)
        input_ids = torch.tensor([ids], dtype=torch.long, device=self.device)

        # Generate — the model reads from its persistent memory here
        output_ids = self.model.generate(
            input_ids,
            max_new_tokens=self.max_new_tokens,
            temperature=self.temperature,
            top_k=self.top_k,
            top_p=self.top_p,
        )

        # Write the full conversation turn into memory
        with torch.no_grad():
            full_ids = output_ids[:, :self.model.config.max_seq_len]
            self.model(full_ids, update_memory=True)

        generated = output_ids[0, len(ids):].tolist()
        response = self.tokenizer.decode(generated, skip_special=True)

        # Trim at newline boundaries for cleaner output
        for stop in ["\nUser:", "\n\n"]:
            if stop in response:
                response = response[:response.index(stop)]

        return response.strip()

    def get_memory_stats(self) -> dict:
        """Return stats about the current memory state."""
        mb = self.model.memory_bank
        return {
            "num_slots": mb.num_slots,
            "avg_age": mb.ages.mean().item(),
            "min_age": mb.ages.min().item(),
            "max_age": mb.ages.max().item(),
            "turns": self.turn_count,
        }

    def reset_memory(self) -> None:
        """Clear the persistent memory (start fresh)."""
        self.model.reset_memory()
        self.turn_count = 0


def interactive_chat(
    checkpoint_path: str,
    tokenizer_path: str,
    device: str = "auto",
    max_new_tokens: int = 200,
    temperature: float = 0.8,
) -> None:
    """Launch an interactive terminal chat session."""
    print("Loading MemoryLM...")
    model, dev = load_model(checkpoint_path, device)
    tokenizer = load_tokenizer(tokenizer_path)
    chat = MemoryChat(
        model, tokenizer, dev,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
    )

    print(f"\n{'='*60}")
    print(f"  MemoryLM Interactive Chat")
    print(f"  Model params : {model.num_parameters():,}")
    print(f"  Memory slots : {model.config.memory_slots}")
    print(f"  Device       : {dev}")
    print(f"  Commands     : /memory  /reset  /quit")
    print(f"{'='*60}\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue

        if user_input.lower() in ("/quit", "/exit", "quit", "exit"):
            print("Goodbye!")
            break

        if user_input.lower() == "/memory":
            stats = chat.get_memory_stats()
            print(f"  Memory: {stats['num_slots']} slots | "
                  f"avg age {stats['avg_age']:.4f} | "
                  f"turns {stats['turns']}")
            continue

        if user_input.lower() == "/reset":
            chat.reset_memory()
            print("  Memory cleared.")
            continue

        response = chat.respond(user_input)
        print(f"MemoryLM: {response}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="MemoryLM Chat")
    parser.add_argument("--checkpoint", required=True, help="Path to model checkpoint")
    parser.add_argument("--tokenizer", required=True, help="Path to tokenizer JSON")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.8)
    args = parser.parse_args()

    interactive_chat(
        args.checkpoint,
        args.tokenizer,
        device=args.device,
        max_new_tokens=args.max_tokens,
        temperature=args.temperature,
    )


if __name__ == "__main__":
    main()
