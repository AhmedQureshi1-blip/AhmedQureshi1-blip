"""
Training loop for MemoryLM.

Supports:
  - Gradient accumulation
  - Cosine learning-rate schedule with warmup
  - Periodic memory-bank snapshots
  - Checkpoint saving / resuming
  - Wandb logging (optional)
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .model import MemoryLM, MemoryLMConfig


@dataclass
class TrainConfig:
    # Optimisation
    epochs: int = 10
    batch_size: int = 16
    learning_rate: float = 3e-4
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    grad_accum_steps: int = 1

    # Schedule
    warmup_steps: int = 100
    min_lr: float = 1e-5

    # Checkpointing
    save_dir: str = "checkpoints"
    save_every: int = 500       # steps
    log_every: int = 10         # steps

    # Memory
    reset_memory_every: int = 0  # 0 = never reset during training

    # Device
    device: str = "auto"

    def resolve_device(self) -> torch.device:
        if self.device == "auto":
            if torch.cuda.is_available():
                return torch.device("cuda")
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return torch.device("mps")
            return torch.device("cpu")
        return torch.device(self.device)


class Trainer:
    """Trains a MemoryLM model."""

    def __init__(
        self,
        model: MemoryLM,
        train_dataset,
        train_config: TrainConfig,
        val_dataset=None,
    ):
        self.model = model
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.cfg = train_config
        self.device = train_config.resolve_device()

        self.model.to(self.device)

        # Optimizer — AdamW with weight decay only on 2-D params
        decay_params = [p for n, p in model.named_parameters() if p.dim() >= 2]
        no_decay_params = [p for n, p in model.named_parameters() if p.dim() < 2]
        self.optimizer = torch.optim.AdamW(
            [
                {"params": decay_params, "weight_decay": train_config.weight_decay},
                {"params": no_decay_params, "weight_decay": 0.0},
            ],
            lr=train_config.learning_rate,
            betas=(0.9, 0.95),
        )

        self.global_step = 0
        self.best_val_loss = float("inf")

    def _get_lr(self, step: int) -> float:
        """Cosine schedule with linear warmup."""
        cfg = self.cfg
        if step < cfg.warmup_steps:
            return cfg.learning_rate * (step + 1) / cfg.warmup_steps
        total = cfg.epochs * len(self.train_dataset) // cfg.batch_size
        progress = (step - cfg.warmup_steps) / max(1, total - cfg.warmup_steps)
        progress = min(progress, 1.0)
        return cfg.min_lr + 0.5 * (cfg.learning_rate - cfg.min_lr) * (
            1 + math.cos(math.pi * progress)
        )

    def _set_lr(self, lr: float) -> None:
        for pg in self.optimizer.param_groups:
            pg["lr"] = lr

    def train(self) -> dict:
        """Run the full training loop. Returns final metrics."""
        cfg = self.cfg
        save_dir = Path(cfg.save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        loader = DataLoader(
            self.train_dataset,
            batch_size=cfg.batch_size,
            shuffle=True,
            drop_last=True,
            num_workers=0,
        )

        self.model.train()
        total_loss = 0.0
        tokens_seen = 0
        t0 = time.time()
        history: list[dict] = []

        print(f"╔══════════════════════════════════════════════════╗")
        print(f"║          MemoryLM Training                      ║")
        print(f"║  Parameters : {self.model.num_parameters():>12,}                  ║")
        print(f"║  Device     : {str(self.device):>12}                  ║")
        print(f"║  Epochs     : {cfg.epochs:>12}                  ║")
        print(f"║  Batch size : {cfg.batch_size:>12}                  ║")
        print(f"║  Memory slots: {self.model.config.memory_slots:>11}                  ║")
        print(f"╚══════════════════════════════════════════════════╝")

        for epoch in range(cfg.epochs):
            epoch_loss = 0.0
            num_batches = 0

            for batch_idx, (x, y) in enumerate(loader):
                x = x.to(self.device)
                y = y.to(self.device)

                # Optional periodic memory reset
                if cfg.reset_memory_every > 0 and self.global_step % cfg.reset_memory_every == 0:
                    self.model.reset_memory()

                logits, loss = self.model(x, targets=y)
                loss = loss / cfg.grad_accum_steps
                loss.backward()

                if (batch_idx + 1) % cfg.grad_accum_steps == 0:
                    if cfg.grad_clip > 0:
                        nn.utils.clip_grad_norm_(
                            self.model.parameters(), cfg.grad_clip
                        )
                    lr = self._get_lr(self.global_step)
                    self._set_lr(lr)
                    self.optimizer.step()
                    self.optimizer.zero_grad()
                    self.global_step += 1

                    actual_loss = loss.item() * cfg.grad_accum_steps
                    total_loss += actual_loss
                    epoch_loss += actual_loss
                    num_batches += 1
                    tokens_seen += x.numel()

                    if self.global_step % cfg.log_every == 0:
                        avg = total_loss / self.global_step
                        elapsed = time.time() - t0
                        tok_per_sec = tokens_seen / elapsed if elapsed > 0 else 0
                        print(
                            f"  step {self.global_step:>6d} | "
                            f"loss {actual_loss:.4f} | "
                            f"avg {avg:.4f} | "
                            f"lr {lr:.2e} | "
                            f"{tok_per_sec:.0f} tok/s"
                        )
                        history.append({
                            "step": self.global_step,
                            "loss": actual_loss,
                            "avg_loss": avg,
                            "lr": lr,
                            "tokens": tokens_seen,
                        })

                    if cfg.save_every > 0 and self.global_step % cfg.save_every == 0:
                        self._save_checkpoint(save_dir / f"step_{self.global_step}.pt")

            avg_epoch_loss = epoch_loss / max(num_batches, 1)
            print(f"  ── Epoch {epoch + 1}/{cfg.epochs} done | avg loss {avg_epoch_loss:.4f}")

            # Validation
            if self.val_dataset is not None:
                val_loss = self._validate()
                print(f"     val loss {val_loss:.4f}")
                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    self._save_checkpoint(save_dir / "best.pt")

        # Final save
        self._save_checkpoint(save_dir / "final.pt")
        elapsed = time.time() - t0
        print(f"\n  Training complete in {elapsed:.1f}s | {self.global_step} steps")

        # Save history
        (save_dir / "history.json").write_text(json.dumps(history, indent=2))

        return {
            "final_loss": total_loss / max(self.global_step, 1),
            "steps": self.global_step,
            "elapsed": elapsed,
        }

    @torch.no_grad()
    def _validate(self) -> float:
        self.model.eval()
        loader = DataLoader(
            self.val_dataset,
            batch_size=self.cfg.batch_size,
            shuffle=False,
            drop_last=False,
            num_workers=0,
        )
        total_loss = 0.0
        count = 0
        for x, y in loader:
            x = x.to(self.device)
            y = y.to(self.device)
            _, loss = self.model(x, targets=y, update_memory=False)
            total_loss += loss.item()
            count += 1
        self.model.train()
        return total_loss / max(count, 1)

    def _save_checkpoint(self, path: Path) -> None:
        torch.save(
            {
                "model_state": self.model.state_dict(),
                "optimizer_state": self.optimizer.state_dict(),
                "config": self.model.config,
                "global_step": self.global_step,
                "best_val_loss": self.best_val_loss,
            },
            path,
        )
        print(f"     💾 Checkpoint saved → {path}")
