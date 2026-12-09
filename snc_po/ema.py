"""Float32 Exponential Moving Average (EMA) shadow weights for U-Net fine-tuning."""
from __future__ import annotations

from contextlib import contextmanager

import torch


class ModelEMA:
    """Float32 EMA shadow copy of U-Net parameters (rank-0 only, zero DDP overhead)."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.995, warmup: bool = True):
        if not (0.0 <= decay < 1.0):
            raise ValueError(f"EMA decay must be in [0, 1), got {decay}")
        self.decay = float(decay)
        self.warmup = bool(warmup)
        self.updates = 0
        self.shadow: dict[str, torch.Tensor] = {
            name: param.detach().float().clone()
            for name, param in model.named_parameters()
            if param.requires_grad
        }

    def effective_decay(self) -> float:
        if not self.warmup:
            return self.decay
        # Standard diffusers warmup: ramps smoothly from 0.18 at step 1 up to self.decay without cold-start lag.
        return min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> float:
        self.updates += 1
        d = self.effective_decay()
        one_minus_d = 1.0 - d
        for name, param in model.named_parameters():
            if name in self.shadow:
                self.shadow[name].mul_(d).add_(param.detach().float(), alpha=one_minus_d)
        return d

    @contextmanager
    def apply_to(self, model: torch.nn.Module):
        """Temporarily load EMA weights into `model`, restoring live weights cleanly on exit."""
        backup: dict[str, torch.Tensor] = {}
        with torch.no_grad():
            for name, param in model.named_parameters():
                if name in self.shadow:
                    backup[name] = param.detach().clone()
                    param.copy_(self.shadow[name].to(device=param.device, dtype=param.dtype))
        try:
            yield
        finally:
            with torch.no_grad():
                for name, param in model.named_parameters():
                    if name in backup:
                        param.copy_(backup[name])
