"""Training component builders for 3D-BrainFound."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from brainfound.training.schedulers import (
    PolyLRScheduler,
    WarmupCosineScheduler,
)
from brainfound.training.trainer import TrainerConfig


def split_training_config(
    config: dict[str, Any],
) -> tuple[TrainerConfig, dict[str, Any], dict[str, Any]]:
    """Split YAML training configuration into trainer/optimizer/scheduler."""

    cfg = dict(config)

    optimizer_cfg = dict(cfg.pop("optimizer", {}))
    scheduler_cfg = dict(cfg.pop("scheduler", {}))

    trainer_cfg = TrainerConfig(**cfg)

    return trainer_cfg, optimizer_cfg, scheduler_cfg


def build_optimizer(
    model: nn.Module,
    config: dict[str, Any],
) -> torch.optim.Optimizer:
    """Build optimizer from configuration."""

    cfg = dict(config)
    name = str(cfg.pop("name", "adamw")).lower()

    parameters = [
        p for p in model.parameters()
        if p.requires_grad
    ]

    if not parameters:
        raise ValueError(
            "Model has no trainable parameters."
        )

    if name == "adamw":
        betas = cfg.pop("betas", (0.9, 0.95))
        return torch.optim.AdamW(
            parameters,
            betas=tuple(float(x) for x in betas),
            **cfg,
        )

    if name == "adam":
        betas = cfg.pop("betas", (0.9, 0.999))
        return torch.optim.Adam(
            parameters,
            betas=tuple(float(x) for x in betas),
            **cfg,
        )

    if name == "sgd":
        return torch.optim.SGD(
            parameters,
            **cfg,
        )

    raise ValueError(
        f"Unknown optimizer {name!r}."
    )


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    config: dict[str, Any],
    *,
    epochs: int,
):
    """Build the current epoch-indexed 3D-BrainFound LR scheduler."""

    if not config:
        return None

    cfg = dict(config)
    name = str(cfg.pop("name", "none")).lower()

    if name in {"none", "null"}:
        return None

    if name == "warmup_cosine":
        warmup_epochs = int(
            cfg.pop("warmup_epochs", 0)
        )

        if warmup_epochs >= epochs:
            raise ValueError(
                "warmup_epochs must be smaller than epochs."
            )

        peak_lr = float(
            cfg.pop(
                "peak_lr",
                optimizer.param_groups[0]["lr"],
            )
        )

        start_lr = float(
            cfg.pop("start_lr", 0.0)
        )

        final_lr = float(
            cfg.pop("final_lr", 0.0)
        )

        if cfg:
            raise ValueError(
                "Unknown warmup_cosine options: "
                f"{sorted(cfg)}"
            )

        return WarmupCosineScheduler(
            optimizer=optimizer,
            warmup_steps=warmup_epochs,
            total_steps=epochs,
            start_lr=start_lr,
            peak_lr=peak_lr,
            final_lr=final_lr,
        )

    if name == "poly":
        initial_lr = float(
            cfg.pop(
                "initial_lr",
                optimizer.param_groups[0]["lr"],
            )
        )

        exponent = float(
            cfg.pop("exponent", 0.9)
        )

        if cfg:
            raise ValueError(
                f"Unknown poly options: {sorted(cfg)}"
            )

        return PolyLRScheduler(
            optimizer=optimizer,
            initial_lr=initial_lr,
            max_steps=epochs,
            exponent=exponent,
        )

    raise ValueError(
        f"Unknown scheduler {name!r}."
    )
