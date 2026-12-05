"""Configuration utilities for 3D-BrainFound."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


CONFIG_ROOT = Path(__file__).resolve().parent.parent / "configs"


def load_yaml(path: str | Path) -> dict[str, Any]:
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Configuration file not found: {path}"
        )

    with path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if config is None:
        return {}

    if not isinstance(config, dict):
        raise TypeError(
            f"Top-level YAML object must be a mapping: {path}"
        )

    return config


def load_backbone_config(
    name: str,
) -> dict[str, Any]:
    return load_yaml(
        CONFIG_ROOT / "backbones" / f"{name}.yaml"
    )


def load_method_config(
    name: str,
) -> dict[str, Any]:
    return load_yaml(
        CONFIG_ROOT / "methods" / f"{name}.yaml"
    )


def load_training_config(
    name: str = "default",
) -> dict[str, Any]:
    """Load a named training configuration."""
    return load_yaml(
        CONFIG_ROOT / "training" / f"{name}.yaml"
    )


def load_data_config() -> dict[str, Any]:
    return load_yaml(
        CONFIG_ROOT / "data" / "brainfound.yaml"
    )


def load_experiment_config(
    backbone: str,
    method: str,
) -> dict[str, Any]:
    """Compose the four independent 3D-BrainFound config groups."""

    return {
        "backbone": load_backbone_config(backbone),
        "method": load_method_config(method),
        "training": load_training_config(),
        "data": load_data_config(),
    }
