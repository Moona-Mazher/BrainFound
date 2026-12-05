"""Self-supervised learning method for 3D-BrainFound."""

from collections.abc import Mapping

from torch import nn

from .dinov2 import DINOv2, DINOv2Config

METHOD_NAMES = ("dinov2",)


def build_method(
    name: str,
    backbone: nn.Module,
    config: Mapping | None = None,
) -> nn.Module:
    """Construct the original DINOv2 pretraining model."""

    name = name.lower().strip()

    if name not in METHOD_NAMES:
        raise ValueError(f"Unsupported SSL method: {name}")

    if config is not None and not isinstance(config, Mapping):
        raise TypeError("Configuration must be a mapping.")

    cfg = dict(config or {})

    if "params" in cfg:
        cfg = dict(cfg["params"])

    cfg.pop("name", None)

    return DINOv2(
        backbone,
        DINOv2Config(**cfg),
    )


__all__ = [
    "METHOD_NAMES",
    "DINOv2",
    "DINOv2Config",
    "build_method",
]
