"""3D-BrainFound vision transformer backbone."""

from collections.abc import Mapping

from .vit3d import ViT3D, ViT3DConfig


BACKBONE_NAMES = ("vit3d",)


def build_backbone(name="vit3d", config=None):
    """Construct the 3D-BrainFound encoder."""

    if name.lower().strip() not in BACKBONE_NAMES:
        raise ValueError(f"Unsupported backbone: {name}")

    if config is not None and not isinstance(config, Mapping):
        raise TypeError("Configuration must be a mapping.")

    cfg = dict(config or {})

    if "params" in cfg:
        cfg = dict(cfg["params"])

    cfg.pop("name", None)

    return ViT3D(ViT3DConfig(**cfg))


__all__ = [
    "BACKBONE_NAMES",
    "ViT3D",
    "ViT3DConfig",
    "build_backbone",
]
