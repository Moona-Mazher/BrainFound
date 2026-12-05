"""3D-BrainFound: self-supervised foundation model for brain MRI."""

from .backbones import ViT3D, ViT3DConfig, build_backbone
from .methods import DINOv2, DINOv2Config, build_method

__version__ = "0.1.0"

__all__ = [
    "ViT3D",
    "ViT3DConfig",
    "build_backbone",
    "DINOv2",
    "DINOv2Config",
    "build_method",
]

# Public pretrained encoder interface.
from .pretrained import (
    create_model,
    get_model_config,
    load_pretrained,
)

__all__ += [
    "create_model",
    "get_model_config",
    "load_pretrained",
]
