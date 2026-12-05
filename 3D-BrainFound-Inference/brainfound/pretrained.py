"""Public interface for loading pretrained 3D-BrainFound encoders."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from brainfound.backbones import build_backbone


def get_model_config() -> dict:
    """Return the original pretrained ViT-3D configuration."""

    return {
        "name": "vit3d",
        "params": {
            "input_channels": 1,
            "input_shape": [160, 160, 160],
            "patch_size": [8, 8, 8],
            "embed_dim": 720,
            "depth": 16,
            "num_heads": 10,
            "mlp_ratio": 2.6666666666666665,
            "drop_path_rate": 0.2,
            "patch_drop_rate": 0.0,
            "proj_drop_rate": 0.0,
            "attn_drop_rate": 0.0,
            "init_values": 0.1,
            "scale_attn_inner": True,
            "use_abs_pos_emb": True,
            "use_rot_pos_emb": True,
            "num_register_tokens": 0,
        },
    }


def create_model() -> nn.Module:
    """Construct the original 3D-BrainFound encoder."""

    return build_backbone(
        name="vit3d",
        config=get_model_config(),
    )


def load_pretrained(
    checkpoint: str | Path,
    device: str | torch.device = "cpu",
    freeze: bool = False,
) -> nn.Module:
    """Load a pretrained 3D-BrainFound encoder.

    Parameters
    ----------
    checkpoint:
        Path to an exported EMA teacher backbone checkpoint.

    device:
        Target device, such as "cpu" or "cuda".

    freeze:
        If True, disable gradients for all encoder parameters.

    Returns
    -------
    nn.Module
        Pretrained encoder in evaluation mode.
    """

    checkpoint = Path(checkpoint).expanduser()

    if not checkpoint.is_file():
        raise FileNotFoundError(
            f"Pretrained checkpoint not found: {checkpoint}"
        )

    state = torch.load(
        checkpoint,
        map_location="cpu",
        weights_only=True,
    )

    model = create_model()

    model.load_state_dict(
        state,
        strict=True,
    )

    if freeze:
        model.requires_grad_(False)

    model = model.to(device)
    model.eval()

    return model
