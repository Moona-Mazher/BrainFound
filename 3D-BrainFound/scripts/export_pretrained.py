"""Export the pretrained 3D-BrainFound EMA teacher encoder."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
import yaml

from brainfound.backbones import build_backbone


ROOT = Path(__file__).resolve().parents[1]

TEACHER_PREFIX = "teacher.model.adapter.backbone."

BACKBONE_CONFIG = (
    ROOT / "configs/backbones/vit3d_medium.yaml"
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as stream:
        for chunk in iter(
            lambda: stream.read(8 * 1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )

    args = parser.parse_args()

    source = args.checkpoint.resolve()
    output = args.output.resolve()

    if not output.is_relative_to(ROOT / "weights"):
        raise ValueError(
            "Export must be inside the standalone weights directory."
        )

    if output.exists():
        raise FileExistsError(output)

    print("Source checkpoint:", source)

    # Load only trusted, locally generated training checkpoints.
    checkpoint = torch.load(
        source,
        map_location="cpu",
        weights_only=False,
        mmap=True,
    )

    state = checkpoint["model_state"]

    encoder_state = {}

    for key, value in state.items():

        if key.startswith("module."):
            key = key[7:]

        if key.startswith(TEACHER_PREFIX):

            new_key = key[len(TEACHER_PREFIX):]

            if new_key in encoder_state:
                raise RuntimeError(
                    f"Duplicate encoder key: {new_key}"
                )

            encoder_state[new_key] = (
                value.detach().cpu().clone()
            )

    if len(encoder_state) != 373:
        raise RuntimeError(
            f"Unexpected tensor count: {len(encoder_state)}"
        )

    state_elements = sum(
        value.numel()
        for value in encoder_state.values()
    )

    if state_elements != 105924720:
        raise RuntimeError(
            f"Unexpected state size: {state_elements}"
        )

    print("Encoder tensors:", len(encoder_state))
    print("State elements:", state_elements)

    for key, value in encoder_state.items():

        if value.is_floating_point():
            if not torch.isfinite(value).all().item():
                raise RuntimeError(
                    f"Non-finite weights: {key}"
                )

    print("Finite tensor check: PASSED")

    with BACKBONE_CONFIG.open() as stream:
        config = yaml.safe_load(stream)

    print("Backbone configuration:")
    print(config)

    model = build_backbone(
        name="vit3d",
        config=config,
    )

    result = model.load_state_dict(
        encoder_state,
        strict=True,
    )

    print("Strict loading:", result)

    parameter_count = sum(
        p.numel() for p in model.parameters()
    )

    print("Encoder parameters:", parameter_count)

    model.eval()

    for key, value in model.state_dict().items():

        original = encoder_state[key]

        if value.dtype != original.dtype:
            raise RuntimeError(
                f"Data type mismatch: {key}"
            )

        if not torch.equal(value.cpu(), original):
            raise RuntimeError(
                f"Loaded tensor mismatch: {key}"
            )

    print("Loaded tensor equality: PASSED")

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = output.with_suffix(
        output.suffix + ".tmp"
    )

    torch.save(encoder_state, temporary)

    reloaded = torch.load(
        temporary,
        map_location="cpu",
        weights_only=True,
        mmap=True,
    )

    if set(reloaded) != set(encoder_state):
        raise RuntimeError(
            "Exported state keys differ."
        )

    for key, original in encoder_state.items():

        if reloaded[key].dtype != original.dtype:
            raise RuntimeError(
                f"Exported dtype mismatch: {key}"
            )

        if not torch.equal(reloaded[key], original):
            raise RuntimeError(
                f"Exported tensor mismatch: {key}"
            )

    del reloaded

    temporary.replace(output)

    print("Exported tensor equality: PASSED")

    metadata = {
        "model": "3D-BrainFound",
        "method": "dinov2",
        "backbone": "vit3d_medium",
        "network": "ema_teacher_backbone",
        "source_checkpoint": source.name,
        "source_checkpoint_sha256": sha256_file(source),
        "epoch": checkpoint.get("epoch"),
        "global_step": checkpoint.get("global_step"),
        "best_val_loss": checkpoint.get("best_val_loss"),
        "parameter_count": parameter_count,
        "state_tensor_count": len(encoder_state),
        "state_elements": state_elements,
        "backbone_config": config,
        "scheduler_state": checkpoint.get(
            "scheduler_state"
        ),
        "weights_file": output.name,
        "weights_sha256": sha256_file(output),
        "weights_size_bytes": output.stat().st_size,
        "strict_loading_verified": True,
        "tensor_equality_verified": True,
    }

    metadata_path = output.with_suffix(".json")

    metadata_path.write_text(
        json.dumps(metadata, indent=2) + "\n"
    )

    print("\n===== EXPORT COMPLETED =====")
    print("Weights:", output)
    print("Metadata:", metadata_path)
    print(
        "Size (MB):",
        output.stat().st_size / 1e6,
    )
    print("SHA256:", metadata["weights_sha256"])


if __name__ == "__main__":
    main()
