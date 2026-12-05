"""Shared 3D MRI preprocessing for downstream 3D-BrainFound tasks."""

from pathlib import Path

import numpy as np
import torch

from brainfound.imageio.simpleitk_reader_writer import SimpleITKIO
from brainfound.preprocessing.cropping.cropping import crop_to_nonzero
from brainfound.preprocessing.preprocessors.normalize import normalize_arr


def preprocess_mri(
    image_path: str | Path,
    target_shape: tuple[int, int, int] = (192, 192, 160),
) -> torch.Tensor:
    """Load, crop, normalize and pad a 1 mm isotropic MRI.

    Output ordering: [C, Z, Y, X].
    No anatomical resizing or interpolation is performed.
    """

    image_path = Path(image_path)

    if not image_path.is_file():
        raise FileNotFoundError(image_path)

    target_shape = np.asarray(target_shape, dtype=int)

    if target_shape.shape != (3,) or np.any(target_shape <= 0):
        raise ValueError("Invalid target shape.")

    reader = SimpleITKIO()

    data, properties = reader.read_images(
        [str(image_path)]
    )

    if data.ndim != 4 or data.shape[0] != 1:
        raise ValueError(f"Unexpected MRI shape: {data.shape}")

    if not np.allclose(
        properties["spacing"], [1, 1, 1], atol=1e-4
    ):
        raise ValueError(
            f"Unexpected spacing: {properties['spacing']}"
        )

    if not np.isfinite(data).all():
        raise ValueError(f"Nonfinite MRI: {image_path}")

    if not np.any(data):
        raise ValueError(f"Empty MRI: {image_path}")

    # Reuse original 3D-BrainFound foreground cropping.
    data, masks, _ = crop_to_nonzero(data)

    if data.std() <= 1e-8:
        raise ValueError(f"Constant MRI: {image_path}")

    # Match the original onemmiso preprocessing plan.
    data = normalize_arr(
        data=data,
        non_zero_mask=masks[0],
        normalization_schemes=["ZScoreNormalization"],
        use_mask_for_norm=[False],
    )

    # Pad only after normalization.
    spatial_shape = np.asarray(data.shape[1:])
    difference = target_shape - spatial_shape

    if np.any(difference < 0):
        raise ValueError(
            f"MRI shape {spatial_shape.tolist()} exceeds "
            f"target {target_shape.tolist()}."
        )

    before = difference // 2
    after = difference - before

    padding = [(0, 0)] + [
        (int(left), int(right))
        for left, right in zip(before, after)
    ]

    data = np.pad(
        data,
        padding,
        mode="constant",
        constant_values=0,
    )

    data = np.ascontiguousarray(
        data, dtype=np.float32
    )

    if not np.isfinite(data).all():
        raise ValueError("Nonfinite preprocessed MRI.")

    expected_shape = (1, *target_shape.tolist())

    if data.shape != expected_shape:
        raise RuntimeError(
            f"Expected {expected_shape}, got {data.shape}"
        )

    return torch.from_numpy(data)
