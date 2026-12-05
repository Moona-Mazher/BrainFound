"""3D multi-crop augmentation for DINOv2."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from brainfound.transforms.common import MRIAugmentation


def _tuple3(value: Sequence[int]) -> tuple[int, int, int]:
    value = tuple(int(v) for v in value)

    if len(value) != 3:
        raise ValueError(
            f"Expected three spatial dimensions, got {value}."
        )

    if any(v <= 0 for v in value):
        raise ValueError(
            f"Crop dimensions must be positive, got {value}."
        )

    return value


class DINOv2Transform3D:
    """Create global and local 3D views for DINOv2.

    Input:
        (B, C, D, H, W)

    Output:
        {
            "global_crops": list[np.ndarray],
            "local_crops": list[np.ndarray],
        }

    Each list element is a complete batch.
    """

    def __init__(
        self,
        global_crop_size: Sequence[int],
        local_crop_size: Sequence[int] | None = None,
        n_global_crops: int = 2,
        n_local_crops: int = 4,
        augment: bool = True,
        seed: int | None = None,
    ) -> None:
        self.global_crop_size = _tuple3(
            global_crop_size
        )

        if local_crop_size is None:
            # Keep local crops relative to the planned
            # training patch rather than hard-coding a size.
            local_crop_size = tuple(
                max(1, int(round(v * 0.5)))
                for v in self.global_crop_size
            )

        self.local_crop_size = _tuple3(
            local_crop_size
        )

        if n_global_crops < 2:
            raise ValueError(
                "DINOv2 requires at least two global crops."
            )

        if n_local_crops < 0:
            raise ValueError(
                "n_local_crops must be >= 0."
            )

        for local, global_ in zip(
            self.local_crop_size,
            self.global_crop_size,
        ):
            if local > global_:
                raise ValueError(
                    "local_crop_size cannot exceed "
                    "global_crop_size."
                )

        self.n_global_crops = int(n_global_crops)
        self.n_local_crops = int(n_local_crops)

        self.augmentation = MRIAugmentation(
            enabled=augment
        )

        self.rng = np.random.default_rng(seed)

    @staticmethod
    def _validate_input(data: np.ndarray) -> None:
        if data.ndim != 5:
            raise ValueError(
                "DINOv2Transform3D expects "
                "(B,C,D,H,W), got "
                f"{data.shape}."
            )

    def _random_crop(
        self,
        volume: np.ndarray,
        crop_size: tuple[int, int, int],
    ) -> np.ndarray:
        spatial_shape = volume.shape[1:]

        starts = []

        for size, crop in zip(
            spatial_shape,
            crop_size,
        ):
            if crop > size:
                raise ValueError(
                    f"Crop {crop_size} is larger than "
                    f"volume spatial shape {spatial_shape}."
                )

            max_start = size - crop

            starts.append(
                0
                if max_start == 0
                else int(
                    self.rng.integers(
                        0,
                        max_start + 1,
                    )
                )
            )

        d, h, w = starts
        cd, ch, cw = crop_size

        return volume[
            :,
            d:d + cd,
            h:h + ch,
            w:w + cw,
        ]

    def _make_view(
        self,
        data: np.ndarray,
        crop_size: tuple[int, int, int],
    ) -> np.ndarray:
        crops = [
            self._random_crop(volume, crop_size)
            for volume in data
        ]

        batch = np.stack(
            crops,
            axis=0,
        ).astype(np.float32, copy=False)

        # Each view receives an independent intensity
        # augmentation.
        batch = self.augmentation(batch)

        return np.ascontiguousarray(
            batch,
            dtype=np.float32,
        )

    def reseed_from_worker(self) -> None:
        """Create a private RNG from the worker-specific NumPy state."""
        worker_seed = int(
            np.random.randint(0, np.iinfo(np.uint32).max)
        )
        self.rng = np.random.default_rng(worker_seed)

    def __call__(
        self,
        data: np.ndarray,
    ) -> dict[str, list[np.ndarray]]:
        self._validate_input(data)

        global_crops = [
            self._make_view(
                data,
                self.global_crop_size,
            )
            for _ in range(self.n_global_crops)
        ]

        local_crops = [
            self._make_view(
                data,
                self.local_crop_size,
            )
            for _ in range(self.n_local_crops)
        ]

        return {
            "global_crops": global_crops,
            "local_crops": local_crops,
        }
