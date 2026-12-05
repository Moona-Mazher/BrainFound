"""Verify the standalone MRI preprocessing interface."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import SimpleITK as sitk
import torch

from brainfound import load_pretrained
from downstream.common.preprocessing import preprocess_mri


def main():

    rng = np.random.default_rng(12345)

    volume = np.zeros(
        (160, 192, 192),
        dtype=np.float32,
    )

    volume[10:-10, 12:-12, 12:-12] = rng.uniform(
        50,
        150,
        size=(140, 168, 168),
    )

    with TemporaryDirectory() as directory:

        path = Path(directory) / "synthetic_mri.nii.gz"

        image = sitk.GetImageFromArray(volume)
        image.SetSpacing((1.0, 1.0, 1.0))

        sitk.WriteImage(image, str(path))

        tensor = preprocess_mri(
            path,
            target_shape=(160, 192, 192),
        )

        assert tensor.shape == (1, 160, 192, 192)
        assert tensor.dtype == torch.float32
        assert torch.isfinite(tensor).all()

        print("Preprocessed MRI:", tuple(tensor.shape))
        print("Data type:", tensor.dtype)

        device = "cuda" if torch.cuda.is_available() else "cpu"

        model = load_pretrained(
            checkpoint="weights/brainfound_vit3d_medium_final.pth",
            device=device,
            freeze=True,
        )

        x = tensor.unsqueeze(0).to(device)

        with torch.inference_mode():

            embedding = model.forward_pooled(x)
            tokens, _ = model.forward_tokens(x)
            features = model.forward_features(x)

        assert embedding.shape == (1, 720)
        assert tokens.shape == (1, 11520, 720)
        assert features.shape == (1, 720, 20, 24, 24)

        assert torch.isfinite(embedding).all()
        assert torch.isfinite(tokens).all()
        assert torch.isfinite(features).all()

        print("Global embedding:", tuple(embedding.shape))
        print("Patch tokens:", tuple(tokens.shape))
        print("Spatial features:", tuple(features.shape))

    print("\nMRI PREPROCESSING TEST PASSED")


if __name__ == "__main__":
    main()
