"""Validate dynamic-resolution 3D-BrainFound inference."""

from __future__ import annotations

import gc
import time
from pathlib import Path
from math import prod

import torch

from brainfound import load_pretrained


ROOT = Path(__file__).resolve().parents[1]

DEVICE = torch.device("cuda:0")

RESOLUTIONS = [
    (96, 96, 96),
    (128, 128, 128),
    (160, 160, 160),
    (192, 192, 192),
    (128, 160, 192),
    (160, 192, 160),
]


def test_resolution(model, resolution):

    w, h, d = resolution

    grid = (w // 8, h // 8, d // 8)

    gw, gh, gd = grid

    num_tokens = prod(grid)

    print("\n" + "=" * 65)
    print("Input resolution:", resolution)
    print("Expected patch grid:", grid)
    print("Expected tokens:", num_tokens)

    x = torch.randn(
        1, 1, w, h, d,
        device=DEVICE,
        dtype=torch.float32,
    )

    for precision in ["fp32", "bf16"]:

        print(f"\n===== {precision.upper()} =====")

        with torch.inference_mode():

            with torch.autocast(
                device_type="cuda",
                dtype=torch.bfloat16,
                enabled=(precision == "bf16"),
            ):

                warmup = model.forward_pooled(x)

                torch.cuda.synchronize()

                del warmup

                torch.cuda.reset_peak_memory_stats()

                start = time.perf_counter()

                tokens, indices = model.forward_tokens(x)

                torch.cuda.synchronize()

                elapsed = time.perf_counter() - start

                peak_memory = (
                    torch.cuda.max_memory_allocated()
                    / 1024**3
                )

                features = model.forward_features(x)

                pooled = model.forward_pooled(x)

                assert indices is None

                assert tokens.shape == (
                    1, num_tokens, 720
                ), tokens.shape

                assert features.shape == (
                    1, 720, gw, gh, gd
                ), features.shape

                assert pooled.shape == (
                    1, 720
                ), pooled.shape

                for name, output in [
                    ("tokens", tokens),
                    ("features", features),
                    ("pooled", pooled),
                ]:

                    assert torch.isfinite(
                        output
                    ).all().item(), name

                # Preserve the original (h, w, d)
                # token flattening convention.
                reconstructed = (
                    tokens.reshape(
                        1, gh, gw, gd, 720
                    )
                    .permute(0, 4, 2, 1, 3)
                )

                torch.testing.assert_close(
                    reconstructed,
                    features,
                )

                expected_pooled = (
                    model.adaptive_pool(features)
                    .flatten(1)
                )

                torch.testing.assert_close(
                    pooled,
                    expected_pooled,
                )

                print("Tokens:", tuple(tokens.shape))
                print("Features:", tuple(features.shape))
                print("Pooled:", tuple(pooled.shape))
                print("Output dtype:", tokens.dtype)

                print(
                    f"Token forward time: "
                    f"{elapsed * 1000:.2f} ms"
                )

                print(
                    f"Peak allocated memory: "
                    f"{peak_memory:.3f} GiB"
                )

                print("Finite outputs: PASSED")
                print("Spatial ordering: PASSED")
                print("Pooling consistency: PASSED")

                del tokens, features, pooled
                del reconstructed, expected_pooled
                del indices

        gc.collect()
        torch.cuda.empty_cache()

        print(f"{precision.upper()}: PASSED")

    del x

    print("RESOLUTION TEST: PASSED")


def main():

    assert torch.cuda.is_available()

    torch.manual_seed(12345)
    torch.cuda.manual_seed_all(12345)

    print("GPU:", torch.cuda.get_device_name(0))

    for variant in ["final", "best"]:

        print("\n" + "#" * 65)
        print("CHECKPOINT:", variant.upper())
        print("#" * 65)

        model = load_pretrained(
            checkpoint=(
                ROOT / "weights"
                / f"brainfound_vit3d_medium_{variant}.pth"
            ),
            device=DEVICE,
            freeze=True,
        )

        for resolution in RESOLUTIONS:

            test_resolution(
                model,
                resolution,
            )

        del model
        gc.collect()
        torch.cuda.empty_cache()

    print("\nALL DYNAMIC RESOLUTION TESTS PASSED")


if __name__ == "__main__":
    main()
