"""Validate pretrained 3D-BrainFound GPU inference."""

from __future__ import annotations

import gc
import time
from pathlib import Path

import torch

from brainfound import load_pretrained


ROOT = Path(__file__).resolve().parents[1]
DEVICE = torch.device("cuda:0")


def check_output(name, output, expected_shape):

    assert tuple(output.shape) == expected_shape, (
        name, output.shape, expected_shape
    )

    assert torch.isfinite(output).all().item(), (
        f"Non-finite output: {name}"
    )

    print(f"{name}:")
    print("  Shape:", tuple(output.shape))
    print("  Dtype:", output.dtype)
    print("  Mean:", output.float().mean().item())
    print("  Std:", output.float().std().item())
    print("  Finite values: PASSED")


def timed_forward(name, function, x):

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    start = time.perf_counter()

    output = function(x)

    torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    peak_memory = (
        torch.cuda.max_memory_allocated() / 1024**3
    )

    print(f"\n{name}")
    print(f"  Runtime: {elapsed:.4f} seconds")
    print(f"  Peak allocated GPU memory: {peak_memory:.3f} GiB")

    return output


def test_variant(variant, x):

    print("\n" + "=" * 70)
    print(f"CHECKPOINT: {variant.upper()}")
    print("=" * 70)

    checkpoint = (
        ROOT / "weights"
        / f"brainfound_vit3d_medium_{variant}.pth"
    )

    model = load_pretrained(
        checkpoint=checkpoint,
        device=DEVICE,
        freeze=True,
    )

    assert not model.training

    print("Parameters:", sum(
        p.numel() for p in model.parameters()
    ))

    print("Model device:", next(model.parameters()).device)

    with torch.inference_mode():

        for precision in ["fp32", "bf16"]:

            print(f"\n===== {precision.upper()} =====")

            with torch.autocast(
                device_type="cuda",
                dtype=torch.bfloat16,
                enabled=(precision == "bf16"),
            ):

                # Warm-up forward pass.
                warmup = model.forward_pooled(x)
                torch.cuda.synchronize()
                del warmup

                pooled = timed_forward(
                    "Global embedding",
                    model.forward_pooled,
                    x,
                )

                check_output(
                    "Global embedding",
                    pooled,
                    (1, 720),
                )

                tokens, indices = timed_forward(
                    "Patch tokens",
                    model.forward_tokens,
                    x,
                )

                check_output(
                    "Patch tokens",
                    tokens,
                    (1, 8000, 720),
                )

                assert indices is None

                features = timed_forward(
                    "Spatial feature map",
                    model.forward_features,
                    x,
                )

                check_output(
                    "Spatial feature map",
                    features,
                    (1, 720, 20, 20, 20),
                )

                default_output = model(x)

                check_output(
                    "Default forward output",
                    default_output,
                    (1, 720, 20, 20, 20),
                )

                torch.testing.assert_close(
                    default_output,
                    features,
                )

                print("Default forward equivalence: PASSED")

                reconstructed = (
                    tokens.reshape(1, 20, 20, 20, 720)
                    .permute(0, 4, 2, 1, 3)
                )

                torch.testing.assert_close(
                    reconstructed,
                    features,
                )

                print("Token-to-spatial ordering: PASSED")

                expected_pooled = model.adaptive_pool(
                    features
                ).flatten(1)

                torch.testing.assert_close(
                    pooled,
                    expected_pooled,
                )

                print("Original pooling consistency: PASSED")

                del pooled, tokens, indices
                del features, default_output
                del reconstructed, expected_pooled

            torch.cuda.empty_cache()

            print(f"{precision.upper()} inference: PASSED")

    del model
    gc.collect()
    torch.cuda.empty_cache()

    print(f"{variant.upper()} CHECKPOINT: PASSED")


def main():

    assert torch.cuda.is_available()
    assert torch.cuda.is_bf16_supported()

    torch.manual_seed(12345)
    torch.cuda.manual_seed_all(12345)

    print("PyTorch:", torch.__version__)
    print("GPU:", torch.cuda.get_device_name(0))

    x = torch.randn(
        1, 1, 160, 160, 160,
        device=DEVICE,
        dtype=torch.float32,
    )

    print("Input shape:", tuple(x.shape))

    for variant in ["final", "best"]:
        test_variant(variant, x)

    print("\nALL GPU INFERENCE TESTS PASSED")


if __name__ == "__main__":
    main()
