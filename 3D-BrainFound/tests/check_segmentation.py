"""Validate spatial features for downstream segmentation."""

from __future__ import annotations

import gc
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from brainfound import load_pretrained


ROOT = Path(__file__).resolve().parents[1]

DEVICE = torch.device("cuda:0")

CHECKPOINT = (
    ROOT / "weights"
    / "brainfound_vit3d_medium_final.pth"
)


class SmokeTestSegmentationHead(nn.Module):
    """Minimal dense prediction head for verification only."""

    def __init__(self, num_classes=3):

        super().__init__()

        self.projection = nn.Sequential(
            nn.Conv3d(720, 64, kernel_size=1),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv3d(64, num_classes, kernel_size=1),
        )

    def forward(self, features, output_shape):

        logits = self.projection(features)

        return F.interpolate(
            logits,
            size=output_shape,
            mode="trilinear",
            align_corners=False,
        )


def check_gradients(module, name):

    gradients = [
        p.grad
        for p in module.parameters()
        if p.requires_grad and p.grad is not None
    ]

    assert gradients, name

    assert all(
        torch.isfinite(g).all().item()
        for g in gradients
    ), name

    assert any(
        torch.count_nonzero(g).item() > 0
        for g in gradients
    ), name

    print(name, "gradient tensors:", len(gradients))
    print(name, "finite gradients: PASSED")


def test_segmentation(freeze, precision):

    print("\n" + "=" * 65)
    print("Frozen encoder:", freeze)
    print("Precision:", precision)
    print("=" * 65)

    encoder = load_pretrained(
        checkpoint=CHECKPOINT,
        device=DEVICE,
        freeze=freeze,
    )

    encoder.train(not freeze)

    head = SmokeTestSegmentationHead(
        num_classes=3
    ).to(DEVICE)

    head.train()

    parameters = [
        p for p in encoder.parameters()
        if p.requires_grad
    ] + list(head.parameters())

    optimizer = torch.optim.AdamW(
        parameters,
        lr=1e-4,
        weight_decay=0.01,
    )

    spatial_shape = (160, 160, 160)

    x = torch.randn(
        1, 1, *spatial_shape,
        device=DEVICE,
    )

    target = torch.randint(
        0, 3,
        (1, *spatial_shape),
        device=DEVICE,
        dtype=torch.long,
    )

    tracked_parameter = next(
        encoder.parameters()
    )

    encoder_before = (
        tracked_parameter.detach().clone()
    )

    head_parameter = next(head.parameters())

    head_before = (
        head_parameter.detach().clone()
    )

    optimizer.zero_grad(set_to_none=True)

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    start = time.perf_counter()

    with torch.autocast(
        device_type="cuda",
        dtype=torch.bfloat16,
        enabled=(precision == "bf16"),
    ):

        if freeze:

            with torch.no_grad():

                features = encoder.forward_features(x)

        else:

            features = encoder.forward_features(x)

        assert features.shape == (
            1, 720, 20, 20, 20
        )

        logits = head(
            features,
            spatial_shape,
        )

        assert logits.shape == (
            1, 3, 160, 160, 160
        )

        loss = F.cross_entropy(
            logits.float(),
            target,
        )

    assert torch.isfinite(logits).all().item()
    assert torch.isfinite(loss).item()

    loss.backward()

    check_gradients(head, "Segmentation head")

    if freeze:

        assert all(
            p.grad is None
            for p in encoder.parameters()
        )

        print("Frozen encoder gradients: NONE")

    else:

        check_gradients(
            encoder,
            "Pretrained encoder",
        )

    optimizer.step()

    torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    peak_memory = (
        torch.cuda.max_memory_allocated()
        / 1024**3
    )

    assert not torch.equal(
        head_before,
        head_parameter.detach(),
    )

    print("Segmentation head update: PASSED")

    if freeze:

        reference = torch.load(
            CHECKPOINT,
            map_location="cpu",
            weights_only=True,
            mmap=True,
        )

        for key, value in encoder.state_dict().items():

            assert torch.equal(
                value.detach().cpu(),
                reference[key],
            ), key

        del reference

        print("All frozen encoder weights unchanged: PASSED")

    else:

        assert not torch.equal(
            encoder_before,
            tracked_parameter.detach(),
        )

        print("Encoder parameter update: PASSED")

    print("Input:", tuple(x.shape))
    print("Spatial features:", tuple(features.shape))
    print("Segmentation logits:", tuple(logits.shape))
    print("Target:", tuple(target.shape))
    print("Loss:", loss.item())

    print(
        f"Training step time: {elapsed:.3f} seconds"
    )

    print(
        f"Peak GPU memory: {peak_memory:.3f} GiB"
    )

    print("SEGMENTATION TEST: PASSED")


def main():

    assert torch.cuda.is_available()

    torch.manual_seed(12345)
    torch.cuda.manual_seed_all(12345)

    print("GPU:", torch.cuda.get_device_name(0))

    for freeze in [True, False]:

        for precision in ["fp32", "bf16"]:

            test_segmentation(
                freeze,
                precision,
            )

            gc.collect()
            torch.cuda.empty_cache()

    print("\nALL SEGMENTATION TESTS PASSED")


if __name__ == "__main__":
    main()
