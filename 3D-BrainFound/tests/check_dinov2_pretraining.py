"""Verify full-size 3D-BrainFound DINOv2 pretraining."""

import time

import numpy as np
import torch
import yaml

from brainfound import create_model
from brainfound.methods import build_method
from brainfound.data.ssl_dataset import SSLBatchCollator
from brainfound.training.build import build_optimizer


def main():

    assert torch.cuda.is_available()

    torch.manual_seed(12345)
    np.random.seed(12345)

    device = torch.device("cuda")

    print("GPU:", torch.cuda.get_device_name(0))

    # Original architecture and DINOv2 configuration.
    with open("configs/methods/dinov2.yaml") as f:
        config = yaml.safe_load(f)

    model = build_method(
        "dinov2",
        create_model(),
        config,
    ).to(device)

    model.train()

    total = sum(p.numel() for p in model.parameters())

    trainable = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("Total parameters:", f"{total:,}")
    print("Trainable parameters:", f"{trainable:,}")

    assert total == 257931392
    assert trainable == 128965696

    assert model.student.training
    assert not model.teacher.training

    assert all(
        not p.requires_grad
        for p in model.teacher.parameters()
    )

    print("Model construction: PASSED")
    print("Teacher freezing: PASSED")

    # Original multi-crop augmentation.
    collator = SSLBatchCollator(
        method="dinov2",
        crop_size=(160, 160, 160),
        dinov2_local_crop_size=(96, 96, 96),
        dinov2_n_local_crops=4,
        dinov2_augment=True,
        seed=12345,
    )

    rng = np.random.default_rng(12345)

    volume = rng.standard_normal(
        (1, 160, 160, 160),
        dtype=np.float32,
    )

    volume2 = rng.standard_normal(
        (1, 160, 160, 160),
        dtype=np.float32,
    )

    batch = collator([
        {
            "data": volume,
            "case_id": "synthetic_1",
        },
        {
            "data": volume2,
            "case_id": "synthetic_2",
        },
    ])

    assert len(batch["global_crops"]) == 2
    assert len(batch["local_crops"]) == 4

    for key, shape in [
        ("global_crops", (2, 1, 160, 160, 160)),
        ("local_crops", (2, 1, 96, 96, 96)),
    ]:

        for i, crop in enumerate(batch[key]):

            assert tuple(crop.shape) == shape
            assert torch.isfinite(crop).all()

            print(key, i, tuple(crop.shape))

        batch[key] = [
            crop.to(device)
            for crop in batch[key]
        ]

    print("Multi-crop augmentation: PASSED")

    # Original optimiser configuration.
    optimizer = build_optimizer(
        model,
        {
            "name": "adamw",
            "lr": 0.0006,
            "weight_decay": 0.04,
            "betas": [0.9, 0.95],
        },
    )

    student_params = dict(
        model.student.named_parameters()
    )

    teacher_params = dict(
        model.teacher.model.named_parameters()
    )

    assert student_params.keys() == teacher_params.keys()

    name = next(
        name
        for name, p in student_params.items()
        if p.requires_grad and p.ndim >= 2
    )

    student_before = student_params[name].detach().clone()
    teacher_before = teacher_params[name].detach().clone()

    dino_center_before = (
        model.objective.dino_loss.center.detach().clone()
    )

    ibot_center_before = (
        model.objective.ibot_loss.center.detach().clone()
    )

    optimizer.zero_grad(set_to_none=True)

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    start = time.perf_counter()

    # Original forward pass, including internal masking.
    print("\nStarting full DINOv2 forward pass...")

    with torch.autocast(
        device_type="cuda",
        dtype=torch.bfloat16,
    ):
        losses = model(batch)

    print("Loss keys:", list(losses.keys()))

    for key, value in losses.items():

        if torch.is_tensor(value):

            assert torch.isfinite(value).all()

            if value.numel() == 1:
                print(key, value.item())

    # Support common total-loss naming conventions.
    loss = None

    for key in ("loss", "total_loss", "loss_total"):
        if key in losses:
            loss = losses[key]
            print("Total loss key:", key)
            break

    assert loss is not None, (
        f"Unknown total loss key: {list(losses.keys())}"
    )

    assert loss.numel() == 1

    print("Forward pass: PASSED")
    print("Starting backward pass...")

    loss.backward()

    gradients = [
        p.grad
        for p in model.student.parameters()
        if p.grad is not None
    ]

    assert gradients

    assert all(
        torch.isfinite(g).all().item()
        for g in gradients
    )

    assert any(
        torch.count_nonzero(g).item() > 0
        for g in gradients
    )

    assert all(
        p.grad is None
        for p in model.teacher.parameters()
    )

    print("Student gradient tensors:", len(gradients))
    print("Backward pass: PASSED")
    print("Teacher has no gradients: PASSED")

    optimizer.step()

    student_after = student_params[name].detach()

    assert not torch.equal(
        student_before,
        student_after,
    )

    assert torch.equal(
        teacher_before,
        teacher_params[name],
    )

    print("Student optimiser update: PASSED")

    # Original EMA callback.
    model.on_after_optimizer_step()

    teacher_after = teacher_params[name].detach()

    momentum = model.config.teacher_momentum

    expected_teacher = (
        momentum * teacher_before
        + (1.0 - momentum) * student_after
    )

    torch.testing.assert_close(
        teacher_after,
        expected_teacher,
        rtol=1e-5,
        atol=1e-7,
    )

    assert not torch.equal(
        teacher_before,
        teacher_after,
    )

    print("EMA momentum:", momentum)
    print("EMA teacher update: PASSED")

    assert not torch.equal(
        dino_center_before,
        model.objective.dino_loss.center,
    )

    assert not torch.equal(
        ibot_center_before,
        model.objective.ibot_loss.center,
    )

    print("DINO centre update: PASSED")
    print("iBOT centre update: PASSED")

    torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    peak_memory = (
        torch.cuda.max_memory_allocated() / 1024**3
    )

    print(f"Training step time: {elapsed:.3f} seconds")
    print(f"Peak allocated memory: {peak_memory:.3f} GiB")

    print("\nFULL DINOV2 PRETRAINING TEST PASSED")


if __name__ == "__main__":
    main()
