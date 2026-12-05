"""Validate frozen feature extraction and encoder fine-tuning."""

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


def check_gradients(module, name):

    gradients = [
        p.grad
        for p in module.parameters()
        if p.requires_grad and p.grad is not None
    ]

    assert gradients, f"No gradients: {name}"

    for gradient in gradients:

        assert torch.isfinite(
            gradient
        ).all().item(), name

    nonzero = sum(
        torch.count_nonzero(g).item()
        for g in gradients
    )

    assert nonzero > 0, name

    print(f"{name}:")
    print("  Gradient tensors:", len(gradients))
    print("  Nonzero gradient elements:", nonzero)
    print("  Finite gradients: PASSED")


def test_training(task, freeze, precision):

    print("\n" + "=" * 65)
    print("Task:", task)
    print("Frozen encoder:", freeze)
    print("Precision:", precision)
    print("=" * 65)

    model = load_pretrained(
        checkpoint=CHECKPOINT,
        device=DEVICE,
        freeze=freeze,
    )

    if freeze:
        model.eval()
    else:
        model.train()

    output_dim = 3 if task == "classification" else 1

    head = nn.Linear(
        720,
        output_dim,
    ).to(DEVICE)

    head.train()

    parameters = [
        p for p in model.parameters()
        if p.requires_grad
    ] + list(head.parameters())

    optimizer = torch.optim.AdamW(
        parameters,
        lr=1e-4,
        weight_decay=0.01,
    )

    x = torch.randn(
        1, 1, 160, 160, 160,
        device=DEVICE,
    )

    if task == "classification":

        target = torch.tensor(
            [1],
            device=DEVICE,
            dtype=torch.long,
        )

    else:

        target = torch.tensor(
            [[65.0]],
            device=DEVICE,
        )

    # Track encoder and head parameters before optimisation.
    tracked_name, tracked_parameter = next(
        model.named_parameters()
    )

    encoder_before = (
        tracked_parameter.detach().clone()
    )

    head_before = head.weight.detach().clone()

    print("Tracked encoder parameter:", tracked_name)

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

                features = model.forward_pooled(x)

        else:

            features = model.forward_pooled(x)

        assert features.shape == (1, 720)

        prediction = head(features)

        assert prediction.shape == (1, output_dim)

        if task == "classification":

            loss = F.cross_entropy(
                prediction,
                target,
            )

        else:

            loss = F.mse_loss(
                prediction,
                target,
            )

    assert torch.isfinite(loss).item()

    loss.backward()

    check_gradients(head, "Downstream head")

    if freeze:

        assert all(
            p.grad is None
            for p in model.parameters()
        )

        print("Frozen encoder gradients: NONE")

    else:

        check_gradients(model, "Pretrained encoder")

    optimizer.step()

    torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    peak_memory = (
        torch.cuda.max_memory_allocated()
        / 1024**3
    )

    assert not torch.equal(
        head_before,
        head.weight.detach(),
    )

    print("Head parameter update: PASSED")

    encoder_changed = not torch.equal(
        encoder_before,
        tracked_parameter.detach(),
    )

    if freeze:

        assert not encoder_changed

        # Verify every frozen encoder tensor against
        # the original exported checkpoint.
        reference = torch.load(
            CHECKPOINT,
            map_location="cpu",
            weights_only=True,
            mmap=True,
        )

        for key, value in model.state_dict().items():

            assert torch.equal(
                value.detach().cpu(),
                reference[key],
            ), key

        del reference

        print("All frozen encoder tensors unchanged: PASSED")

    else:

        assert encoder_changed

        print("Encoder parameter update: PASSED")

    print("Prediction shape:", tuple(prediction.shape))
    print("Loss:", loss.item())
    print(f"Training step time: {elapsed:.3f} seconds")
    print(f"Peak GPU memory: {peak_memory:.3f} GiB")

    print("TRAINING TEST: PASSED")


def main():

    assert torch.cuda.is_available()

    torch.manual_seed(12345)
    torch.cuda.manual_seed_all(12345)

    print("GPU:", torch.cuda.get_device_name(0))

    for task in ["classification", "regression"]:

        for freeze in [True, False]:

            for precision in ["fp32", "bf16"]:

                test_training(
                    task,
                    freeze,
                    precision,
                )

                gc.collect()
                torch.cuda.empty_cache()

    print("\nALL FINE-TUNING TESTS PASSED")


if __name__ == "__main__":
    main()
