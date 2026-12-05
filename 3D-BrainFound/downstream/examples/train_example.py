"""Minimal downstream training examples for 3D-BrainFound."""

import argparse

import torch
import torch.nn.functional as F

from downstream.classification import BrainFoundClassifier
from downstream.regression import BrainFoundRegressor
from downstream.segmentation import BrainFoundSegmenter


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--task",
        choices=["classification", "regression", "segmentation"],
        required=True,
    )

    parser.add_argument(
        "--checkpoint",
        default="weights/brainfound_vit3d_medium_final.pth",
    )

    parser.add_argument(
        "--mode",
        choices=["linear_probe", "finetune"],
        default="linear_probe",
    )

    parser.add_argument(
        "--precision",
        choices=["fp32", "bf16"],
        default="bf16",
    )

    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-classes", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-4)

    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )

    args = parser.parse_args()

    torch.manual_seed(12345)

    device = torch.device(args.device)
    freeze_encoder = args.mode == "linear_probe"

    # -----------------------------------------------
    # Initialise downstream model
    # -----------------------------------------------

    common = {
        "checkpoint": args.checkpoint,
        "freeze_encoder": freeze_encoder,
    }

    if args.task == "classification":

        model = BrainFoundClassifier(
            **common,
            num_classes=args.num_classes,
        )

    elif args.task == "regression":

        model = BrainFoundRegressor(
            **common,
            num_outputs=1,
        )

    else:

        model = BrainFoundSegmenter(
            **common,
            num_classes=args.num_classes,
        )

    model = model.to(device)
    model.train()

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=0.01,
    )

    total_params = sum(
        p.numel() for p in model.parameters()
    )

    trainable_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("Task:", args.task)
    print("Training mode:", args.mode)
    print("Precision:", args.precision)
    print("Total parameters:", f"{total_params:,}")
    print("Trainable parameters:", f"{trainable_params:,}")

    if freeze_encoder:
        assert not model.encoder.training

    # -----------------------------------------------
    # Example training loop
    # Replace synthetic tensors with your DataLoader.
    # -----------------------------------------------

    for step in range(args.steps):

        images = torch.randn(
            args.batch_size,
            1, 160, 160, 160,
            device=device,
        )

        if args.task == "classification":

            targets = torch.randint(
                0,
                args.num_classes,
                (args.batch_size,),
                device=device,
            )

        elif args.task == "regression":

            targets = torch.rand(
                args.batch_size, 1,
                device=device,
            ) * 60 + 20

        else:

            targets = torch.randint(
                0,
                args.num_classes,
                (args.batch_size, 160, 160, 160),
                device=device,
            )

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=(args.precision == "bf16"),
        ):

            predictions = model(images)

            if args.task == "regression":

                loss = F.mse_loss(
                    predictions.float(),
                    targets,
                )

            else:

                loss = F.cross_entropy(
                    predictions.float(),
                    targets,
                )

        assert torch.isfinite(loss).item()

        loss.backward()

        if freeze_encoder:

            assert all(
                p.grad is None
                for p in model.encoder.parameters()
            )

        else:

            gradients = [
                p.grad
                for p in model.encoder.parameters()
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

        optimizer.step()

        print(
            f"Step {step + 1}/{args.steps} | "
            f"Loss: {loss.item():.6f} | "
            f"Output: {tuple(predictions.shape)}"
        )

    print("\nTRAINING EXAMPLE PASSED")


if __name__ == "__main__":
    main()
