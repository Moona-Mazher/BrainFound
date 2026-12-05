"""Verify complete DINOv2 training checkpoint state."""

import argparse
import math
from pathlib import Path

import torch


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", required=True)
    parser.add_argument("--expected-epoch", type=int, required=True)
    parser.add_argument("--expected-step", type=int, required=True)
    args = parser.parse_args()

    directory = Path(args.directory)

    required = {
        "model_state",
        "optimizer_state",
        "scheduler_state",
        "scaler_state",
        "epoch",
        "global_step",
        "best_val_loss",
        "history",
        "config",
    }

    for name in ("latest", "best", "final"):

        path = directory / f"checkpoint_{name}.pth"

        checkpoint = torch.load(
            path,
            map_location="cpu",
            weights_only=False,
            mmap=True,
        )

        print(f"\n===== {name.upper()} =====")

        assert required <= set(checkpoint)

        model = checkpoint["model_state"]
        optimizer = checkpoint["optimizer_state"]
        scheduler = checkpoint["scheduler_state"]
        history = checkpoint["history"]

        print("Epoch:", checkpoint["epoch"])
        print("Global step:", checkpoint["global_step"])
        print("Best validation loss:", checkpoint["best_val_loss"])
        print("Model tensors:", len(model))
        print("Optimizer states:", len(optimizer["state"]))
        print("Scheduler state:", scheduler)
        print("History:", history)

        assert optimizer["state"]
        assert scheduler

        assert any(
            k.startswith("student.")
            for k in model
        )

        assert any(
            k.startswith("teacher.")
            for k in model
        )

        assert "objective.dino_loss.center" in model
        assert "objective.ibot_loss.center" in model

        assert math.isfinite(checkpoint["best_val_loss"])

        for values in history.values():
            assert all(math.isfinite(v) for v in values)

        if name in ("latest", "final"):

            assert checkpoint["epoch"] == args.expected_epoch
            assert checkpoint["global_step"] == args.expected_step

            assert len(history["train_loss"]) == args.expected_epoch
            assert len(history["val_loss"]) == args.expected_epoch

        print("Checkpoint verification: PASSED")

        del checkpoint, model, optimizer, scheduler, history

    print("\nALL TRAINING CHECKPOINTS PASSED")


if __name__ == "__main__":
    main()
