"""Inspect original BrainFound training checkpoints."""

import argparse
from collections import Counter
from pathlib import Path
import pprint

import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()

    print("Checkpoint:", args.checkpoint)
    print("Size (GB):", args.checkpoint.stat().st_size / 1e9)

    # Only load trusted, locally generated checkpoints.
    checkpoint = torch.load(
        args.checkpoint,
        map_location="cpu",
        weights_only=False,
        mmap=True,
    )

    print("\n===== CHECKPOINT KEYS =====")
    print(list(checkpoint.keys()))

    print("\n===== TRAINING METADATA =====")

    for key in [
        "epoch",
        "global_step",
        "best_val_loss",
        "config",
        "extra_state",
    ]:
        print(f"\n{key}:")
        pprint.pprint(checkpoint.get(key))

    state = checkpoint["model_state"]

    print("\n===== MODEL STATE PREFIXES =====")

    prefixes = Counter(
        ".".join(key.split(".")[:4])
        for key in state
    )

    pprint.pprint(dict(prefixes))

    print("\n===== FIRST 20 MODEL KEYS =====")

    for key in list(state)[:20]:
        value = state[key]
        print(key, tuple(value.shape), value.dtype)

    print("\n===== TEACHER BACKBONE =====")

    prefix = "teacher.model.adapter.backbone."

    teacher = {
        key[len(prefix):]: value
        for key, value in state.items()
        if key.startswith(prefix)
    }

    print("Number of state tensors:", len(teacher))

    print(
        "Total state tensor elements:",
        sum(value.numel() for value in teacher.values()),
    )

    for key in list(teacher)[:15]:
        print(key, tuple(teacher[key].shape))

    print("\n===== OPTIMIZER PARAMETER GROUPS =====")

    optimizer = checkpoint.get("optimizer_state")

    if optimizer:
        for group in optimizer["param_groups"]:
            pprint.pprint({
                key: value
                for key, value in group.items()
                if key != "params"
            })

    print("\n===== SCHEDULER STATE =====")
    pprint.pprint(checkpoint.get("scheduler_state"))

    print("\nInspection completed.")


if __name__ == "__main__":
    main()
