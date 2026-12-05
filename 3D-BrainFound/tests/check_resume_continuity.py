"""Verify training continuity after checkpoint restoration."""

import math
from pathlib import Path

import torch


root = Path("brainfound_results/verification/resume")


def load(name):
    return torch.load(
        root / f"checkpoint_{name}.pth",
        map_location="cpu",
        weights_only=False,
        mmap=True,
    )


before = load("interrupted")
after = load("final")
latest = load("latest")
best = load("best")

assert before["epoch"] == 1
assert after["epoch"] == 3

assert before["global_step"] == 2
assert after["global_step"] == 6

print("Epoch and global step continuity: PASSED")

for key in ("train_loss", "val_loss", "lr"):

    assert len(after["history"][key]) == 3

    assert (
        before["history"][key]
        == after["history"][key][:1]
    )

print("Original training history preserved: PASSED")

expected_lr = [0.0006, 0.00045, 0.00015]

for actual, expected in zip(
    after["history"]["lr"], expected_lr
):
    assert math.isclose(
        actual, expected, rel_tol=1e-8
    )

assert after["scheduler_state"]["total_steps"] == 3
assert after["scheduler_state"]["last_step"] == 2

print("Scheduler continuity: PASSED")
print("Learning rates:", after["history"]["lr"])

old_states = before["optimizer_state"]["state"]
new_states = after["optimizer_state"]["state"]

assert old_states.keys() == new_states.keys()

for key in old_states:

    old_step = float(old_states[key]["step"])
    new_step = float(new_states[key]["step"])

    assert new_step == old_step + 4

print("AdamW optimiser step continuity: PASSED")

for prefix in ("student.", "teacher."):

    changed = any(
        not torch.equal(
            before["model_state"][key],
            after["model_state"][key],
        )
        for key in before["model_state"]
        if key.startswith(prefix)
    )

    assert changed

    print(f"{prefix} parameter updates: PASSED")

for key in (
    "objective.dino_loss.center",
    "objective.ibot_loss.center",
):

    assert not torch.equal(
        before["model_state"][key],
        after["model_state"][key],
    )

    print(f"{key} updates: PASSED")

expected_best = min(after["history"]["val_loss"])

for checkpoint in (after, latest, best):

    assert math.isclose(
        checkpoint["best_val_loss"],
        expected_best,
        rel_tol=1e-8,
    )

print("Best validation loss consistency: PASSED")

print("\nFULL CHECKPOINT RESUMPTION VERIFICATION PASSED")
