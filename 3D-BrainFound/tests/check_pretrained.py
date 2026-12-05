"""Validate the public pretrained model-loading interface."""

import gc
from pathlib import Path

import torch
import yaml

from brainfound import (
    get_model_config,
    load_pretrained,
)


ROOT = Path(__file__).resolve().parents[1]


def main():

    config_path = (
        ROOT / "configs/backbones/vit3d_medium.yaml"
    )

    with config_path.open() as stream:
        original_config = yaml.safe_load(stream)

    assert get_model_config() == original_config

    print("Original configuration equality: PASSED")

    for variant in ["final", "best"]:

        print(f"\n===== {variant.upper()} ENCODER =====")

        checkpoint = (
            ROOT / "weights"
            / f"brainfound_vit3d_medium_{variant}.pth"
        )

        model = load_pretrained(
            checkpoint=checkpoint,
            device="cpu",
            freeze=True,
        )

        parameter_count = sum(
            p.numel()
            for p in model.parameters()
        )

        assert parameter_count == 105924720

        assert not model.training

        assert all(
            not p.requires_grad
            for p in model.parameters()
        )

        state = torch.load(
            checkpoint,
            map_location="cpu",
            weights_only=True,
            mmap=True,
        )

        loaded = model.state_dict()

        assert set(state) == set(loaded)

        for key, value in state.items():

            assert loaded[key].dtype == value.dtype, key

            assert torch.equal(
                loaded[key],
                value,
            ), key

        print("Parameter count:", parameter_count)
        print("Evaluation mode: PASSED")
        print("Frozen encoder: PASSED")
        print("Exact tensor equality: PASSED")
        print("Public model loading: PASSED")

        del model, state, loaded
        gc.collect()

    print("\nALL PRETRAINED MODEL TESTS PASSED")


if __name__ == "__main__":
    main()
