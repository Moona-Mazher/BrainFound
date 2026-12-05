"""Prepare a reproducible real-MRI training smoke test."""

import argparse
import json
import random
from pathlib import Path


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--split-file", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    with open(args.split_file) as f:
        original = json.load(f)[0]

    rng = random.Random(12345)

    subset = {
        "train": rng.sample(original["train"], 32),
        "val": rng.sample(original["val"], 8),
    }

    assert not set(subset["train"]) & set(subset["val"])

    for group, paths in subset.items():

        for raw in paths:
            path = Path(raw)

            assert path.is_file(), path
            assert path.with_suffix(".pkl").is_file(), path

        print(f"{group}: {len(paths)} verified MRI volumes")

    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)

    with destination.open("w") as f:
        json.dump([subset], f, indent=2)

    print("SMOKE SPLIT PREPARATION PASSED")


if __name__ == "__main__":
    main()
