"""Verify reconstructed pretraining split compatibility."""

import argparse
import hashlib
import random
from pathlib import Path

from brainfound.data.build import load_primary_split_paths


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--split-file", required=True)
    parser.add_argument("--preprocessed-root", required=True)
    args = parser.parse_args()

    split_file = Path(args.split_file)
    root = Path(args.preprocessed_root)

    assert split_file.is_file(), split_file
    assert root.is_dir(), root

    with split_file.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()

    print("Split SHA256:", digest)

    train = load_primary_split_paths(
        split_file, "train", root
    )

    val = load_primary_split_paths(
        split_file, "val", root
    )

    print("Training images:", len(train))
    print("Validation images:", len(val))
    print("Total images:", len(train) + len(val))

    train_set = set(train)
    val_set = set(val)

    assert len(train_set) == len(train)
    assert len(val_set) == len(val)
    assert not train_set & val_set

    print("Duplicate image check: PASSED")
    print("Image-level separation: PASSED")

    def subject_key(raw):
        path = Path(raw)

        if path.suffix != ".b2nd":
            raise ValueError(f"Unexpected image format: {path}")

        if not path.parent.name.startswith("ses-"):
            raise ValueError(f"Unexpected session layout: {path}")

        dataset = path.parents[2].name
        subject = path.parents[1].name

        return dataset, subject

    train_subjects = {
        subject_key(p) for p in train
    }

    val_subjects = {
        subject_key(p) for p in val
    }

    print("Training subjects:", len(train_subjects))
    print("Validation subjects:", len(val_subjects))

    overlap = train_subjects & val_subjects

    print("Subject overlap:", len(overlap))

    assert not overlap

    print("Subject-level separation: PASSED")

    rng = random.Random(12345)

    for name, paths in (
        ("train", train),
        ("val", val),
    ):

        sample = rng.sample(
            paths,
            min(100, len(paths)),
        )

        for raw in sample:

            path = Path(raw)

            assert path.is_file(), path

            assert path.with_suffix(".pkl").is_file(), path

        print(
            f"{name}: {len(sample)} image and "
            "metadata pairs verified."
        )

    print("\nPRETRAINING SPLIT VERIFICATION PASSED")


if __name__ == "__main__":
    main()
