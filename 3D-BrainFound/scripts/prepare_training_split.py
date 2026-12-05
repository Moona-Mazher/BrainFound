#!/usr/bin/env python3
"""Create portable, patient-grouped SSL training splits."""

import argparse
import csv
import json
import random
from pathlib import Path
from collections import defaultdict, Counter

DATASET = "Dataset501__MRIFoundation"


def load_mrrate_mapping(path):

    mapping = {}
    patient_splits = defaultdict(set)

    with path.open(newline="", encoding="utf-8-sig") as f:

        reader = csv.DictReader(f)

        required = {"patient_uid", "study_uid", "split"}

        if not required.issubset(reader.fieldnames or []):
            raise ValueError(
                "MR-RATE mapping requires patient_uid, "
                "study_uid and split columns"
            )

        for row in reader:

            patient = row["patient_uid"].strip()
            study = row["study_uid"].strip()
            split = row["split"].strip().lower()

            if not patient or not study or not split:
                raise ValueError("Missing MR-RATE identifier")

            record = (patient, split)

            if study in mapping and mapping[study] != record:
                raise ValueError(
                    "Conflicting MR-RATE study mapping"
                )

            mapping[study] = record
            patient_splits[patient].add(split)

    excluded_patients = {
        patient
        for patient, splits in patient_splits.items()
        if "test" in splits
    }

    print("MR-RATE mapped studies:", len(mapping))
    print("MR-RATE mapped patients:", len(patient_splits))

    print(
        "Official study split counts:",
        dict(Counter(s for _, s in mapping.values()))
    )

    print(
        "Patients appearing in multiple official splits:",
        sum(len(s) > 1 for s in patient_splits.values())
    )

    print("Official test patients:", len(excluded_patients))

    return mapping, excluded_patients


def main():

    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--preprocessed-root", type=Path, required=True
    )

    parser.add_argument(
        "--configuration", default="nnsslPlans_onemmiso"
    )

    parser.add_argument(
        "--mrrate-mapping", type=Path, default=None
    )

    parser.add_argument(
        "--include-mrrate-test", action="store_true",
        help="Include official test patients in new SSL splits."
    )

    parser.add_argument(
        "--val-subjects", type=int, default=1000
    )

    parser.add_argument("--seed", type=int, default=12345)

    parser.add_argument(
        "--output", type=Path, required=True
    )

    args = parser.parse_args()

    root = args.preprocessed_root.resolve()

    data_root = (
        root / DATASET / args.configuration / DATASET
    )

    if not data_root.is_dir():
        raise FileNotFoundError(data_root)

    mapping = {}
    excluded_patients = set()

    if args.mrrate_mapping is not None:
        mapping, excluded_patients = load_mrrate_mapping(
            args.mrrate_mapping
        )

    subjects = defaultdict(list)
    seen = set()
    counts = Counter()

    for path in sorted(data_root.rglob("*.b2nd")):

        if not path.with_suffix(".pkl").is_file():
            raise FileNotFoundError(path.with_suffix(".pkl"))

        relative = path.relative_to(data_root)

        if len(relative.parts) != 4:
            raise ValueError(
                f"Unexpected image structure: {relative}"
            )

        dataset, subject, session, filename = relative.parts

        if dataset == "MR-RATE":

            if args.mrrate_mapping is None:
                raise ValueError(
                    "MR-RATE images require --mrrate-mapping"
                )

            study = subject.removeprefix("sub-")

            if study not in mapping:
                raise ValueError(
                    "MR-RATE study missing from official mapping"
                )

            patient, official_split = mapping[study]

            if (
                not args.include_mrrate_test
                and patient in excluded_patients
            ):
                counts["excluded_mrrate_test_images"] += 1
                continue

            key = ("MR-RATE", patient)

        else:

            key = (dataset, subject)

        portable_path = (
            "$brainfound_preprocessed/"
            + path.relative_to(root).as_posix()
        )

        if portable_path in seen:
            raise ValueError("Duplicate image")

        seen.add(portable_path)

        subjects[key].append(portable_path)

        counts[dataset] += 1

    keys = sorted(subjects)

    if not 0 < args.val_subjects < len(keys):
        raise ValueError(
            f"Invalid validation size for {len(keys)} groups"
        )

    rng = random.Random(args.seed)

    val_keys = set(rng.sample(keys, args.val_subjects))
    train_keys = set(keys) - val_keys

    assert not train_keys & val_keys

    output = {
        "train": [
            p for key in sorted(train_keys)
            for p in subjects[key]
        ],
        "val": [
            p for key in sorted(val_keys)
            for p in subjects[key]
        ],
    }

    assert not set(output["train"]) & set(output["val"])

    assert len(output["train"]) + len(output["val"]) == len(seen)

    args.output.parent.mkdir(parents=True, exist_ok=True)

    with args.output.open("x") as f:
        json.dump([output], f, indent=2)

    print("\nImage counts:", dict(counts))
    print("Training subject groups:", len(train_keys))
    print("Validation subject groups:", len(val_keys))
    print("Training images:", len(output["train"]))
    print("Validation images:", len(output["val"]))
    print("Subject-group overlap: 0")
    print("Image overlap: 0")
    print("Saved:", args.output)
    print("PATIENT-GROUPED TRAINING SPLIT CREATED")


if __name__ == "__main__":
    main()
