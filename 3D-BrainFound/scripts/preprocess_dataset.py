#!/usr/bin/env python3

import argparse

from brainfound.preprocessing.preprocessors.default_preprocessor import (
    default_preprocess,
)


def main():
    parser = argparse.ArgumentParser(
        description="3D-BrainFound preprocessing using the nnSSL-derived preprocessing pipeline."
    )

    parser.add_argument(
        "--dataset",
        required=True,
        help="Dataset ID or dataset name.",
    )
    parser.add_argument(
        "--configuration",
        default="onemmiso",
        help="Plan configuration, for example onemmiso, median, or noresample.",
    )
    parser.add_argument(
        "--plans",
        default="nnsslPlans",
        help="Plans identifier.",
    )
    parser.add_argument(
        "--part",
        type=int,
        default=0,
        help="Partition index.",
    )
    parser.add_argument(
        "--total-parts",
        type=int,
        default=1,
        help="Total number of preprocessing partitions.",
    )
    parser.add_argument(
        "--num-processes",
        type=int,
        default=64,
        help="Worker processes for this partition.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
    )

    args = parser.parse_args()

    dataset = args.dataset

    # Preserve numeric dataset IDs when supplied.
    if dataset.isdigit():
        dataset = int(dataset)

    print("========== 3D-BRAINFOUND PREPROCESSING ==========")
    print("dataset       :", dataset)
    print("configuration :", args.configuration)
    print("plans         :", args.plans)
    print("part          :", args.part)
    print("total parts   :", args.total_parts)
    print("processes     :", args.num_processes)
    print("============================================")

    default_preprocess(
        dataset_name_or_id=dataset,
        configuration_name=args.configuration,
        plans_identifier=args.plans,
        part=args.part,
        total_parts=args.total_parts,
        num_processes=args.num_processes,
        verbose=not args.quiet,
    )


if __name__ == "__main__":
    main()
