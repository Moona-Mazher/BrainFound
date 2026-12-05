#!/usr/bin/env python3

import argparse

from brainfound.preprocessing.planning.default_experiment_planner import (
    ExperimentPlanner,
)


def main():
    parser = argparse.ArgumentParser(
        description="Create 3D-BrainFound preprocessing plans for a dataset."
    )
    parser.add_argument(
        "dataset",
        help="Dataset ID or dataset name.",
    )
    parser.add_argument(
        "--plans",
        default="nnsslPlans",
        help="Plans identifier.",
    )
    args = parser.parse_args()

    dataset = args.dataset
    if dataset.isdigit():
        dataset = int(dataset)

    print("========== 3D-BRAINFOUND PLANNING ==========")
    print("dataset :", dataset)
    print("plans   :", args.plans)
    print("=======================================")

    planner = ExperimentPlanner(
        dataset,
        plans_name=args.plans,
    )

    plan = planner.plan_experiment()

    print("\n========== PLANNING COMPLETE ==========")
    print("dataset:", plan.dataset_name)
    print("plans name:", plan.plans_name)

    print("\nConfigurations:")
    for name, cfg in plan.configurations.items():
        print(f"\n[{name}]")
        print("  spacing:", cfg.spacing)
        print("  patch_size:", cfg.patch_size)
        print("  normalization:", cfg.normalization_schemes)
        print("  data_identifier:", cfg.data_identifier)


if __name__ == "__main__":
    main()
