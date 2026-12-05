#!/usr/bin/env python
"""Train any 3D-BrainFound SSL method/backbone combination."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from brainfound.backbones import (
    BACKBONE_NAMES,
    build_backbone,
)
from brainfound.config import (
    load_backbone_config,
    load_data_config,
    load_method_config,
    load_training_config,
)
from brainfound.data import (
    build_train_loader,
    build_split_loader,
    resolve_preprocessing_config,
)
from brainfound.methods import (
    METHOD_NAMES,
    build_method,
)
from brainfound.plans.configuration import load_plan
from brainfound.training.build import (
    build_optimizer,
    build_scheduler,
    split_training_config,
)
from brainfound.training.trainer import Trainer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="3D-BrainFound SSL training"
    )

    parser.add_argument(
        "--dataset-root",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--plan",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--configuration",
        type=str,
        required=True,
    )
    parser.add_argument(
        "--method",
        choices=METHOD_NAMES,
        required=True,
    )
    parser.add_argument(
        "--backbone",
        type=str,
        required=True,
        help=(
            "Backbone config name from configs/backbones/, e.g. "
            "vit3d_medium."
        ),
    )
    parser.add_argument(
        "--training-config",
        type=str,
        default="default",
        help=(
            "Training config name from configs/training/ "
            "(default: default)."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=12345,
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
    )
    parser.add_argument(
        "--split-file",
        type=Path,
        default=None,
        help=(
            "Frozen 3D-BrainFound splits_final.json. "
            "When supplied, separate train and validation "
            "loaders are built from its train/val image paths."
        ),
    )

    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Resume training from an 3D-BrainFound checkpoint.",
    )

    parser.add_argument(
        "--reset-optimizer-scheduler",
        action="store_true",
        help=(
            "When resuming, restore model/method/epoch state but "
            "start with the optimizer and scheduler from the current "
            "training configuration."
        ),
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Build the experiment without starting training.",
    )

    return parser.parse_args()


def resolve_backbone_family(
    backbone_name: str,
) -> str:
    """Resolve a backbone config variant to its implementation family."""

    name = backbone_name.lower().strip()

    for family in BACKBONE_NAMES:
        if name == family or name.startswith(f"{family}_"):
            return family

    raise ValueError(
        f"Cannot determine backbone family from {backbone_name!r}. "
        f"Available families: {', '.join(BACKBONE_NAMES)}"
    )


def resolve_backbone_config(
    backbone_name: str,
    config: dict[str, Any],
    patch_size: tuple[int, int, int],
) -> dict[str, Any]:
    """Resolve plan-dependent backbone settings."""

    cfg = dict(config)

    if backbone_name == "vit3d":
        planned_shape = tuple(
            int(x) for x in patch_size
        )

        if "params" in cfg:
            cfg["params"] = dict(cfg["params"])
            cfg["params"]["input_shape"] = planned_shape
        else:
            cfg["input_shape"] = planned_shape

    return cfg


def parameter_count(model: torch.nn.Module) -> tuple[int, int]:
    total = sum(
        p.numel()
        for p in model.parameters()
    )
    trainable = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )
    return total, trainable



def setup_distributed() -> tuple[int, int, int]:
    """Initialize torchrun DDP when WORLD_SIZE > 1."""

    world_size = int(
        os.environ.get("WORLD_SIZE", "1")
    )

    if world_size <= 1:
        return 0, 0, 1

    if not torch.cuda.is_available():
        raise RuntimeError(
            "3D-BrainFound DDP currently requires CUDA"
        )

    local_rank = int(
        os.environ["LOCAL_RANK"]
    )

    torch.cuda.set_device(local_rank)

    dist.init_process_group(
        backend="nccl",
        init_method="env://",
        device_id=torch.device("cuda", local_rank),
    )

    return (
        dist.get_rank(),
        local_rank,
        dist.get_world_size(),
    )


def cleanup_distributed() -> None:
    """Cleanly terminate an initialized process group."""

    if (
        dist.is_available()
        and dist.is_initialized()
    ):
        dist.destroy_process_group()


def main() -> None:
    args = parse_args()

    rank, local_rank, world_size = (
        setup_distributed()
    )

    rank_seed = args.seed + rank

    torch.manual_seed(rank_seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(rank_seed)

    plan = load_plan(args.plan)
    preprocessing_cfg = resolve_preprocessing_config(
        plan,
        args.configuration,
    )

    assert preprocessing_cfg.patch_size is not None
    patch_size = tuple(
        int(x)
        for x in preprocessing_cfg.patch_size
    )

    backbone_family = resolve_backbone_family(
        args.backbone
    )

    backbone_cfg = load_backbone_config(
        args.backbone
    )
    method_cfg = load_method_config(
        args.method
    )
    training_raw = load_training_config(
        args.training_config
    )
    data_cfg = load_data_config()

    # 3D-BrainFound training crop is controlled by configs/data/brainfound.yaml.
    # The preprocessing plan describes preprocessing/storage and may retain
    # the historical nnSSL crop size.
    configured_patch_size = data_cfg.get("patch_size")

    if configured_patch_size is not None:
        if len(configured_patch_size) != 3:
            raise ValueError(
                "patch_size in data config must contain 3 dimensions."
            )

        patch_size = tuple(
            int(x) for x in configured_patch_size
        )

    backbone_cfg = resolve_backbone_config(
        backbone_family,
        backbone_cfg,
        patch_size,
    )

    trainer_cfg, optimizer_cfg, scheduler_cfg = (
        split_training_config(training_raw)
    )

    if args.output_dir is not None:
        trainer_cfg.output_dir = str(
            args.output_dir
        )

    batch_size = (
        args.batch_size
        if args.batch_size is not None
        else int(data_cfg.get("batch_size", 2))
    )

    num_workers = (
        args.num_workers
        if args.num_workers is not None
        else int(data_cfg.get("num_workers", 8))
    )

    backbone = build_backbone(
        backbone_family,
        backbone_cfg,
    )

    model = build_method(
        args.method,
        backbone,
        method_cfg,
    )

    # A dry run validates plan/config/model composition only.
    # Do not touch the dataset or recursively scan the filesystem.
    if args.dry_run:
        n_params = sum(p.numel() for p in model.parameters())
        n_trainable = sum(
            p.numel() for p in model.parameters()
            if p.requires_grad
        )

        print("=== 3D-BrainFound dry run ===")
        print(f"dataset:        {plan.dataset_name}")
        print(f"plans:          {plan.plans_name}")
        print(f"configuration:  {args.configuration}")
        print(f"data_identifier:{preprocessing_cfg.data_identifier}")
        print(f"patch_size:     {patch_size}")
        print(f"method:         {args.method}")
        print(f"backbone:       {args.backbone}")
        print(f"batch_size:     {batch_size}")
        print(f"num_workers:    {num_workers}")
        print(f"parameters:     {n_params:,}")
        print(f"trainable:      {n_trainable:,}")
        print("status:         OK")
        return

    # Method-specific view augmentation is handled by the collator
    # for DINOv2. Avoid applying MRI intensity transforms
    # twice before those views are created.
    dataset_intensity_augmentation = False

    if args.split_file is None:
        train_loader = build_train_loader(
            dataset_root=args.dataset_root,
            plan=plan,
            configuration=args.configuration,
            method=args.method,
            batch_size=batch_size,
            num_workers=num_workers,
            iterations_per_epoch=(
                trainer_cfg.train_iterations_per_epoch
            ),
            spatial_augmentation=bool(
                data_cfg.get("spatial_augmentation", True)
            ),
            intensity_augmentation=(
                dataset_intensity_augmentation
            ),
            shuffle=bool(
                data_cfg.get("shuffle", True)
            ),
            pin_memory=bool(
                data_cfg.get("pin_memory", True)
            ),
            drop_last=bool(
                data_cfg.get("drop_last", True)
            ),
            seed=rank_seed,
            dinov2_local_crop_size=tuple(
                int(v)
                for v in data_cfg.get(
                    "dinov2_local_crop_size",
                    [96, 96, 96],
                )
            ),
            dinov2_n_local_crops=int(
                data_cfg.get("dinov2_n_local_crops", 4)
            ),
            method_augment=True,
            final_patch_size_override=patch_size,
        )

        val_loader = None

    else:
        train_loader = build_split_loader(
            split_file=args.split_file,
            split="train",
            dataset_root=args.dataset_root,
            plan=plan,
            configuration=args.configuration,
            method=args.method,
            batch_size=batch_size,
            num_workers=num_workers,
            iterations_per_epoch=(
                trainer_cfg.train_iterations_per_epoch
            ),
            spatial_augmentation=bool(
                data_cfg.get("spatial_augmentation", True)
            ),
            intensity_augmentation=(
                dataset_intensity_augmentation
            ),
            pin_memory=bool(
                data_cfg.get("pin_memory", True)
            ),
            seed=rank_seed,
            dinov2_local_crop_size=tuple(
                int(v)
                for v in data_cfg.get(
                    "dinov2_local_crop_size",
                    [96, 96, 96],
                )
            ),
            dinov2_n_local_crops=int(
                data_cfg.get("dinov2_n_local_crops", 4)
            ),
            method_augment=True,
            final_patch_size_override=patch_size,
        )

        val_loader = build_split_loader(
            split_file=args.split_file,
            split="val",
            dataset_root=args.dataset_root,
            plan=plan,
            configuration=args.configuration,
            method=args.method,
            batch_size=batch_size,
            num_workers=num_workers,
            iterations_per_epoch=(
                trainer_cfg.val_iterations_per_epoch
            ),
            spatial_augmentation=False,
            intensity_augmentation=False,
            pin_memory=bool(
                data_cfg.get("pin_memory", True)
            ),
            seed=rank_seed + 100000,
            dinov2_local_crop_size=tuple(
                int(v)
                for v in data_cfg.get(
                    "dinov2_local_crop_size",
                    [96, 96, 96],
                )
            ),
            dinov2_n_local_crops=int(
                data_cfg.get("dinov2_n_local_crops", 4)
            ),
            method_augment=False,
            final_patch_size_override=patch_size,
        )


    optimizer = build_optimizer(
        model,
        optimizer_cfg,
    )

    scheduler = build_scheduler(
        optimizer,
        scheduler_cfg,
        epochs=trainer_cfg.epochs,
    )

    total_params, trainable_params = (
        parameter_count(model)
    )

    resolved = {
        "dataset": plan.dataset_name,
        "plans": plan.plans_name,
        "configuration": args.configuration,
        "data_identifier": (
            preprocessing_cfg.data_identifier
        ),
        "patch_size": patch_size,
        "method": args.method,
        "backbone": args.backbone,
        "batch_size_per_gpu": batch_size,
        "global_batch_size": (
            batch_size * world_size
        ),
        "num_workers_per_rank": num_workers,
        "world_size": world_size,
        "parameters": total_params,
        "trainable_parameters": trainable_params,
        "training_config": args.training_config,
        "epochs": trainer_cfg.epochs,
        "train_iterations_per_epoch": (
            trainer_cfg.train_iterations_per_epoch
        ),
        "val_iterations_per_epoch": (
            trainer_cfg.val_iterations_per_epoch
        ),
        "precision": trainer_cfg.precision,
        "seed": args.seed,
        "optimizer": optimizer_cfg,
        "scheduler": scheduler_cfg,
    }

    if rank == 0:
        print(
            json.dumps(
                resolved,
                indent=2,
                default=str,
            )
        )

    output_dir = Path(trainer_cfg.output_dir)

    if rank == 0:
        output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        with (
            output_dir / "config.json"
        ).open(
            "w",
            encoding="utf-8",
        ) as f:
            json.dump(
                resolved,
                f,
                indent=2,
                default=str,
            )

    if world_size > 1:
        dist.barrier()

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        train_loader=train_loader,
        val_loader=val_loader,
        config=trainer_cfg,
        scheduler=scheduler,
        device=args.device,
    )

    if args.resume is not None:
        trainer.resume(
            args.resume,
            reset_optimizer_scheduler=args.reset_optimizer_scheduler,
        )

        if trainer.is_main_process:
            print(
                f"Resumed from: {args.resume}"
            )
            print(
                "Resume state: "
                f"epoch={trainer.current_epoch}, "
                f"global_step={trainer.global_step}"
            )

    try:
        trainer.fit()
    finally:
        # Stop asynchronous data workers before tearing down DDP.
        # This prevents batchgenerators result threads/processes from
        # surviving into interpreter shutdown.
        for active_loader in (train_loader, val_loader):
            if active_loader is None:
                continue

            close_loader = getattr(active_loader, "close", None)
            if callable(close_loader):
                close_loader()

        cleanup_distributed()


if __name__ == "__main__":
    main()
