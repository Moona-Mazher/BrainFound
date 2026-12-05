#!/usr/bin/env python3
"""Train 3D-BrainFound on NACC MRI classification."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from downstream.classification.datasets.nacc import (
    NACCDataset,
    LABEL_MAP,
)
from brainfound import load_pretrained


class Classifier(torch.nn.Module):

    def __init__(self, checkpoint, frozen):

        super().__init__()

        self.frozen = frozen

        self.encoder = load_pretrained(
            checkpoint,
            device="cpu",
            freeze=frozen,
        )

        self.head = torch.nn.Linear(720, 3)

    def train(self, mode=True):

        super().train(mode)

        if self.frozen:
            self.encoder.eval()

        return self

    def forward(self, x):

        if self.frozen:
            with torch.no_grad():
                features = self.encoder.forward_pooled(x)
        else:
            features = self.encoder.forward_pooled(x)

        return self.head(features)


def classification_metrics(labels, probabilities):

    labels = np.asarray(labels)
    probabilities = np.asarray(probabilities)

    predictions = probabilities.argmax(axis=1)

    confusion = np.zeros((3, 3), dtype=np.int64)

    np.add.at(confusion, (labels, predictions), 1)

    recalls = []
    f1_scores = []
    auc_scores = []

    for c in range(3):

        tp = confusion[c, c]
        fp = confusion[:, c].sum() - tp
        fn = confusion[c, :].sum() - tp

        if tp + fn:
            recalls.append(tp / (tp + fn))

        denominator = 2 * tp + fp + fn

        if denominator:
            f1_scores.append(2 * tp / denominator)

        # One-versus-rest AUC, including tied scores.
        positive = probabilities[labels == c, c]
        negative = probabilities[labels != c, c]

        if len(positive) and len(negative):

            difference = (
                positive[:, None] - negative[None, :]
            )

            auc = (
                (difference > 0).mean()
                + 0.5 * (difference == 0).mean()
            )

            auc_scores.append(float(auc))

    return {
        "accuracy": float(
            (predictions == labels).mean()
        ),
        "balanced_accuracy": float(np.mean(recalls)),
        "macro_f1": float(np.mean(f1_scores)),
        "macro_auc_ovr": (
            float(np.mean(auc_scores))
            if len(auc_scores) == 3 else None
        ),
        "confusion_matrix": confusion.tolist(),
    }


def run_epoch(
    model,
    loader,
    device,
    class_weights,
    optimizer=None,
    bf16=True,
):

    training = optimizer is not None

    model.train(training)

    total_loss = 0.0
    total_samples = 0

    labels_all = []
    probabilities_all = []

    for images, labels in tqdm(
        loader,
        desc="Train" if training else "Validation",
    ):

        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):

            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=bf16,
            ):

                logits = model(images)

                loss = F.cross_entropy(
                    logits,
                    labels,
                    weight=class_weights,
                )

            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite loss")

            if training:

                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=1.0,
                    error_if_nonfinite=True,
                )

                optimizer.step()

        total_loss += loss.item() * labels.size(0)
        total_samples += labels.size(0)

        labels_all.extend(labels.cpu().tolist())

        probabilities_all.extend(
            logits.detach().float()
            .softmax(dim=1).cpu().tolist()
        )

    metrics = classification_metrics(
        labels_all,
        probabilities_all,
    )

    metrics["loss"] = total_loss / total_samples

    return metrics


def main():

    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--train-csv", type=Path, required=True)
    parser.add_argument("--val-csv", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)

    parser.add_argument(
        "--mode",
        choices=["linear_probe", "finetune"],
        default="linear_probe",
    )

    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--encoder-lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--samples-per-class", type=int)

    parser.add_argument(
        "--precision",
        choices=["fp32", "bf16"],
        default="bf16",
    )

    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    bf16 = (
        args.precision == "bf16"
        and device.type == "cuda"
    )

    train = NACCDataset(
        args.data_root,
        args.train_csv,
        samples_per_class=args.samples_per_class,
        seed=args.seed,
    )

    val = NACCDataset(
        args.data_root,
        args.val_csv,
        samples_per_class=args.samples_per_class,
        seed=args.seed,
    )

    if train.subjects & val.subjects:
        raise ValueError("Subject leakage detected")

    print("Training images:", len(train))
    print("Validation images:", len(val))
    print("Subject overlap: 0")

    train_loader = DataLoader(
        train,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        generator=torch.Generator().manual_seed(args.seed),
    )

    val_loader = DataLoader(
        val,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    counts = np.bincount(train.labels, minlength=3)

    if np.any(counts == 0):
        raise ValueError("Missing training class")

    class_weights = torch.tensor(
        len(train) / (3 * counts),
        dtype=torch.float32,
        device=device,
    )

    frozen = args.mode == "linear_probe"

    model = Classifier(
        args.checkpoint,
        frozen=frozen,
    ).to(device)

    groups = [
        {
            "params": model.head.parameters(),
            "lr": args.head_lr,
        }
    ]

    if not frozen:
        groups.append({
            "params": model.encoder.parameters(),
            "lr": args.encoder_lr,
        })

    optimizer = torch.optim.AdamW(
        groups,
        weight_decay=args.weight_decay,
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)

    config = {
        k: str(v) if isinstance(v, Path) else v
        for k, v in vars(args).items()
    }

    config["label_map"] = LABEL_MAP
    config["input_shape"] = [192, 192, 160]

    with (args.output_dir / "config.json").open("w") as f:
        json.dump(config, f, indent=2)

    history = []
    best_score = -1.0

    for epoch in range(1, args.epochs + 1):

        train_metrics = run_epoch(
            model,
            train_loader,
            device,
            class_weights,
            optimizer=optimizer,
            bf16=bf16,
        )

        val_metrics = run_epoch(
            model,
            val_loader,
            device,
            class_weights,
            bf16=bf16,
        )

        result = {
            "epoch": epoch,
            "train": train_metrics,
            "validation": val_metrics,
            "learning_rates": [
                group["lr"]
                for group in optimizer.param_groups
            ],
        }

        history.append(result)

        print(json.dumps(result, indent=2), flush=True)

        scheduler.step()

        score = val_metrics["balanced_accuracy"]

        improved = score > best_score

        if improved:
            best_score = score

        checkpoint = {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "best_balanced_accuracy": best_score,
            "config": config,
            "history": history,
        }

        torch.save(
            checkpoint,
            args.output_dir / "checkpoint_latest.pth",
        )

        if improved:
            torch.save(
                checkpoint,
                args.output_dir / "checkpoint_best.pth",
            )

        with (args.output_dir / "history.json").open("w") as f:
            json.dump(history, f, indent=2)

    print("NACC CLASSIFICATION COMPLETED")


if __name__ == "__main__":
    main()
