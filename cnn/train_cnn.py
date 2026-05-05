"""Train a full-image CNN on clean CAPTCHA images."""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from cnn.common import CHARSET, IMAGE_SIZE, LABEL_LENGTH
from cnn.augmentations import RandomCaptchaAugmenter
from cnn.dataset import CaptchaImageDataset
from cnn.model import CaptchaCNN


LOG_FIELDS = [
    "epoch",
    "train_loss",
    "train_exact_accuracy",
    "train_character_accuracy",
    "val_loss",
    "val_exact_accuracy",
    "val_character_accuracy",
    "learning_rate",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train full-image CAPTCHA CNN.")
    parser.add_argument("--data", default="data/cnn_clean", help="CNN clean train/val data directory.")
    parser.add_argument("--out", default="results/cnn/full_image_clean", help="Output directory.")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument(
        "--augmentation",
        default="none",
        choices=["none", "random_degradation"],
        help="Training augmentation policy. Validation remains clean.",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=25,
        help="Print progress every N batches. Use 0 to print only epoch summaries.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device)

    augmenter = RandomCaptchaAugmenter() if args.augmentation == "random_degradation" else None
    train_dataset = CaptchaImageDataset(Path(args.data) / "train", IMAGE_SIZE, augmenter=augmenter)
    val_dataset = CaptchaImageDataset(Path(args.data) / "val", IMAGE_SIZE)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )

    model = CaptchaCNN().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=2,
    )
    criterion = nn.CrossEntropyLoss()

    config = vars(args).copy()
    config.update(
        {
            "device": str(device),
            "charset": CHARSET,
            "label_length": LABEL_LENGTH,
            "image_size": list(IMAGE_SIZE),
            "train_count": len(train_dataset),
            "val_count": len(val_dataset),
            "architecture": "CaptchaCNN full image, 7 position heads",
            "augmentation": args.augmentation,
        }
    )
    (out_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(
        f"Training CNN on {len(train_dataset)} train / {len(val_dataset)} val images "
        f"using device={device}, batch_size={args.batch_size}, augmentation={args.augmentation}"
    )

    best_val_exact = -1.0
    epochs_without_improvement = 0
    log_rows: list[dict[str, str]] = []

    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs} - training")
        train_metrics = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer,
            epoch=epoch,
            phase="train",
            progress_every=args.progress_every,
        )
        print(f"Epoch {epoch}/{args.epochs} - validation")
        val_metrics = run_epoch(
            model,
            val_loader,
            criterion,
            device,
            optimizer=None,
            epoch=epoch,
            phase="val",
            progress_every=args.progress_every,
        )
        scheduler.step(val_metrics["exact_accuracy"])
        learning_rate = optimizer.param_groups[0]["lr"]

        row = {
            "epoch": epoch,
            "train_loss": format_float(train_metrics["loss"]),
            "train_exact_accuracy": format_float(train_metrics["exact_accuracy"]),
            "train_character_accuracy": format_float(train_metrics["character_accuracy"]),
            "val_loss": format_float(val_metrics["loss"]),
            "val_exact_accuracy": format_float(val_metrics["exact_accuracy"]),
            "val_character_accuracy": format_float(val_metrics["character_accuracy"]),
            "learning_rate": format_float(learning_rate),
        }
        log_rows.append(row)
        write_log(out_dir / "training_log.csv", log_rows)
        save_checkpoint(out_dir / "last.pt", model, optimizer, epoch, config, row)

        print(
            f"epoch={epoch:03d} summary "
            f"train_exact={row['train_exact_accuracy']} "
            f"train_char={row['train_character_accuracy']} "
            f"val_exact={row['val_exact_accuracy']} "
            f"val_char={row['val_character_accuracy']} "
            f"train_loss={row['train_loss']} "
            f"val_loss={row['val_loss']} "
            f"lr={row['learning_rate']}"
        )

        if val_metrics["exact_accuracy"] > best_val_exact:
            best_val_exact = val_metrics["exact_accuracy"]
            epochs_without_improvement = 0
            save_checkpoint(out_dir / "best.pt", model, optimizer, epoch, config, row)
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= args.patience:
            print(f"Early stopping after {epoch} epochs.")
            break

    print(f"Best validation exact accuracy: {best_val_exact:.4f}")
    print(f"Wrote model artifacts to {out_dir}")


def run_epoch(
    model: CaptchaCNN,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    epoch: int,
    phase: str,
    progress_every: int,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_images = 0
    exact_correct = 0
    char_correct = 0
    total_chars = 0
    started = time.perf_counter()

    total_batches = len(loader)
    dataset_size = len(loader.dataset)

    for batch_index, (images, targets, _) in enumerate(loader, start=1):
        images = images.to(device)
        targets = targets.to(device)
        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = sequence_loss(logits, targets, criterion)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

        batch_size = images.size(0)
        total_loss += float(loss.detach().cpu()) * batch_size
        predictions = logits.argmax(dim=-1)
        exact_correct += int((predictions == targets).all(dim=1).sum().detach().cpu())
        char_correct += int((predictions == targets).sum().detach().cpu())
        total_images += batch_size
        total_chars += targets.numel()

        if should_print_progress(batch_index, total_batches, progress_every):
            elapsed = time.perf_counter() - started
            images_per_second = total_images / max(elapsed, 1e-9)
            print(
                f"  {phase} epoch={epoch:03d} "
                f"batch={batch_index}/{total_batches} "
                f"images={total_images}/{dataset_size} "
                f"loss={total_loss / max(total_images, 1):.4f} "
                f"exact={exact_correct / max(total_images, 1):.4f} "
                f"char={char_correct / max(total_chars, 1):.4f} "
                f"speed={images_per_second:.1f} img/s",
                flush=True,
            )

    return {
        "loss": total_loss / max(total_images, 1),
        "exact_accuracy": exact_correct / max(total_images, 1),
        "character_accuracy": char_correct / max(total_chars, 1),
    }


def should_print_progress(batch_index: int, total_batches: int, progress_every: int) -> bool:
    if progress_every <= 0:
        return batch_index == total_batches
    return batch_index == 1 or batch_index % progress_every == 0 or batch_index == total_batches


def sequence_loss(logits: torch.Tensor, targets: torch.Tensor, criterion: nn.Module) -> torch.Tensor:
    losses = [criterion(logits[:, position, :], targets[:, position]) for position in range(LABEL_LENGTH)]
    return torch.stack(losses).mean()


def save_checkpoint(
    path: Path,
    model: CaptchaCNN,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    config: dict[str, object],
    metrics: dict[str, str],
) -> None:
    torch.save(
        {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "config": config,
            "metrics": metrics,
        },
        path,
    )


def write_log(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=LOG_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(requested)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def format_float(value: float) -> str:
    return f"{value:.6f}"


if __name__ == "__main__":
    main()
