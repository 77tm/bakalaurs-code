"""Run a trained CNN over clean/degraded CAPTCHA evaluation images."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from cnn.common import CHARSET, IMAGE_SIZE, decode_indices
from cnn.dataset import load_image_tensor
from cnn.model import CaptchaCNN
from evaluation.dataset import CaptchaSample, discover_dataset
from evaluation.metrics import (
    PREDICTION_FIELDNAMES,
    prediction_row,
    read_predictions,
    write_all_reports,
)


class EvaluationDataset(Dataset):
    def __init__(self, samples: list[CaptchaSample]) -> None:
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, CaptchaSample]:
        sample = self.samples[index]
        return load_image_tensor(sample.image_path, IMAGE_SIZE), sample


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate trained CNN on CAPTCHA datasets.")
    parser.add_argument("--dataset", default="dataset")
    parser.add_argument("--checkpoint", default="results/cnn/full_image_clean/best.pt")
    parser.add_argument("--out", default="results/cnn/full_image_clean_eval")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--degradations", nargs="*", default=None)
    parser.add_argument("--intensities", nargs="*", default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_dir = Path(args.dataset)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device)

    degradations = set(args.degradations) if args.degradations else None
    intensities = set(args.intensities) if args.intensities else None
    samples = discover_dataset(dataset_dir, degradations=degradations, intensities=intensities, limit=args.limit)
    if not samples:
        raise SystemExit("No CAPTCHA images matched the requested filters.")

    checkpoint_path = Path(args.checkpoint)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = CaptchaCNN().to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    predictions_path = out_dir / "predictions.csv"
    existing_rows = [] if args.force else read_predictions(predictions_path)
    reusable_rows = reusable_prediction_rows(existing_rows, samples) if args.resume and not args.force else []
    completed_keys = {prediction_key(row) for row in reusable_rows}
    pending_samples = [sample for sample in samples if sample_key(sample) not in completed_keys]

    print(f"Checkpoint: {checkpoint_path}")
    print(f"Device: {device}")
    print(f"Samples selected: {len(samples)}")
    print(f"Reused from previous run: {len(reusable_rows)}")
    print(f"Pending CNN predictions: {len(pending_samples)}")

    new_rows = run_predictions(
        model=model,
        samples=pending_samples,
        batch_size=args.batch_size,
        workers=args.workers,
        device=device,
        model_name=checkpoint_path.parent.name,
    )
    all_rows = sorted(
        reusable_rows + new_rows,
        key=lambda row: (
            sort_degradation(row["degradation"]),
            sort_intensity(row["intensity"]),
            row["sample_id"],
        ),
    )
    run_info = {
        "method": "cnn",
        "model": checkpoint_path.parent.name,
        "checkpoint": str(checkpoint_path),
        "checkpoint_epoch": str(checkpoint.get("epoch", "unknown")),
        "dataset": str(dataset_dir),
        "samples": str(len(all_rows)),
        "device": str(device),
        "architecture": f"full-image CNN with seven {len(CHARSET)}-class output heads",
    }
    write_all_reports(out_dir, all_rows, run_info)
    print(f"Wrote CNN reports to {out_dir}")


def run_predictions(
    model: CaptchaCNN,
    samples: list[CaptchaSample],
    batch_size: int,
    workers: int,
    device: torch.device,
    model_name: str,
) -> list[dict[str, str]]:
    if not samples:
        return []

    loader = DataLoader(
        EvaluationDataset(samples),
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        collate_fn=collate_batch,
        pin_memory=device.type == "cuda",
    )
    rows: list[dict[str, str]] = []
    completed = 0
    with torch.no_grad():
        for images, batch_samples in loader:
            images = images.to(device)
            started = time.perf_counter()
            logits = model(images)
            runtime_ms_per_image = (time.perf_counter() - started) * 1000 / max(1, len(batch_samples))
            predictions = logits.argmax(dim=-1).detach().cpu().tolist()
            for indices, sample in zip(predictions, batch_samples, strict=True):
                prediction = decode_indices(indices)
                rows.append(
                    prediction_row(
                        method="cnn",
                        model=model_name,
                        sample_id=sample.sample_id,
                        label=sample.label,
                        image_path=sample.relative_path,
                        degradation=sample.degradation,
                        intensity=sample.intensity,
                        raw_prediction=prediction,
                        prediction=prediction,
                        invalid_removed_count=0,
                        runtime_ms=runtime_ms_per_image,
                        status="ok",
                        error="",
                    )
                )
            completed += len(batch_samples)
            if completed % 1000 == 0 or completed == len(samples):
                print(f"CNN predicted {completed}/{len(samples)}")
    return rows


def collate_batch(batch: list[tuple[torch.Tensor, CaptchaSample]]) -> tuple[torch.Tensor, list[CaptchaSample]]:
    images = torch.stack([item[0] for item in batch])
    samples = [item[1] for item in batch]
    return images, samples


def reusable_prediction_rows(
    existing_rows: list[dict[str, str]],
    samples: list[CaptchaSample],
) -> list[dict[str, str]]:
    requested = {sample_key(sample) for sample in samples}
    reusable = []
    seen = set()
    for row in existing_rows:
        key = prediction_key(row)
        if key in requested and key not in seen:
            reusable.append({field: row.get(field, "") for field in PREDICTION_FIELDNAMES})
            seen.add(key)
    return reusable


def sample_key(sample: CaptchaSample) -> tuple[str, str, str]:
    return (sample.relative_path, sample.degradation, sample.intensity)


def prediction_key(row: dict[str, str]) -> tuple[str, str, str]:
    return (row["image_path"], row["degradation"], row["intensity"])


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(requested)


def sort_intensity(value: str) -> tuple[int, float | str]:
    try:
        return (0, float(value))
    except ValueError:
        return (1, value)


def sort_degradation(value: str) -> tuple[int, str]:
    return (0, value) if value == "clean" else (1, value)


if __name__ == "__main__":
    main()
