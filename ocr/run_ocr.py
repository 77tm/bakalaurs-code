"""Run Tesseract OCR over generated CAPTCHA datasets and write analysis reports."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.dataset import CaptchaSample, discover_dataset
from evaluation.metrics import (
    PREDICTION_FIELDNAMES,
    prediction_row,
    read_predictions,
    write_all_reports,
)
from evaluation.text import normalize_prediction


DEFAULT_MODEL_NAME = "tesseract_lstm"
DEFAULT_TESSERACT_CONFIG = [
    "-l",
    "eng",
    "--oem",
    "1",
    "--psm",
    "7",
    "-c",
    "tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz",
    "-c",
    "load_system_dawg=0",
    "-c",
    "load_freq_dawg=0",
]


@dataclass(frozen=True)
class OcrResult:
    sample: CaptchaSample
    raw_prediction: str
    normalized_prediction: str
    invalid_removed_count: int
    runtime_ms: float
    status: str
    error: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Tesseract OCR on CAPTCHA datasets.")
    parser.add_argument("--dataset", default="dataset", help="Generated CAPTCHA dataset directory.")
    parser.add_argument(
        "--out",
        default="results/ocr/tesseract_lstm",
        help="Directory for OCR predictions and reports.",
    )
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    parser.add_argument("--limit", type=int, default=None, help="Evaluate only the first N samples.")
    parser.add_argument(
        "--degradations",
        nargs="*",
        default=None,
        help="Optional degradation names to evaluate, e.g. clean blur pixel_loss.",
    )
    parser.add_argument(
        "--intensities",
        nargs="*",
        default=None,
        help="Optional intensity names to evaluate, e.g. 0 10 20.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Ignore existing predictions.csv and rerun all selected samples.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse existing completed rows from predictions.csv and run missing samples.",
    )
    parser.add_argument("--tesseract-bin", default="tesseract")
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--psm", default="7", help="Tesseract page segmentation mode.")
    parser.add_argument("--timeout", type=float, default=30.0, help="Per-image timeout in seconds.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_dir = Path(args.dataset)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    tesseract_path = shutil.which(args.tesseract_bin)
    if tesseract_path is None:
        raise SystemExit(f"Could not find Tesseract binary: {args.tesseract_bin}")

    version = tesseract_version(args.tesseract_bin)
    degradations = set(args.degradations) if args.degradations else None
    intensities = set(args.intensities) if args.intensities else None
    samples = discover_dataset(
        dataset_dir,
        degradations=degradations,
        intensities=intensities,
        limit=args.limit,
    )
    if not samples:
        raise SystemExit("No CAPTCHA images matched the requested filters.")

    predictions_path = out_dir / "predictions.csv"
    existing_rows = [] if args.force else read_predictions(predictions_path)
    reusable_rows = reusable_prediction_rows(existing_rows, samples) if args.resume and not args.force else []
    completed_keys = {prediction_key(row) for row in reusable_rows}
    pending_samples = [sample for sample in samples if sample_key(sample) not in completed_keys]

    print(f"Tesseract: {version.splitlines()[0] if version else args.tesseract_bin}")
    print(f"Samples selected: {len(samples)}")
    print(f"Reused from previous run: {len(reusable_rows)}")
    print(f"Pending OCR runs: {len(pending_samples)}")

    config = tesseract_config(psm=args.psm)
    new_rows = run_samples(
        samples=pending_samples,
        tesseract_bin=args.tesseract_bin,
        config=config,
        model_name=args.model_name,
        timeout=args.timeout,
        workers=args.workers,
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
        "method": "ocr",
        "model": args.model_name,
        "tesseract_version": version.splitlines()[0] if version else "unknown",
        "dataset": str(dataset_dir),
        "samples": str(len(all_rows)),
        "workers": str(args.workers),
        "config": " ".join(config),
    }
    write_all_reports(out_dir, all_rows, run_info)
    print(f"Wrote OCR reports to {out_dir}")


def tesseract_config(psm: str) -> list[str]:
    config = list(DEFAULT_TESSERACT_CONFIG)
    psm_index = config.index("--psm") + 1
    config[psm_index] = str(psm)
    return config


def run_samples(
    samples: list[CaptchaSample],
    tesseract_bin: str,
    config: list[str],
    model_name: str,
    timeout: float,
    workers: int,
) -> list[dict[str, str]]:
    if not samples:
        return []

    rows: list[dict[str, str]] = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        future_to_sample = {
            executor.submit(run_tesseract, tesseract_bin, config, sample, timeout): sample
            for sample in samples
        }
        completed = 0
        for future in as_completed(future_to_sample):
            result = future.result()
            completed += 1
            rows.append(
                prediction_row(
                    method="ocr",
                    model=model_name,
                    sample_id=result.sample.sample_id,
                    label=result.sample.label,
                    image_path=result.sample.relative_path,
                    degradation=result.sample.degradation,
                    intensity=result.sample.intensity,
                    raw_prediction=result.raw_prediction,
                    prediction=result.normalized_prediction,
                    invalid_removed_count=result.invalid_removed_count,
                    runtime_ms=result.runtime_ms,
                    status=result.status,
                    error=result.error,
                )
            )
            if completed % 25 == 0 or completed == len(samples):
                print(f"OCR completed {completed}/{len(samples)}")
    return rows


def run_tesseract(
    tesseract_bin: str,
    config: list[str],
    sample: CaptchaSample,
    timeout: float,
) -> OcrResult:
    command = [tesseract_bin, str(sample.image_path), "stdout", *config]
    started = time.perf_counter()
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        runtime_ms = (time.perf_counter() - started) * 1000
        raw_prediction = completed.stdout
        normalized, removed = normalize_prediction(raw_prediction)
        status = "ok" if completed.returncode == 0 else f"error:{completed.returncode}"
        return OcrResult(
            sample=sample,
            raw_prediction=raw_prediction,
            normalized_prediction=normalized,
            invalid_removed_count=removed,
            runtime_ms=runtime_ms,
            status=status,
            error=completed.stderr.strip(),
        )
    except subprocess.TimeoutExpired as exc:
        runtime_ms = (time.perf_counter() - started) * 1000
        raw_prediction = exc.stdout or ""
        normalized, removed = normalize_prediction(raw_prediction)
        return OcrResult(
            sample=sample,
            raw_prediction=raw_prediction,
            normalized_prediction=normalized,
            invalid_removed_count=removed,
            runtime_ms=runtime_ms,
            status="timeout",
            error=str(exc),
        )


def tesseract_version(tesseract_bin: str) -> str:
    completed = subprocess.run(
        [tesseract_bin, "--version"],
        capture_output=True,
        text=True,
        check=False,
    )
    return completed.stdout.strip()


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


def sort_intensity(value: str) -> tuple[int, float | str]:
    try:
        return (0, float(value))
    except ValueError:
        return (1, value)


def sort_degradation(value: str) -> tuple[int, str]:
    return (0, value) if value == "clean" else (1, value)


if __name__ == "__main__":
    main()
