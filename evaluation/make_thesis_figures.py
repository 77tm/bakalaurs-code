"""Create comparison figures from OCR/CNN evaluation outputs.

The script consumes the shared evaluation files produced by `ocr/run_ocr.py`
and `cnn/predict_cnn.py`, then adds bootstrap confidence intervals and compact
robustness scores.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class RunSpec:
    key: str
    label: str
    path: Path


DEFAULT_RUNS = (
    RunSpec("ocr", "OCR Tesseract LSTM", Path("results/ocr/tesseract_lstm")),
    RunSpec("cnn_clean", "CNN clean-trained", Path("results/cnn/full_image_clean_eval")),
    RunSpec("cnn_augmented", "CNN augmented-trained", Path("results/cnn/full_image_augmented_eval")),
)

METHOD_COLORS = {
    "ocr": "#4C78A8",
    "cnn_clean": "#F58518",
    "cnn_augmented": "#54A24B",
}

METHOD_MARKERS = {
    "ocr": "o",
    "cnn_clean": "s",
    "cnn_augmented": "^",
}

DEGRADATION_ORDER = [
    "clean",
    "blur",
    "resize_degradation",
    "pixel_loss",
    "threshold_error",
    "noise_background",
    "noise_full",
    "occlusion_white",
    "occlusion_black",
    "erosion",
    "dilation",
]

DEGRADATION_LABELS = {
    "clean": "Clean",
    "blur": "Blur",
    "resize_degradation": "Resize",
    "pixel_loss": "Pixel loss",
    "threshold_error": "Threshold error",
    "noise_background": "Background noise",
    "noise_full": "Full-image noise",
    "occlusion_white": "White occlusion",
    "occlusion_black": "Black occlusion",
    "erosion": "Erosion",
    "dilation": "Dilation",
}

X_AXIS_LABELS = {
    "blur": "Gaussian blur radius",
    "resize_degradation": "Downscale kept (%)",
    "pixel_loss": "Foreground pixels removed (%)",
    "threshold_error": "Threshold delta from 128",
    "noise_background": "Background pixels corrupted (%)",
    "noise_full": "All pixels corrupted (%)",
    "occlusion_white": "Text area covered (%)",
    "occlusion_black": "Text area covered (%)",
    "erosion": "Erosion level",
    "dilation": "Dilation level",
}

NUMERIC_FIELDS = [
    "exact_match_accuracy",
    "character_accuracy",
    "cer",
    "normalized_levenshtein",
    "mean_edit_distance",
    "substitution_rate",
    "insertion_rate",
    "deletion_rate",
    "length_correct_rate",
    "blank_output_rate",
    "invalid_removed_rate",
    "avg_runtime_ms",
]

LONG_FIELDNAMES = [
    "method_key",
    "method",
    "degradation",
    "intensity",
    "n",
    *NUMERIC_FIELDS,
]

METRIC_LABELS = {
    "exact_match_accuracy": "Exact CAPTCHA accuracy",
    "character_accuracy": "Character accuracy",
    "cer": "Character error rate",
}

BOOTSTRAP_METRICS = ["exact_match_accuracy", "character_accuracy", "cer"]

CI_FIELDNAMES = [
    "method_key",
    "method",
    "degradation",
    "intensity",
    "n",
    "bootstrap_samples",
    "ci_level",
    "exact_match_accuracy",
    "exact_match_accuracy_ci_low",
    "exact_match_accuracy_ci_high",
    "character_accuracy",
    "character_accuracy_ci_low",
    "character_accuracy_ci_high",
    "cer",
    "cer_ci_low",
    "cer_ci_high",
]

AUC_FIELDNAMES = [
    "method_key",
    "method",
    "degradation",
    "metric",
    "n_points",
    "x_start",
    "x_end",
    "robustness_auc",
    "robustness_auc_percent",
    "baseline_value",
    "worst_value",
    "worst_intensity",
]


def main() -> None:
    args = parse_args()
    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "intensity_curves").mkdir(exist_ok=True)

    runs = [
        RunSpec("ocr", "OCR Tesseract LSTM", args.ocr_dir),
        RunSpec("cnn_clean", "CNN clean-trained", args.cnn_clean_dir),
        RunSpec("cnn_augmented", "CNN augmented-trained", args.cnn_augmented_dir),
    ]
    rows = load_all_summaries(runs)
    confusions = load_all_confusions(runs)
    prediction_groups = load_prediction_groups(runs)

    comparison_rows = sorted(rows, key=long_row_sort_key)
    write_csv(out_dir / "comparison_by_condition.csv", comparison_rows, LONG_FIELDNAMES)
    write_csv(out_dir / "overall_metrics.csv", overall_rows(comparison_rows), LONG_FIELDNAMES)

    ci_rows = bootstrap_confidence_intervals(
        prediction_groups,
        bootstrap_samples=args.bootstrap_samples,
        ci_level=args.ci_level,
        seed=args.bootstrap_seed,
    )
    write_csv(out_dir / "condition_confidence_intervals.csv", ci_rows, CI_FIELDNAMES)
    ci_lookup = confidence_lookup(ci_rows)

    means = degradation_means(comparison_rows)
    write_csv(out_dir / "degradation_means.csv", means, ["method_key", "method", "degradation", "n_conditions", *NUMERIC_FIELDS])

    auc_rows = robustness_auc_scores(comparison_rows)
    write_csv(out_dir / "robustness_auc.csv", auc_rows, AUC_FIELDNAMES)

    drops = robustness_drops(comparison_rows)
    write_csv(
        out_dir / "robustness_drops.csv",
        drops,
        [
            "method_key",
            "method",
            "degradation",
            "baseline_intensity",
            "baseline_exact_match_accuracy",
            "worst_intensity",
            "worst_exact_match_accuracy",
            "exact_drop_pp",
            "baseline_character_accuracy",
            "worst_character_accuracy",
            "character_drop_pp",
            "clean_exact_match_accuracy",
            "clean_to_worst_exact_drop_pp",
            "clean_character_accuracy",
            "clean_to_worst_character_drop_pp",
        ],
    )

    top_confusions = write_top_confusions(out_dir, confusions)

    plt = configure_matplotlib(Path(os.environ.get("TMPDIR", "/tmp")) / "captcha_bak_matplotlib_cache")
    plot_overall_accuracy(plt, comparison_rows, ci_lookup, out_dir, args.image_format, args.dpi)
    plot_clean_baseline(plt, comparison_rows, ci_lookup, out_dir, args.image_format, args.dpi)
    plot_degradation_means(plt, means, "exact_match_accuracy", out_dir, args.image_format, args.dpi)
    plot_degradation_means(plt, means, "character_accuracy", out_dir, args.image_format, args.dpi)
    plot_robustness_auc(plt, auc_rows, "exact_match_accuracy", out_dir, args.image_format, args.dpi)
    plot_robustness_auc(plt, auc_rows, "character_accuracy", out_dir, args.image_format, args.dpi)
    plot_drop_bars(
        plt,
        drops,
        "exact_drop_pp",
        "Exact-Match Accuracy Drop From Family Baseline To Worst Intensity",
        "exact_accuracy_drop_by_degradation",
        out_dir,
        args.image_format,
        args.dpi,
    )
    plot_drop_bars(
        plt,
        drops,
        "clean_to_worst_exact_drop_pp",
        "Exact-Match Accuracy Drop From Clean Baseline To Worst Intensity",
        "clean_to_worst_exact_accuracy_drop_by_degradation",
        out_dir,
        args.image_format,
        args.dpi,
    )
    plot_failure_modes(plt, comparison_rows, out_dir, args.image_format, args.dpi)
    plot_condition_heatmap(plt, comparison_rows, "exact_match_accuracy", out_dir, args.image_format, args.dpi)
    plot_condition_heatmap(plt, comparison_rows, "cer", out_dir, args.image_format, args.dpi)
    plot_top_substitutions(plt, confusions, out_dir, args.image_format, args.dpi)
    plot_intensity_curves(plt, comparison_rows, ci_lookup, out_dir, args.image_format, args.dpi)
    plot_metric_grids(plt, comparison_rows, ci_lookup, out_dir, args.image_format, args.dpi)

    write_thesis_summary(
        out_dir / "thesis_summary.md",
        comparison_rows,
        means,
        drops,
        auc_rows,
        top_confusions,
        args.image_format,
        args.bootstrap_samples,
        args.ci_level,
    )
    print(f"Wrote thesis figures and comparison tables to {out_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ocr-dir", type=Path, default=DEFAULT_RUNS[0].path)
    parser.add_argument("--cnn-clean-dir", type=Path, default=DEFAULT_RUNS[1].path)
    parser.add_argument("--cnn-augmented-dir", type=Path, default=DEFAULT_RUNS[2].path)
    parser.add_argument("--out", type=Path, default=Path("results/thesis_figures"))
    parser.add_argument("--image-format", choices=["png", "svg", "pdf"], default="png")
    parser.add_argument("--dpi", type=int, default=180)
    parser.add_argument("--bootstrap-samples", type=int, default=500)
    parser.add_argument("--bootstrap-seed", type=int, default=20260504)
    parser.add_argument("--ci-level", type=float, default=0.95)
    return parser.parse_args()


def configure_matplotlib(cache_dir: Path) -> Any:
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(cache_dir.resolve()))
    os.environ.setdefault("XDG_CACHE_HOME", str(cache_dir.resolve()))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#333333",
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": "#DDDDDD",
            "grid.linewidth": 0.7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 10,
            "axes.titlesize": 13,
            "axes.labelsize": 10,
            "legend.frameon": False,
            "savefig.bbox": "tight",
        }
    )
    return plt


def load_all_summaries(runs: list[RunSpec]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for run in runs:
        path = run.path / "summary_by_condition.csv"
        if not path.exists():
            raise SystemExit(f"Missing summary file for {run.label}: {path}")
        with path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                rows.append(normalize_summary_row(row, run))
    return rows


def normalize_summary_row(row: dict[str, str], run: RunSpec) -> dict[str, Any]:
    output: dict[str, Any] = {
        "method_key": run.key,
        "method": run.label,
        "degradation": row["degradation"],
        "intensity": row["intensity"],
        "n": int(float(row.get("n", 0) or 0)),
    }
    for field in NUMERIC_FIELDS:
        output[field] = float(row.get(field, 0) or 0)
    return output


def load_all_confusions(runs: list[RunSpec]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for run in runs:
        path = run.path / "character_confusion.csv"
        if not path.exists():
            continue
        with path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                rows.append(
                    {
                        "method_key": run.key,
                        "method": run.label,
                        "degradation": row["degradation"],
                        "intensity": row["intensity"],
                        "target_char": row["target_char"],
                        "predicted_char": row["predicted_char"],
                        "operation": row["operation"],
                        "count": int(float(row["count"])),
                    }
                )
    return rows


def load_prediction_groups(runs: list[RunSpec]) -> dict[tuple[str, str, str], dict[str, Any]]:
    grouped: dict[tuple[str, str, str], dict[str, Any]] = {}
    overall_buffers: dict[str, dict[str, Any]] = {}
    for run in runs:
        path = run.path / "predictions.csv"
        if not path.exists():
            raise SystemExit(f"Missing prediction file for {run.label}: {path}")
        overall_buffers[run.key] = new_prediction_bucket(run)
        with path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                if row.get("status", "ok") != "ok":
                    continue
                key = (run.key, row["degradation"], row["intensity"])
                bucket = grouped.setdefault(key, new_prediction_bucket(run))
                append_prediction(bucket, row)
                append_prediction(overall_buffers[run.key], row)

    for method_key, bucket in overall_buffers.items():
        grouped[(method_key, "overall", "all")] = bucket
    return grouped


def new_prediction_bucket(run: RunSpec) -> dict[str, Any]:
    return {
        "method_key": run.key,
        "method": run.label,
        "exact_match_accuracy": [],
        "character_accuracy": [],
        "cer": [],
    }


def append_prediction(bucket: dict[str, Any], row: dict[str, str]) -> None:
    bucket["exact_match_accuracy"].append(float(row["exact_match"]))
    bucket["character_accuracy"].append(float(row["character_accuracy"]))
    bucket["cer"].append(float(row["cer"]))


def bootstrap_confidence_intervals(
    groups: dict[tuple[str, str, str], dict[str, Any]],
    bootstrap_samples: int,
    ci_level: float,
    seed: int,
) -> list[dict[str, Any]]:
    import numpy as np

    if bootstrap_samples <= 0:
        raise SystemExit("--bootstrap-samples must be greater than 0")
    if not 0 < ci_level < 1:
        raise SystemExit("--ci-level must be between 0 and 1")

    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    for (method_key, degradation, intensity), bucket in sorted(groups.items(), key=lambda item: (method_sort_key(item[0][0]), degradation_sort_key(item[0][1]), intensity_sort_key(item[0][1], item[0][2]))):
        matrix = np.column_stack([np.asarray(bucket[metric], dtype=float) for metric in BOOTSTRAP_METRICS])
        means = matrix.mean(axis=0)
        lows, highs = bootstrap_ci_matrix(matrix, bootstrap_samples, ci_level, rng)
        output: dict[str, Any] = {
            "method_key": method_key,
            "method": bucket["method"],
            "degradation": degradation,
            "intensity": intensity,
            "n": int(matrix.shape[0]),
            "bootstrap_samples": bootstrap_samples,
            "ci_level": ci_level,
        }
        for index, metric in enumerate(BOOTSTRAP_METRICS):
            output[metric] = float(means[index])
            output[f"{metric}_ci_low"] = float(lows[index])
            output[f"{metric}_ci_high"] = float(highs[index])
        rows.append(output)
    return rows


def bootstrap_ci_matrix(matrix: Any, bootstrap_samples: int, ci_level: float, rng: Any) -> tuple[Any, Any]:
    import numpy as np

    n = matrix.shape[0]
    if n == 0:
        nan = np.full(matrix.shape[1], np.nan)
        return nan, nan
    if n == 1:
        return matrix[0], matrix[0]

    means = np.empty((bootstrap_samples, matrix.shape[1]), dtype=float)
    chunk_size = 50
    for start in range(0, bootstrap_samples, chunk_size):
        take = min(chunk_size, bootstrap_samples - start)
        indexes = rng.integers(0, n, size=(take, n))
        means[start : start + take] = matrix[indexes].mean(axis=1)
    tail = (1.0 - ci_level) / 2.0
    return np.quantile(means, [tail, 1.0 - tail], axis=0)


def confidence_lookup(rows: list[dict[str, Any]]) -> dict[tuple[str, str, str], dict[str, Any]]:
    return {
        (row["method_key"], row["degradation"], row["intensity"]): row
        for row in rows
    }


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: format_csv_value(row.get(field, "")) for field in fieldnames})


def format_csv_value(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def overall_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [row for row in rows if row["degradation"] == "overall"]


def clean_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [row for row in rows if row["degradation"] == "clean"]


def degradation_means(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row["degradation"] in {"overall", "clean"}:
            continue
        if is_baseline_intensity(row["degradation"], row["intensity"]):
            continue
        grouped[(row["method_key"], row["degradation"])].append(row)

    output: list[dict[str, Any]] = []
    method_labels = {row["method_key"]: row["method"] for row in rows}
    for (method_key, degradation), bucket in sorted(grouped.items(), key=lambda item: (method_sort_key(item[0][0]), degradation_sort_key(item[0][1]))):
        mean_row: dict[str, Any] = {
            "method_key": method_key,
            "method": method_labels[method_key],
            "degradation": degradation,
            "n_conditions": len(bucket),
        }
        for field in NUMERIC_FIELDS:
            mean_row[field] = sum(float(row[field]) for row in bucket) / len(bucket)
        output.append(mean_row)
    return output


def robustness_drops(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    method_labels = {row["method_key"]: row["method"] for row in rows}
    clean_baselines = {row["method_key"]: row for row in rows if row["degradation"] == "clean"}
    for row in rows:
        if row["degradation"] in {"overall", "clean"}:
            continue
        grouped[(row["method_key"], row["degradation"])].append(row)

    output: list[dict[str, Any]] = []
    for (method_key, degradation), bucket in sorted(grouped.items(), key=lambda item: (method_sort_key(item[0][0]), degradation_sort_key(item[0][1]))):
        baseline = next((row for row in bucket if is_baseline_intensity(degradation, row["intensity"])), None)
        nonbaseline = [row for row in bucket if not is_baseline_intensity(degradation, row["intensity"])]
        if baseline is None or not nonbaseline:
            continue
        worst = min(nonbaseline, key=lambda row: (row["exact_match_accuracy"], row["character_accuracy"]))
        clean = clean_baselines.get(method_key, baseline)
        output.append(
            {
                "method_key": method_key,
                "method": method_labels[method_key],
                "degradation": degradation,
                "baseline_intensity": baseline["intensity"],
                "baseline_exact_match_accuracy": baseline["exact_match_accuracy"],
                "worst_intensity": worst["intensity"],
                "worst_exact_match_accuracy": worst["exact_match_accuracy"],
                "exact_drop_pp": 100.0 * (baseline["exact_match_accuracy"] - worst["exact_match_accuracy"]),
                "baseline_character_accuracy": baseline["character_accuracy"],
                "worst_character_accuracy": worst["character_accuracy"],
                "character_drop_pp": 100.0 * (baseline["character_accuracy"] - worst["character_accuracy"]),
                "clean_exact_match_accuracy": clean["exact_match_accuracy"],
                "clean_to_worst_exact_drop_pp": 100.0 * (clean["exact_match_accuracy"] - worst["exact_match_accuracy"]),
                "clean_character_accuracy": clean["character_accuracy"],
                "clean_to_worst_character_drop_pp": 100.0 * (clean["character_accuracy"] - worst["character_accuracy"]),
            }
        )
    return output


def robustness_auc_scores(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    method_labels = {row["method_key"]: row["method"] for row in rows}
    for row in rows:
        if row["degradation"] in {"overall", "clean"}:
            continue
        grouped[(row["method_key"], row["degradation"])].append(row)

    output: list[dict[str, Any]] = []
    for (method_key, degradation), bucket in sorted(grouped.items(), key=lambda item: (method_sort_key(item[0][0]), degradation_sort_key(item[0][1]))):
        points = sorted(
            [(auc_x_value(degradation, row["intensity"]), row) for row in bucket],
            key=lambda item: item[0],
        )
        if len(points) < 2:
            continue
        xs = [point[0] for point in points]
        x_min = xs[0]
        x_max = xs[-1]
        if x_max == x_min:
            normalized_xs = [0.0 for _ in xs]
        else:
            normalized_xs = [(x - x_min) / (x_max - x_min) for x in xs]
        baseline = next((row for _, row in points if is_baseline_intensity(degradation, row["intensity"])), points[0][1])
        for metric in BOOTSTRAP_METRICS:
            values = [float(row[metric]) for _, row in points]
            auc = trapezoid_area(normalized_xs, values) if x_max != x_min else sum(values) / len(values)
            if metric == "cer":
                worst_index = max(range(len(values)), key=lambda index: values[index])
            else:
                worst_index = min(range(len(values)), key=lambda index: values[index])
            output.append(
                {
                    "method_key": method_key,
                    "method": method_labels[method_key],
                    "degradation": degradation,
                    "metric": metric,
                    "n_points": len(points),
                    "x_start": x_min,
                    "x_end": x_max,
                    "robustness_auc": auc,
                    "robustness_auc_percent": auc * 100.0,
                    "baseline_value": float(baseline[metric]),
                    "worst_value": values[worst_index],
                    "worst_intensity": points[worst_index][1]["intensity"],
                }
            )
    return output


def auc_x_value(degradation: str, intensity: str) -> float:
    value = float(intensity)
    if degradation == "resize_degradation":
        return 100.0 - value
    return value


def trapezoid_area(xs: list[float], ys: list[float]) -> float:
    area = 0.0
    for index in range(1, len(xs)):
        area += (xs[index] - xs[index - 1]) * (ys[index] + ys[index - 1]) / 2.0
    return area


def is_baseline_intensity(degradation: str, intensity: str) -> bool:
    if degradation == "resize_degradation":
        return intensity == "100"
    return intensity == "0"


def write_top_confusions(out_dir: Path, confusions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    sorted_rows = sorted(confusions, key=lambda row: (-row["count"], method_sort_key(row["method_key"]), row["operation"]))
    top_all = sorted_rows[:60]
    write_csv(
        out_dir / "top_confusions.csv",
        top_all,
        ["method_key", "method", "degradation", "intensity", "target_char", "predicted_char", "operation", "count"],
    )

    lines = ["# Top Character Confusions", ""]
    for method_key in ["ocr", "cnn_clean", "cnn_augmented"]:
        method_rows = [row for row in confusions if row["method_key"] == method_key]
        if not method_rows:
            continue
        label = method_rows[0]["method"]
        lines.extend([f"## {label}", "", "### All Operations", ""])
        lines.append(markdown_table(sorted(method_rows, key=lambda row: -row["count"])[:15]))
        substitutions = [row for row in method_rows if row["operation"] == "substitution"]
        lines.extend(["", "### Substitutions Only", ""])
        lines.append(markdown_table(sorted(substitutions, key=lambda row: -row["count"])[:15]))
        lines.append("")

    (out_dir / "top_confusions.md").write_text("\n".join(lines))
    return top_all


def markdown_table(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return "_No rows._"
    columns = ["degradation", "intensity", "target_char", "predicted_char", "operation", "count"]
    output = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for row in rows:
        output.append("| " + " | ".join(str(row[column]) for column in columns) + " |")
    return "\n".join(output)


def plot_overall_accuracy(
    plt: Any,
    rows: list[dict[str, Any]],
    ci_lookup: dict[tuple[str, str, str], dict[str, Any]],
    out_dir: Path,
    image_format: str,
    dpi: int,
) -> None:
    data = sorted(overall_rows(rows), key=lambda row: method_sort_key(row["method_key"]))
    methods = [row["method"] for row in data]
    metrics = ["exact_match_accuracy", "character_accuracy"]
    width = 0.34
    x = list(range(len(methods)))

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    for index, metric in enumerate(metrics):
        offset = (index - 0.5) * width
        values = [row[metric] * 100 for row in data]
        yerr = asymmetric_error_bars(data, ci_lookup, metric)
        bars = ax.bar(
            [pos + offset for pos in x],
            values,
            width=width,
            label=METRIC_LABELS[metric],
            color=["#6BAED6", "#74C476"][index],
            yerr=yerr,
            capsize=3,
            error_kw={"elinewidth": 1.0, "capthick": 1.0, "ecolor": "#333333"},
        )
        annotate_bars(ax, bars, suffix="%")

    ax.set_title("Overall Recognition Accuracy Across All Conditions")
    ax.set_ylabel("Accuracy (%)")
    ax.set_xticks(x, methods, rotation=10, ha="right")
    ax.set_ylim(0, 105)
    ax.legend(loc="upper right")
    save_figure(fig, out_dir / f"overall_accuracy_comparison.{image_format}", dpi)


def plot_clean_baseline(
    plt: Any,
    rows: list[dict[str, Any]],
    ci_lookup: dict[tuple[str, str, str], dict[str, Any]],
    out_dir: Path,
    image_format: str,
    dpi: int,
) -> None:
    data = sorted(clean_rows(rows), key=lambda row: method_sort_key(row["method_key"]))
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    x = list(range(len(data)))
    values = [row["exact_match_accuracy"] * 100 for row in data]
    yerr = asymmetric_error_bars(data, ci_lookup, "exact_match_accuracy")
    bars = ax.bar(
        x,
        values,
        color=[METHOD_COLORS[row["method_key"]] for row in data],
        yerr=yerr,
        capsize=3,
        error_kw={"elinewidth": 1.0, "capthick": 1.0, "ecolor": "#333333"},
    )
    annotate_bars(ax, bars, suffix="%")
    ax.set_title("Clean CAPTCHA Baseline Exact-Match Accuracy")
    ax.set_ylabel("Exact CAPTCHA accuracy (%)")
    ax.set_xticks(x, [row["method"] for row in data], rotation=10, ha="right")
    ax.set_ylim(0, 105)
    save_figure(fig, out_dir / f"clean_baseline_accuracy.{image_format}", dpi)


def plot_degradation_means(plt: Any, means: list[dict[str, Any]], metric: str, out_dir: Path, image_format: str, dpi: int) -> None:
    degradations = sorted({row["degradation"] for row in means}, key=degradation_sort_key)
    methods = ["ocr", "cnn_clean", "cnn_augmented"]
    fig_height = max(5.5, len(degradations) * 0.55)
    fig, ax = plt.subplots(figsize=(9.8, fig_height))
    y = list(range(len(degradations)))
    height = 0.24

    for index, method_key in enumerate(methods):
        offset = (index - 1) * height
        values = [
            find_metric(means, method_key, degradation, metric) * 100
            for degradation in degradations
        ]
        ax.barh(
            [pos + offset for pos in y],
            values,
            height=height,
            label=method_label(means, method_key),
            color=METHOD_COLORS[method_key],
        )

    ax.set_title(f"Mean Non-Baseline {METRIC_LABELS[metric]} By Degradation")
    ax.set_xlabel(f"{METRIC_LABELS[metric]} (%)")
    ax.set_yticks(y, [DEGRADATION_LABELS.get(item, item) for item in degradations])
    ax.set_xlim(0, 105)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3)
    save_figure(fig, out_dir / f"mean_{metric}_by_degradation.{image_format}", dpi)


def plot_robustness_auc(plt: Any, auc_rows: list[dict[str, Any]], metric: str, out_dir: Path, image_format: str, dpi: int) -> None:
    data = [row for row in auc_rows if row["metric"] == metric]
    degradations = sorted({row["degradation"] for row in data}, key=degradation_sort_key)
    methods = ["ocr", "cnn_clean", "cnn_augmented"]
    fig, ax = plt.subplots(figsize=(9.8, max(5.5, len(degradations) * 0.55)))
    y = list(range(len(degradations)))
    height = 0.24

    for index, method_key in enumerate(methods):
        offset = (index - 1) * height
        values = [
            find_auc(data, method_key, degradation, metric) * 100.0
            for degradation in degradations
        ]
        ax.barh(
            [pos + offset for pos in y],
            values,
            height=height,
            label=method_label(data, method_key),
            color=METHOD_COLORS[method_key],
        )

    ax.set_title(f"Normalized Robustness AUC: {METRIC_LABELS[metric]}")
    ax.set_xlabel("Area under intensity curve (%)")
    ax.set_yticks(y, [DEGRADATION_LABELS.get(item, item) for item in degradations])
    ax.set_xlim(0, 105)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3)
    save_figure(fig, out_dir / f"robustness_auc_{metric}.{image_format}", dpi)


def plot_drop_bars(
    plt: Any,
    drops: list[dict[str, Any]],
    metric: str,
    title: str,
    filename: str,
    out_dir: Path,
    image_format: str,
    dpi: int,
) -> None:
    degradations = sorted({row["degradation"] for row in drops}, key=degradation_sort_key)
    methods = ["ocr", "cnn_clean", "cnn_augmented"]
    fig, ax = plt.subplots(figsize=(9.8, max(5.5, len(degradations) * 0.55)))
    y = list(range(len(degradations)))
    height = 0.24

    for index, method_key in enumerate(methods):
        offset = (index - 1) * height
        values = [find_drop(drops, method_key, degradation, metric) for degradation in degradations]
        ax.barh(
            [pos + offset for pos in y],
            values,
            height=height,
            label=method_label(drops, method_key),
            color=METHOD_COLORS[method_key],
        )

    ax.set_title(title)
    ax.set_xlabel("Drop in percentage points")
    ax.set_yticks(y, [DEGRADATION_LABELS.get(item, item) for item in degradations])
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3)
    save_figure(fig, out_dir / f"{filename}.{image_format}", dpi)


def plot_failure_modes(plt: Any, rows: list[dict[str, Any]], out_dir: Path, image_format: str, dpi: int) -> None:
    data = sorted(overall_rows(rows), key=lambda row: method_sort_key(row["method_key"]))
    methods = [row["method"] for row in data]
    x = list(range(len(data)))
    subs = [row["substitution_rate"] * 100 for row in data]
    inserts = [row["insertion_rate"] * 100 for row in data]
    deletes = [row["deletion_rate"] * 100 for row in data]

    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    ax.bar(x, subs, label="Substitutions", color="#9ECAE1")
    ax.bar(x, inserts, bottom=subs, label="Insertions", color="#FDBF6F")
    ax.bar(x, deletes, bottom=[subs[i] + inserts[i] for i in x], label="Deletions", color="#A1D99B")
    ax.set_title("Overall Character Error Composition")
    ax.set_ylabel("Rate per target character (%)")
    ax.set_xticks(x, methods, rotation=10, ha="right")
    ax.legend(loc="upper right")
    save_figure(fig, out_dir / f"failure_modes_overall.{image_format}", dpi)


def plot_condition_heatmap(plt: Any, rows: list[dict[str, Any]], metric: str, out_dir: Path, image_format: str, dpi: int) -> None:
    condition_keys = sorted(
        {
            (row["degradation"], row["intensity"])
            for row in rows
            if row["degradation"] not in {"overall", "clean"} and not is_baseline_intensity(row["degradation"], row["intensity"])
        },
        key=lambda item: (degradation_sort_key(item[0]), intensity_sort_key(item[0], item[1])),
    )
    methods = ["ocr", "cnn_clean", "cnn_augmented"]
    matrix: list[list[float]] = []
    for method_key in methods:
        method_values = []
        for degradation, intensity in condition_keys:
            value = find_condition_metric(rows, method_key, degradation, intensity, metric)
            method_values.append(value * 100)
        matrix.append(method_values)

    fig_width = max(12.0, len(condition_keys) * 0.34)
    fig, ax = plt.subplots(figsize=(fig_width, 4.0))
    cmap = "YlGn" if metric != "cer" else "YlOrRd"
    image = ax.imshow(matrix, aspect="auto", cmap=cmap, vmin=0, vmax=100)
    ax.grid(False)
    ax.set_title(f"{METRIC_LABELS[metric]} By Condition")
    ax.set_yticks(list(range(len(methods))), [method_label(rows, method) for method in methods])
    labels = [short_condition_label(degradation, intensity) for degradation, intensity in condition_keys]
    ax.set_xticks(list(range(len(labels))), labels, rotation=70, ha="right", fontsize=8)
    colorbar = fig.colorbar(image, ax=ax, pad=0.01)
    colorbar.set_label(f"{METRIC_LABELS[metric]} (%)")
    save_figure(fig, out_dir / f"heatmap_{metric}_by_condition.{image_format}", dpi)


def plot_top_substitutions(plt: Any, confusions: list[dict[str, Any]], out_dir: Path, image_format: str, dpi: int) -> None:
    methods = ["ocr", "cnn_clean", "cnn_augmented"]
    fig, axes = plt.subplots(1, len(methods), figsize=(15, 5.4), sharex=False)
    if len(methods) == 1:
        axes = [axes]
    for ax, method_key in zip(axes, methods):
        rows = [
            row
            for row in confusions
            if row["method_key"] == method_key and row["operation"] == "substitution"
        ]
        rows = sorted(rows, key=lambda row: -row["count"])[:10]
        labels = [f"{row['target_char']} -> {row['predicted_char']}" for row in rows][::-1]
        values = [row["count"] for row in rows][::-1]
        ax.barh(list(range(len(values))), values, color=METHOD_COLORS[method_key])
        ax.set_title(method_label(confusions, method_key))
        ax.set_yticks(list(range(len(labels))), labels)
        ax.set_xlabel("Count")
    fig.suptitle("Most Common Substitution Confusions", y=1.02)
    save_figure(fig, out_dir / f"top_substitution_confusions.{image_format}", dpi)


def plot_intensity_curves(
    plt: Any,
    rows: list[dict[str, Any]],
    ci_lookup: dict[tuple[str, str, str], dict[str, Any]],
    out_dir: Path,
    image_format: str,
    dpi: int,
) -> None:
    degradations = sorted(
        {row["degradation"] for row in rows if row["degradation"] not in {"overall", "clean"}},
        key=degradation_sort_key,
    )
    for degradation in degradations:
        fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
        for ax, metric in zip(axes, ["exact_match_accuracy", "character_accuracy", "cer"]):
            plot_single_curve_axis(ax, rows, ci_lookup, degradation, metric)
        fig.suptitle(f"{DEGRADATION_LABELS.get(degradation, degradation)} Intensity Curve", y=1.03)
        save_figure(fig, out_dir / "intensity_curves" / f"{degradation}.{image_format}", dpi)


def plot_metric_grids(
    plt: Any,
    rows: list[dict[str, Any]],
    ci_lookup: dict[tuple[str, str, str], dict[str, Any]],
    out_dir: Path,
    image_format: str,
    dpi: int,
) -> None:
    for metric in ["exact_match_accuracy", "character_accuracy"]:
        degradations = sorted(
            {row["degradation"] for row in rows if row["degradation"] not in {"overall", "clean"}},
            key=degradation_sort_key,
        )
        columns = 2
        row_count = math.ceil(len(degradations) / columns)
        fig, axes = plt.subplots(row_count, columns, figsize=(15, row_count * 3.15))
        flat_axes = [axis for row_axes in axes for axis in row_axes]
        for ax, degradation in zip(flat_axes, degradations):
            plot_single_curve_axis(ax, rows, ci_lookup, degradation, metric, compact=True)
            ax.set_title(DEGRADATION_LABELS.get(degradation, degradation), fontsize=11)
        for ax in flat_axes[len(degradations) :]:
            ax.axis("off")
        handles, labels = flat_axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.005), ncol=3)
        fig.suptitle(f"{METRIC_LABELS[metric]} Intensity Curves", y=1.005)
        save_figure(fig, out_dir / f"grid_{metric}_intensity_curves.{image_format}", dpi)


def plot_single_curve_axis(
    ax: Any,
    rows: list[dict[str, Any]],
    ci_lookup: dict[tuple[str, str, str], dict[str, Any]],
    degradation: str,
    metric: str,
    compact: bool = False,
) -> None:
    intensities = sorted(
        {row["intensity"] for row in rows if row["degradation"] == degradation},
        key=lambda value: intensity_sort_key(degradation, value),
    )
    x = list(range(len(intensities)))
    methods = ["ocr", "cnn_clean", "cnn_augmented"]
    for method_key in methods:
        values = [
            find_condition_metric(rows, method_key, degradation, intensity, metric) * 100
            for intensity in intensities
        ]
        lower_errors, upper_errors = condition_error_bars(ci_lookup, method_key, degradation, intensities, metric)
        ax.errorbar(
            x,
            values,
            yerr=[lower_errors, upper_errors],
            marker=METHOD_MARKERS[method_key],
            linewidth=2.0,
            markersize=4.5,
            color=METHOD_COLORS[method_key],
            label=method_label(rows, method_key),
            capsize=2.5 if not compact else 1.5,
            elinewidth=0.8,
        )
    ax.set_xticks(x, intensities, rotation=30 if compact else 0)
    ax.set_xlabel(X_AXIS_LABELS.get(degradation, "Intensity"))
    ax.set_ylabel(f"{METRIC_LABELS[metric]} (%)")
    if metric in {"exact_match_accuracy", "character_accuracy"}:
        ax.set_ylim(0, 105)
    else:
        ax.set_ylim(bottom=0)
    if not compact:
        ax.set_title(METRIC_LABELS[metric])
        ax.legend(loc="best")


def write_thesis_summary(
    path: Path,
    rows: list[dict[str, Any]],
    means: list[dict[str, Any]],
    drops: list[dict[str, Any]],
    auc_rows: list[dict[str, Any]],
    top_confusions: list[dict[str, Any]],
    image_format: str,
    bootstrap_samples: int,
    ci_level: float,
) -> None:
    overall = sorted(overall_rows(rows), key=lambda row: method_sort_key(row["method_key"]))
    clean = sorted(clean_rows(rows), key=lambda row: method_sort_key(row["method_key"]))
    worst_means = {
        method_key: min(
            [row for row in means if row["method_key"] == method_key],
            key=lambda row: row["exact_match_accuracy"],
        )
        for method_key in ["ocr", "cnn_clean", "cnn_augmented"]
        if any(row["method_key"] == method_key for row in means)
    }
    largest_drops = {
        method_key: max(
            [row for row in drops if row["method_key"] == method_key],
            key=lambda row: row["exact_drop_pp"],
        )
        for method_key in ["ocr", "cnn_clean", "cnn_augmented"]
        if any(row["method_key"] == method_key for row in drops)
    }
    largest_clean_drops = {
        method_key: max(
            [row for row in drops if row["method_key"] == method_key],
            key=lambda row: row["clean_to_worst_exact_drop_pp"],
        )
        for method_key in ["ocr", "cnn_clean", "cnn_augmented"]
        if any(row["method_key"] == method_key for row in drops)
    }
    aug_vs_clean = pairwise_mean_deltas(means, "cnn_augmented", "cnn_clean", "exact_match_accuracy")
    aug_vs_ocr = pairwise_mean_deltas(means, "cnn_augmented", "ocr", "exact_match_accuracy")
    best_auc = best_auc_rows(auc_rows, "exact_match_accuracy")

    lines = [
        "# Thesis Figures Summary",
        "",
        "## How To Use These Results",
        "",
        "Use exact-match accuracy as the main CAPTCHA-solving metric because one wrong character makes the full CAPTCHA wrong. Use character accuracy and CER as supporting metrics because they show partial recognition damage and make failure curves smoother.",
        "",
        f"The strongest thesis figures are the intensity curves: they show how each recognizer degrades as only one information-loss factor changes. Error bars show {ci_level:.0%} bootstrap confidence intervals computed over CAPTCHA images with {bootstrap_samples} resamples. Robustness AUC compresses each intensity curve into one score, where 100% means the recognizer stayed perfect across the tested range.",
        "",
        "## Recommended Figures",
        "",
        f"- `overall_accuracy_comparison.{image_format}`: one-slide overview of OCR vs both CNN variants.",
        f"- `clean_baseline_accuracy.{image_format}`: proves the methods can solve the controlled clean task before degradation.",
        f"- `grid_exact_match_accuracy_intensity_curves.{image_format}`: main robustness figure for full CAPTCHA correctness, with bootstrap confidence intervals.",
        f"- `grid_character_accuracy_intensity_curves.{image_format}`: supporting figure for partial character survival.",
        f"- `robustness_auc_exact_match_accuracy.{image_format}`: compact robustness score by method and degradation.",
        f"- `exact_accuracy_drop_by_degradation.{image_format}`: compact view of within-family degradation impact.",
        f"- `clean_to_worst_exact_accuracy_drop_by_degradation.{image_format}`: compact view of damage relative to the normal clean CAPTCHA baseline.",
        f"- `failure_modes_overall.{image_format}` and `top_confusions.md`: evidence for what kind of recognition errors dominate.",
        "",
        "## Overall Results",
        "",
        table_for_rows(overall, ["method", "n", "exact_match_accuracy", "character_accuracy", "cer", "mean_edit_distance"]),
        "",
        "## Clean Baseline",
        "",
        table_for_rows(clean, ["method", "exact_match_accuracy", "character_accuracy", "cer"]),
        "",
        "## Weakest Mean Degradation Per Method",
        "",
        table_for_rows(list(worst_means.values()), ["method", "degradation", "exact_match_accuracy", "character_accuracy", "cer"]),
        "",
        "## Largest Family-Baseline-To-Worst Drops",
        "",
        table_for_rows(list(largest_drops.values()), ["method", "degradation", "baseline_intensity", "worst_intensity", "exact_drop_pp", "character_drop_pp"]),
        "",
        "## Largest Clean-Baseline-To-Worst Drops",
        "",
        table_for_rows(list(largest_clean_drops.values()), ["method", "degradation", "worst_intensity", "clean_to_worst_exact_drop_pp", "clean_to_worst_character_drop_pp"]),
        "",
        "## Best Exact-Match Robustness AUC By Degradation",
        "",
        table_for_rows(best_auc, ["degradation", "method", "robustness_auc_percent", "baseline_value", "worst_value", "worst_intensity"]),
        "",
        "## Augmented CNN Mean Exact-Accuracy Advantage",
        "",
        "Positive values mean the augmented CNN is better for that degradation family.",
        "",
        "### Against Clean-Trained CNN",
        "",
        table_for_delta_rows(aug_vs_clean[:10]),
        "",
        "### Against OCR",
        "",
        table_for_delta_rows(aug_vs_ocr[:10]),
        "",
        "## Top Confusion Rows",
        "",
        table_for_rows(top_confusions[:15], ["method", "degradation", "intensity", "target_char", "predicted_char", "operation", "count"]),
        "",
        "## Writing Notes",
        "",
        "- Report clean baseline first, then discuss robustness under isolated degradation families.",
        "- For each family, describe the curve shape: gradual decline, sudden collapse, or non-monotonic behavior.",
        "- Use robustness AUC when you need one compact number for a method under one degradation family.",
        "- Treat exact-match accuracy as the strict endpoint and character accuracy/CER as diagnostic evidence.",
        "- Use deletion-heavy failures as evidence of lost character information; insertion-heavy failures as evidence that clutter/background features are being interpreted as characters.",
        "- Keep augmented CNN separate from clean-trained CNN: it answers a different question, namely whether training exposure to synthetic degradation improves robustness.",
        "",
    ]
    path.write_text("\n".join(lines))


def table_for_rows(rows: list[dict[str, Any]], columns: list[str]) -> str:
    if not rows:
        return "_No rows._"
    output = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for row in rows:
        output.append("| " + " | ".join(format_markdown_value(column, row.get(column, "")) for column in columns) + " |")
    return "\n".join(output)


def table_for_delta_rows(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return "_No rows._"
    columns = ["degradation", "left_method", "right_method", "delta_pp"]
    output = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for row in rows:
        output.append(
            "| "
            + " | ".join(
                [
                    DEGRADATION_LABELS.get(row["degradation"], row["degradation"]),
                    row["left_method"],
                    row["right_method"],
                    f"{row['delta_pp']:+.2f}",
                ]
            )
            + " |"
        )
    return "\n".join(output)


def format_markdown_value(column: str, value: Any) -> str:
    if column == "degradation":
        return DEGRADATION_LABELS.get(str(value), str(value))
    if isinstance(value, float):
        if column.endswith("_accuracy") or column in {"cer", "baseline_value", "worst_value"}:
            return f"{value * 100:.2f}%"
        if column.endswith("_percent"):
            return f"{value:.2f}%"
        if column.endswith("_pp"):
            return f"{value:.2f}"
        return f"{value:.4f}"
    return str(value)


def pairwise_mean_deltas(means: list[dict[str, Any]], left: str, right: str, metric: str) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    degradations = sorted({row["degradation"] for row in means}, key=degradation_sort_key)
    for degradation in degradations:
        left_row = find_row(means, left, degradation)
        right_row = find_row(means, right, degradation)
        if left_row is None or right_row is None:
            continue
        output.append(
            {
                "degradation": degradation,
                "left_method": left_row["method"],
                "right_method": right_row["method"],
                "delta_pp": 100.0 * (left_row[metric] - right_row[metric]),
            }
        )
    return sorted(output, key=lambda row: -abs(row["delta_pp"]))


def best_auc_rows(auc_rows: list[dict[str, Any]], metric: str) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    degradations = sorted({row["degradation"] for row in auc_rows if row["metric"] == metric}, key=degradation_sort_key)
    for degradation in degradations:
        candidates = [
            row
            for row in auc_rows
            if row["metric"] == metric and row["degradation"] == degradation
        ]
        if candidates:
            output.append(max(candidates, key=lambda row: row["robustness_auc"]))
    return output


def find_row(rows: list[dict[str, Any]], method_key: str, degradation: str) -> dict[str, Any] | None:
    for row in rows:
        if row["method_key"] == method_key and row["degradation"] == degradation:
            return row
    return None


def find_metric(rows: list[dict[str, Any]], method_key: str, degradation: str, metric: str) -> float:
    row = find_row(rows, method_key, degradation)
    if row is None:
        return float("nan")
    return float(row[metric])


def find_drop(rows: list[dict[str, Any]], method_key: str, degradation: str, metric: str) -> float:
    row = find_row(rows, method_key, degradation)
    if row is None:
        return float("nan")
    return float(row[metric])


def find_auc(rows: list[dict[str, Any]], method_key: str, degradation: str, metric: str) -> float:
    for row in rows:
        if row["method_key"] == method_key and row["degradation"] == degradation and row["metric"] == metric:
            return float(row["robustness_auc"])
    return float("nan")


def find_condition_metric(rows: list[dict[str, Any]], method_key: str, degradation: str, intensity: str, metric: str) -> float:
    for row in rows:
        if row["method_key"] == method_key and row["degradation"] == degradation and row["intensity"] == intensity:
            return float(row[metric])
    return float("nan")


def method_label(rows: list[dict[str, Any]], method_key: str) -> str:
    for row in rows:
        if row["method_key"] == method_key:
            return str(row["method"])
    return method_key


def short_condition_label(degradation: str, intensity: str) -> str:
    label = DEGRADATION_LABELS.get(degradation, degradation)
    words = label.split()
    short = "".join(word[0] for word in words) if len(words) > 1 else label[:4]
    return f"{short}:{intensity}"


def annotate_bars(ax: Any, bars: Any, suffix: str = "") -> None:
    for bar in bars:
        height = bar.get_height()
        if math.isnan(height):
            continue
        ax.annotate(
            f"{height:.1f}{suffix}",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )


def asymmetric_error_bars(
    rows: list[dict[str, Any]],
    ci_lookup: dict[tuple[str, str, str], dict[str, Any]],
    metric: str,
) -> list[list[float]]:
    lower_errors: list[float] = []
    upper_errors: list[float] = []
    for row in rows:
        ci_row = ci_lookup.get((row["method_key"], row["degradation"], row["intensity"]))
        value = float(row[metric])
        if ci_row is None:
            lower_errors.append(0.0)
            upper_errors.append(0.0)
            continue
        lower_errors.append(max(0.0, value - float(ci_row[f"{metric}_ci_low"])) * 100.0)
        upper_errors.append(max(0.0, float(ci_row[f"{metric}_ci_high"]) - value) * 100.0)
    return [lower_errors, upper_errors]


def condition_error_bars(
    ci_lookup: dict[tuple[str, str, str], dict[str, Any]],
    method_key: str,
    degradation: str,
    intensities: list[str],
    metric: str,
) -> tuple[list[float], list[float]]:
    lower_errors: list[float] = []
    upper_errors: list[float] = []
    for intensity in intensities:
        ci_row = ci_lookup.get((method_key, degradation, intensity))
        if ci_row is None:
            lower_errors.append(0.0)
            upper_errors.append(0.0)
            continue
        value = float(ci_row[metric])
        lower_errors.append(max(0.0, value - float(ci_row[f"{metric}_ci_low"])) * 100.0)
        upper_errors.append(max(0.0, float(ci_row[f"{metric}_ci_high"]) - value) * 100.0)
    return lower_errors, upper_errors


def save_figure(fig: Any, path: Path, dpi: int) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    import matplotlib.pyplot as plt

    plt.close(fig)


def long_row_sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        method_sort_key(row["method_key"]),
        degradation_sort_key(row["degradation"]),
        intensity_sort_key(row["degradation"], row["intensity"]),
    )


def method_sort_key(method_key: str) -> int:
    order = ["ocr", "cnn_clean", "cnn_augmented"]
    try:
        return order.index(method_key)
    except ValueError:
        return len(order)


def degradation_sort_key(degradation: str) -> int:
    try:
        return DEGRADATION_ORDER.index(degradation)
    except ValueError:
        return len(DEGRADATION_ORDER)


def intensity_sort_key(degradation: str, intensity: str) -> tuple[int, float | str]:
    try:
        number = float(intensity)
    except ValueError:
        return (1, intensity)
    if degradation == "resize_degradation":
        return (0, -number)
    return (0, number)


if __name__ == "__main__":
    main()
