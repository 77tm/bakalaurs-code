"""Sequence metrics and aggregate reports for CAPTCHA recognition."""

from __future__ import annotations

import csv
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path


PREDICTION_FIELDNAMES = [
    "method",
    "model",
    "sample_id",
    "label",
    "image_path",
    "degradation",
    "intensity",
    "raw_prediction",
    "prediction",
    "exact_match",
    "target_length",
    "prediction_length",
    "length_correct",
    "edit_distance",
    "normalized_levenshtein",
    "character_accuracy",
    "cer",
    "correct_chars",
    "substitutions",
    "insertions",
    "deletions",
    "blank_output",
    "invalid_removed_count",
    "runtime_ms",
    "status",
    "error",
]


@dataclass(frozen=True)
class AlignmentOp:
    op: str
    target_char: str
    predicted_char: str
    target_pos: int | None


@dataclass(frozen=True)
class SequenceMetrics:
    exact_match: bool
    target_length: int
    prediction_length: int
    length_correct: bool
    edit_distance: int
    normalized_levenshtein: float
    character_accuracy: float
    cer: float
    correct_chars: int
    substitutions: int
    insertions: int
    deletions: int
    alignment: tuple[AlignmentOp, ...]


def evaluate_sequence(target: str, prediction: str) -> SequenceMetrics:
    alignment = levenshtein_alignment(target, prediction)
    correct = sum(1 for op in alignment if op.op == "match")
    substitutions = sum(1 for op in alignment if op.op == "substitution")
    insertions = sum(1 for op in alignment if op.op == "insertion")
    deletions = sum(1 for op in alignment if op.op == "deletion")
    edit_distance = substitutions + insertions + deletions
    target_length = len(target)
    prediction_length = len(prediction)
    max_length = max(target_length, prediction_length, 1)
    denominator = max(target_length, 1)
    return SequenceMetrics(
        exact_match=target == prediction,
        target_length=target_length,
        prediction_length=prediction_length,
        length_correct=target_length == prediction_length,
        edit_distance=edit_distance,
        normalized_levenshtein=edit_distance / max_length,
        character_accuracy=correct / denominator,
        cer=edit_distance / denominator,
        correct_chars=correct,
        substitutions=substitutions,
        insertions=insertions,
        deletions=deletions,
        alignment=tuple(alignment),
    )


def levenshtein_alignment(target: str, prediction: str) -> list[AlignmentOp]:
    rows = len(target) + 1
    cols = len(prediction) + 1
    distances = [[0] * cols for _ in range(rows)]
    backtrace = [[""] * cols for _ in range(rows)]

    for i in range(1, rows):
        distances[i][0] = i
        backtrace[i][0] = "deletion"
    for j in range(1, cols):
        distances[0][j] = j
        backtrace[0][j] = "insertion"

    for i in range(1, rows):
        for j in range(1, cols):
            if target[i - 1] == prediction[j - 1]:
                candidates = [(distances[i - 1][j - 1], "match")]
            else:
                candidates = [(distances[i - 1][j - 1] + 1, "substitution")]
            candidates.extend(
                [
                    (distances[i - 1][j] + 1, "deletion"),
                    (distances[i][j - 1] + 1, "insertion"),
                ]
            )
            distance, op = min(candidates, key=lambda item: (item[0], op_priority(item[1])))
            distances[i][j] = distance
            backtrace[i][j] = op

    alignment: list[AlignmentOp] = []
    i = len(target)
    j = len(prediction)
    while i > 0 or j > 0:
        op = backtrace[i][j]
        if op == "match":
            alignment.append(AlignmentOp("match", target[i - 1], prediction[j - 1], i))
            i -= 1
            j -= 1
        elif op == "substitution":
            alignment.append(
                AlignmentOp("substitution", target[i - 1], prediction[j - 1], i)
            )
            i -= 1
            j -= 1
        elif op == "deletion":
            alignment.append(AlignmentOp("deletion", target[i - 1], "", i))
            i -= 1
        elif op == "insertion":
            alignment.append(AlignmentOp("insertion", "", prediction[j - 1], None))
            j -= 1
        else:
            raise RuntimeError("Invalid alignment backtrace state.")

    alignment.reverse()
    return alignment


def op_priority(op: str) -> int:
    return {"match": 0, "substitution": 1, "deletion": 2, "insertion": 3}[op]


def prediction_row(
    method: str,
    model: str,
    sample_id: str,
    label: str,
    image_path: str,
    degradation: str,
    intensity: str,
    raw_prediction: str,
    prediction: str,
    invalid_removed_count: int,
    runtime_ms: float,
    status: str,
    error: str,
) -> dict[str, str]:
    metrics = evaluate_sequence(label, prediction)
    return {
        "method": method,
        "model": model,
        "sample_id": sample_id,
        "label": label,
        "image_path": image_path,
        "degradation": degradation,
        "intensity": intensity,
        "raw_prediction": raw_prediction.replace("\r", "\\r").replace("\n", "\\n"),
        "prediction": prediction,
        "exact_match": int(metrics.exact_match),
        "target_length": metrics.target_length,
        "prediction_length": metrics.prediction_length,
        "length_correct": int(metrics.length_correct),
        "edit_distance": metrics.edit_distance,
        "normalized_levenshtein": format_float(metrics.normalized_levenshtein),
        "character_accuracy": format_float(metrics.character_accuracy),
        "cer": format_float(metrics.cer),
        "correct_chars": metrics.correct_chars,
        "substitutions": metrics.substitutions,
        "insertions": metrics.insertions,
        "deletions": metrics.deletions,
        "blank_output": int(prediction == ""),
        "invalid_removed_count": invalid_removed_count,
        "runtime_ms": format_float(runtime_ms),
        "status": status,
        "error": error.replace("\r", "\\r").replace("\n", "\\n"),
    }


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def read_predictions(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", newline="") as handle:
        return list(csv.DictReader(handle))


def write_all_reports(out_dir: Path, rows: list[dict[str, str]], run_info: dict[str, str]) -> None:
    write_csv(out_dir / "predictions.csv", rows, PREDICTION_FIELDNAMES)
    summaries = summarize_by_condition(rows)
    write_csv(out_dir / "summary_by_condition.csv", summaries, SUMMARY_FIELDNAMES)
    write_csv(
        out_dir / "char_position_accuracy.csv",
        char_position_accuracy(rows),
        POSITION_FIELDNAMES,
    )
    write_csv(
        out_dir / "character_confusion.csv",
        character_confusion(rows),
        CONFUSION_FIELDNAMES,
    )
    write_csv(
        out_dir / "character_metrics.csv",
        character_metrics(rows),
        CHARACTER_METRIC_FIELDNAMES,
    )
    write_csv(
        out_dir / "length_distribution.csv",
        length_distribution(rows),
        LENGTH_FIELDNAMES,
    )
    write_csv(out_dir / "top_string_errors.csv", top_string_errors(rows), TOP_ERROR_FIELDNAMES)
    write_csv(out_dir / "failure_examples.csv", failure_examples(rows), FAILURE_FIELDNAMES)
    write_report(out_dir / "report.md", rows, summaries, run_info)


SUMMARY_FIELDNAMES = [
    "degradation",
    "intensity",
    "n",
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


def summarize_by_condition(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[(row["degradation"], row["intensity"])].append(row)

    summaries = [summary_row("overall", "all", rows)]
    for key in sorted(grouped, key=lambda item: (degradation_sort_key(item[0]), numeric_sort_key(item[1]))):
        summaries.append(summary_row(key[0], key[1], grouped[key]))
    return summaries


def summary_row(degradation: str, intensity: str, rows: list[dict[str, str]]) -> dict[str, str]:
    n = len(rows)
    total_chars = sum(int(row["target_length"]) for row in rows) or 1
    total_errors = sum(int(row["edit_distance"]) for row in rows)
    return {
        "degradation": degradation,
        "intensity": intensity,
        "n": n,
        "exact_match_accuracy": avg(rows, "exact_match"),
        "character_accuracy": avg(rows, "character_accuracy"),
        "cer": format_float(total_errors / total_chars),
        "normalized_levenshtein": avg(rows, "normalized_levenshtein"),
        "mean_edit_distance": avg(rows, "edit_distance"),
        "substitution_rate": format_float(sum_int(rows, "substitutions") / total_chars),
        "insertion_rate": format_float(sum_int(rows, "insertions") / total_chars),
        "deletion_rate": format_float(sum_int(rows, "deletions") / total_chars),
        "length_correct_rate": avg(rows, "length_correct"),
        "blank_output_rate": avg(rows, "blank_output"),
        "invalid_removed_rate": avg_positive(rows, "invalid_removed_count"),
        "avg_runtime_ms": avg(rows, "runtime_ms"),
    }


POSITION_FIELDNAMES = ["degradation", "intensity", "position", "n", "correct", "accuracy"]


def char_position_accuracy(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    counts: dict[tuple[str, str, int], Counter] = defaultdict(Counter)
    for row in rows:
        metrics = evaluate_sequence(row["label"], row["prediction"])
        for op in metrics.alignment:
            if op.target_pos is None:
                continue
            key = (row["degradation"], row["intensity"], op.target_pos)
            counts[key]["n"] += 1
            if op.op == "match":
                counts[key]["correct"] += 1

    output = []
    for key in sorted(counts, key=lambda item: (degradation_sort_key(item[0]), numeric_sort_key(item[1]), item[2])):
        counter = counts[key]
        output.append(
            {
                "degradation": key[0],
                "intensity": key[1],
                "position": key[2],
                "n": counter["n"],
                "correct": counter["correct"],
                "accuracy": format_float(counter["correct"] / counter["n"]),
            }
        )
    return output


CONFUSION_FIELDNAMES = [
    "degradation",
    "intensity",
    "target_char",
    "predicted_char",
    "operation",
    "count",
]


def character_confusion(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    counts: Counter[tuple[str, str, str, str, str]] = Counter()
    for row in rows:
        metrics = evaluate_sequence(row["label"], row["prediction"])
        for op in metrics.alignment:
            if op.op == "match":
                continue
            target_char = op.target_char or "<INS>"
            predicted_char = op.predicted_char or "<DEL>"
            counts[(row["degradation"], row["intensity"], target_char, predicted_char, op.op)] += 1

    return [
        {
            "degradation": degradation,
            "intensity": intensity,
            "target_char": target_char,
            "predicted_char": predicted_char,
            "operation": operation,
            "count": count,
        }
        for (degradation, intensity, target_char, predicted_char, operation), count in sorted(
            counts.items(), key=lambda item: (-item[1], item[0])
        )
    ]


CHARACTER_METRIC_FIELDNAMES = [
    "character",
    "support",
    "true_positive",
    "predicted_count",
    "precision",
    "recall",
    "f1",
    "substitutions_from",
    "substitutions_to",
    "deletions",
    "insertions",
]


def character_metrics(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    support: Counter[str] = Counter()
    true_positive: Counter[str] = Counter()
    predicted_count: Counter[str] = Counter()
    substitutions_from: Counter[str] = Counter()
    substitutions_to: Counter[str] = Counter()
    deletions: Counter[str] = Counter()
    insertions: Counter[str] = Counter()

    for row in rows:
        metrics = evaluate_sequence(row["label"], row["prediction"])
        for char in row["label"]:
            support[char] += 1
        for op in metrics.alignment:
            if op.op == "match":
                true_positive[op.target_char] += 1
                predicted_count[op.predicted_char] += 1
            elif op.op == "substitution":
                substitutions_from[op.target_char] += 1
                substitutions_to[op.predicted_char] += 1
                predicted_count[op.predicted_char] += 1
            elif op.op == "deletion":
                deletions[op.target_char] += 1
            elif op.op == "insertion":
                insertions[op.predicted_char] += 1
                predicted_count[op.predicted_char] += 1

    characters = sorted(set(support) | set(predicted_count))
    output = []
    for char in characters:
        precision = safe_div(true_positive[char], predicted_count[char])
        recall = safe_div(true_positive[char], support[char])
        f1 = safe_div(2 * precision * recall, precision + recall)
        output.append(
            {
                "character": char,
                "support": support[char],
                "true_positive": true_positive[char],
                "predicted_count": predicted_count[char],
                "precision": format_float(precision),
                "recall": format_float(recall),
                "f1": format_float(f1),
                "substitutions_from": substitutions_from[char],
                "substitutions_to": substitutions_to[char],
                "deletions": deletions[char],
                "insertions": insertions[char],
            }
        )
    return output


LENGTH_FIELDNAMES = [
    "degradation",
    "intensity",
    "prediction_length",
    "count",
    "rate",
    "exact_match_accuracy",
]


def length_distribution(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[(row["degradation"], row["intensity"])].append(row)

    output = []
    for key in sorted(grouped, key=lambda item: (degradation_sort_key(item[0]), numeric_sort_key(item[1]))):
        total = len(grouped[key])
        lengths: dict[int, list[dict[str, str]]] = defaultdict(list)
        for row in grouped[key]:
            lengths[int(row["prediction_length"])].append(row)
        for prediction_length in sorted(lengths):
            bucket = lengths[prediction_length]
            output.append(
                {
                    "degradation": key[0],
                    "intensity": key[1],
                    "prediction_length": prediction_length,
                    "count": len(bucket),
                    "rate": format_float(len(bucket) / total),
                    "exact_match_accuracy": avg(bucket, "exact_match"),
                }
            )
    return output


TOP_ERROR_FIELDNAMES = [
    "label",
    "prediction",
    "count",
    "mean_edit_distance",
    "degradations",
    "example_image_path",
]


def top_string_errors(rows: list[dict[str, str]], limit: int = 50) -> list[dict[str, str]]:
    grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        if str(row["exact_match"]) != "1":
            grouped[(row["label"], row["prediction"])].append(row)

    output = []
    for (label, prediction), bucket in sorted(
        grouped.items(), key=lambda item: (-len(item[1]), -mean(item[1], "edit_distance"), item[0])
    )[:limit]:
        output.append(
            {
                "label": label,
                "prediction": prediction,
                "count": len(bucket),
                "mean_edit_distance": format_float(mean(bucket, "edit_distance")),
                "degradations": ";".join(
                    sorted({f"{row['degradation']}:{row['intensity']}" for row in bucket})
                ),
                "example_image_path": bucket[0]["image_path"],
            }
        )
    return output


FAILURE_FIELDNAMES = [
    "degradation",
    "intensity",
    "label",
    "prediction",
    "edit_distance",
    "character_accuracy",
    "image_path",
    "raw_prediction",
]


def failure_examples(rows: list[dict[str, str]], per_condition: int = 10) -> list[dict[str, str]]:
    grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        if str(row["exact_match"]) != "1":
            grouped[(row["degradation"], row["intensity"])].append(row)

    output = []
    for key in sorted(grouped, key=lambda item: (degradation_sort_key(item[0]), numeric_sort_key(item[1]))):
        bucket = sorted(
            grouped[key],
            key=lambda row: (
                -int(row["edit_distance"]),
                float(row["character_accuracy"]),
                row["image_path"],
            ),
        )
        for row in bucket[:per_condition]:
            output.append(
                {
                    "degradation": row["degradation"],
                    "intensity": row["intensity"],
                    "label": row["label"],
                    "prediction": row["prediction"],
                    "edit_distance": row["edit_distance"],
                    "character_accuracy": row["character_accuracy"],
                    "image_path": row["image_path"],
                    "raw_prediction": row["raw_prediction"],
                }
            )
    return output


def write_report(
    path: Path,
    rows: list[dict[str, str]],
    summaries: list[dict[str, str]],
    run_info: dict[str, str],
) -> None:
    overall = summaries[0] if summaries else summary_row("overall", "all", [])
    non_overall = summaries[1:]
    best = sorted(
        non_overall,
        key=lambda row: (-float(row["exact_match_accuracy"]), float(row["cer"])),
    )[:5]
    worst = sorted(
        non_overall,
        key=lambda row: (float(row["exact_match_accuracy"]), -float(row["cer"])),
    )[:5]
    confusions = character_confusion(rows)[:15]

    lines = [
        "# Recognition Evaluation Report",
        "",
        "## Run",
        "",
    ]
    for key, value in run_info.items():
        lines.append(f"- **{key}**: `{value}`")
    lines.extend(
        [
            "",
            "## Overall Metrics",
            "",
            f"- Images evaluated: {overall['n']}",
            f"- Exact CAPTCHA accuracy: {percent(overall['exact_match_accuracy'])}",
            f"- Character accuracy: {percent(overall['character_accuracy'])}",
            f"- Character error rate: {percent(overall['cer'])}",
            f"- Mean edit distance: {overall['mean_edit_distance']}",
            f"- Blank output rate: {percent(overall['blank_output_rate'])}",
            "",
            "## Best Conditions",
            "",
            markdown_table(best, ["degradation", "intensity", "n", "exact_match_accuracy", "character_accuracy", "cer"]),
            "",
            "## Worst Conditions",
            "",
            markdown_table(worst, ["degradation", "intensity", "n", "exact_match_accuracy", "character_accuracy", "cer"]),
            "",
            "## Condition Summary",
            "",
            markdown_table(non_overall, ["degradation", "intensity", "n", "exact_match_accuracy", "character_accuracy", "cer"]),
            "",
            "## Most Common Character Confusions",
            "",
            markdown_table(confusions, ["target_char", "predicted_char", "operation", "count", "degradation", "intensity"]),
            "",
            "## Interpretation Notes",
            "",
            "- Exact-match accuracy measures full CAPTCHA success and is the strictest metric.",
            "- Character accuracy shows partial recognizer robustness when only some positions fail.",
            "- Substitution-heavy failures suggest visual similarity problems; deletion-heavy failures suggest lost strokes or segmentation failure; insertion-heavy failures suggest background artifacts being read as text.",
            "- The same prediction schema can be emitted by the later CNN pipeline for direct comparison by degradation and intensity.",
            "",
        ]
    )
    path.write_text("\n".join(lines))


def markdown_table(rows: list[dict[str, str]], columns: list[str]) -> str:
    if not rows:
        return "_No rows._"
    output = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for row in rows:
        values = []
        for column in columns:
            value = str(row[column])
            if column.endswith("accuracy") or column == "cer":
                value = percent(value)
            values.append(value)
        output.append("| " + " | ".join(values) + " |")
    return "\n".join(output)


def avg(rows: list[dict[str, str]], field: str) -> str:
    return format_float(mean(rows, field))


def avg_positive(rows: list[dict[str, str]], field: str) -> str:
    if not rows:
        return "0.000000"
    count = sum(1 for row in rows if int(float(row[field])) > 0)
    return format_float(count / len(rows))


def mean(rows: list[dict[str, str]], field: str) -> float:
    if not rows:
        return 0.0
    return sum(float(row[field]) for row in rows) / len(rows)


def sum_int(rows: list[dict[str, str]], field: str) -> int:
    return sum(int(float(row[field])) for row in rows)


def safe_div(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return 0.0
    return numerator / denominator


def format_float(value: float) -> str:
    if math.isnan(value) or math.isinf(value):
        return "0.000000"
    return f"{value:.6f}"


def percent(value: str) -> str:
    return f"{float(value) * 100:.2f}%"


def numeric_sort_key(value: str) -> tuple[int, float | str]:
    try:
        return (0, float(value))
    except ValueError:
        return (1, value)


def degradation_sort_key(value: str) -> tuple[int, str]:
    return (0, value) if value == "clean" else (1, value)
