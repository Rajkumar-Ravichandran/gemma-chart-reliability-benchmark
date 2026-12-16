"""Build deterministic chart inputs and isolated source/gold artifacts."""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Iterable
from itertools import pairwise
from pathlib import Path
from typing import Any

from PIL import __version__ as pillow_version

from .render import render_chart

PROTOCOL_VERSION = "1.0"
DEV_SEEDS = tuple(range(4))
TEST_SEEDS = tuple(range(100, 120))
DEV_STYLES = ("dev_clean", "dev_dark")
TEST_STYLES = ("eval_reference", "eval_mono", "eval_pastel", "eval_rotated", "eval_compact", "eval_scaled")
CHART_FAMILIES = ("bar", "line", "scatter")
NUMERIC_TOLERANCE_ABS = 0.05
NUMERIC_TOLERANCE_REL = 0.01


def _rng(seed: int, family: str) -> random.Random:
    digest = hashlib.sha256(f"chartscope-v1:{seed}:{family}".encode()).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def _slope(values: list[float]) -> float:
    n = len(values)
    mean_x = (n - 1) / 2
    mean_y = sum(values) / n
    numerator = sum((i - mean_x) * (value - mean_y) for i, value in enumerate(values))
    denominator = sum((i - mean_x) ** 2 for i in range(n))
    return numerator / denominator


def _source_data(seed: int, family: str) -> tuple[list[str], list[int]]:
    rng = _rng(seed, family)
    labels = [str(index) for index in range(1, 7)] if family == "scatter" else ["A", "B", "C", "D", "E", "F"]
    # Reject unresolved extrema and ties so the score target matches the rendered chart.
    for _ in range(1000):
        if family == "scatter":
            direction = rng.choice((-1, 1))
            base = rng.randint(14, 24) if direction > 0 else rng.randint(90, 99)
            slope = direction * rng.randint(9, 13)
            values = [base + slope * index + rng.randint(-9, 9) for index in range(len(labels))]
            if min(values) < 12 or max(values) > 100:
                continue
            if all(a < b for a, b in pairwise(values)) or all(a > b for a, b in pairwise(values)):
                continue
        else:
            values = rng.sample(range(12, 101), len(labels))
        if len(set(values)) != len(values):
            continue
        ordered = sorted(values)
        if ordered[-1] - ordered[-2] < 7 or ordered[1] - ordered[0] < 7:
            continue
        if family != "scatter" and min(abs(a - b) for i, a in enumerate(values) for b in values[i + 1 :]) < 7:
            continue
        if abs(_slope([float(v) for v in values])) < (5 if family == "scatter" else 2.5):
            continue
        return labels, values
    raise RuntimeError(f"Could not generate a non-ambiguous series for {family=} {seed=}")


def _questions(labels: list[str], values: list[int], family: str) -> tuple[list[dict[str, str]], dict[str, dict[str, Any]]]:
    hi = max(range(len(values)), key=values.__getitem__)
    lo = min(range(len(values)), key=values.__getitem__)
    trend = "increasing" if _slope([float(value) for value in values]) > 0 else "decreasing"
    qids = ("read_value", "find_maximum", "identify_trend", "calculate_difference")
    questions = [
        {"id": qids[0], "text": f"What y-value is plotted at position {labels[2]}?"},
        {"id": qids[1], "text": "Which position has the highest y-value?"},
        {"id": qids[2], "text": "What is the direction of association between x and y?" if family == "scatter" else "What is the direction of the overall linear trend from left to right?"},
        {"id": qids[3], "text": "What is the difference between the highest and lowest y-values?"},
    ]
    gold = {
        qids[0]: {"answer": float(values[2]), "answer_type": "numeric", "task_family": "visual_reading"},
        qids[1]: {"answer": labels[hi], "answer_type": "category", "task_family": "visual_reading"},
        qids[2]: {"answer": trend, "answer_type": "category", "task_family": "reasoning"},
        qids[3]: {"answer": float(values[hi] - values[lo]), "answer_type": "numeric", "task_family": "reasoning"},
    }
    return questions, gold


def _write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n")


def _generate_split(root: Path, split: str, seeds: tuple[int, ...], styles: tuple[str, ...]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    input_rows: list[dict[str, Any]] = []
    gold_rows: list[dict[str, Any]] = []
    for family in CHART_FAMILIES:
        for seed in seeds:
            labels, values = _source_data(seed, family)
            questions, base_gold = _questions(labels, values, family)
            pair_group = f"{split}-{family}-{seed:04d}"
            for style in styles:
                scale_factor = 2.0 if style == "eval_scaled" else 1.0
                example_id = f"{split}-{family}-{seed:04d}-{style}"
                gold = {
                    question_id: {
                        **entry,
                        "answer": entry["answer"] * scale_factor if entry["answer_type"] == "numeric" else entry["answer"],
                    }
                    for question_id, entry in base_gold.items()
                }
                spec = {
                    "chart_family": family,
                    "labels": labels,
                    "values": values,
                    "style_family": style,
                    "scale_factor": scale_factor,
                }
                image_path = Path("images") / split / f"{example_id}.png"
                render_chart(spec, root / image_path)
                input_rows.append({
                    "example_id": example_id,
                    "split": split,
                    "chart_family": family,
                    "source_seed": seed,
                    "style_preset": style,
                    "pair_group_id": pair_group,
                    "image": image_path.as_posix(),
                    "questions": questions,
                })
                gold_rows.append({
                    "example_id": example_id,
                    "source_seed": seed,
                    "style_preset": style,
                    "pair_group_id": pair_group,
                    "transformation": "answer_changed" if scale_factor != 1 else ("reference" if style == "eval_reference" else "answer_preserved"),
                    "scale_factor": scale_factor,
                    "chart_spec": spec,
                    "source_data": {"labels": labels, "values": values},
                    "answers": gold,
                })
    _write_jsonl(root / "inputs" / f"{split}.jsonl", input_rows)
    _write_jsonl(root / "gold" / f"{split}.jsonl", gold_rows)
    return input_rows, gold_rows


def generate_dataset(output_dir: str | Path) -> dict[str, Any]:
    """Generate the versioned dev/eval data and write its protocol manifest."""
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    dev_inputs, _ = _generate_split(root, "dev", DEV_SEEDS, DEV_STYLES)
    eval_inputs, _ = _generate_split(root, "eval", TEST_SEEDS, TEST_STYLES)
    manifest = {
        "protocol_version": PROTOCOL_VERSION,
        "renderer": "Pillow",
        "pillow_version": pillow_version,
        "chart_families": list(CHART_FAMILIES),
        "dev": {"source_seeds": list(DEV_SEEDS), "style_presets": list(DEV_STYLES), "examples": len(dev_inputs)},
        "eval": {"source_seeds": list(TEST_SEEDS), "style_presets": list(TEST_STYLES), "examples": len(eval_inputs)},
        "numeric_tolerance": {"absolute": NUMERIC_TOLERANCE_ABS, "relative": NUMERIC_TOLERANCE_REL},
        "question_count_per_chart": 4,
        "generation_is_seeded": True,
    }
    (root / "protocol.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    validate_split_isolation(root)
    return manifest


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def resolve_dataset_image(root: str | Path, image: str | Path) -> Path:
    """Resolve an image path and reject paths that escape the dataset root."""
    base = Path(root).resolve(strict=True)
    candidate = (base / image).resolve(strict=False)
    try:
        candidate.relative_to(base)
    except ValueError as exc:
        raise ValueError(f"Dataset image path escapes dataset root: {image}") from exc
    return candidate.resolve(strict=True)


def validate_split_isolation(root: str | Path) -> None:
    """Fail closed if source seeds or template families cross dev/eval."""
    base = Path(root)
    dev = read_jsonl(base / "inputs" / "dev.jsonl")
    evaluation = read_jsonl(base / "inputs" / "eval.jsonl")
    dev_seeds = {row["source_seed"] for row in dev}
    eval_seeds = {row["source_seed"] for row in evaluation}
    dev_styles = {row["style_preset"] for row in dev}
    eval_styles = {row["style_preset"] for row in evaluation}
    if dev_seeds & eval_seeds:
        raise ValueError(f"Source seeds cross splits: {sorted(dev_seeds & eval_seeds)}")
    if dev_styles & eval_styles:
        raise ValueError(f"Template families cross splits: {sorted(dev_styles & eval_styles)}")
    for split in ("dev", "eval"):
        inputs = read_jsonl(base / "inputs" / f"{split}.jsonl")
        gold = read_jsonl(base / "gold" / f"{split}.jsonl")
        input_ids = [row["example_id"] for row in inputs]
        gold_ids = [row["example_id"] for row in gold]
        if len(input_ids) != len(set(input_ids)) or len(gold_ids) != len(set(gold_ids)):
            raise ValueError(f"Duplicate example IDs in {split} inputs or gold")
        if set(input_ids) != set(gold_ids):
            raise ValueError(f"Input/gold example IDs differ for {split}")
        gold_by_id = {row["example_id"]: row for row in gold}
        shared_fields = ("source_seed", "style_preset", "pair_group_id")
        for input_row in inputs:
            gold_row = gold_by_id[input_row["example_id"]]
            if any(input_row[field] != gold_row[field] for field in shared_fields):
                raise ValueError(f"Input/gold grouping metadata differs for {input_row['example_id']}")
            question_ids = [question["id"] for question in input_row["questions"]]
            answer_ids = set(gold_row["answers"])
            if len(question_ids) != len(set(question_ids)) or set(question_ids) != answer_ids:
                raise ValueError(f"Question/answer IDs differ for {input_row['example_id']}")
        paired: dict[str, list[dict[str, Any]]] = {}
        for row in gold:
            paired.setdefault(row["pair_group_id"], []).append(row)
        for pair_id, variants in paired.items():
            reference = next((row for row in variants if row["scale_factor"] == 1), None)
            if reference is None:
                raise ValueError(f"Pair {pair_id} has no unscaled reference")
            for variant in variants:
                if (
                    variant["chart_spec"]["chart_family"] != reference["chart_spec"]["chart_family"]
                    or variant["chart_spec"]["labels"] != reference["chart_spec"]["labels"]
                    or variant["chart_spec"]["values"] != reference["chart_spec"]["values"]
                ):
                    raise ValueError(f"Pair {pair_id} has inconsistent chart data")
                if variant["source_data"] != reference["source_data"]:
                    raise ValueError(f"Pair {pair_id} has inconsistent source data")
                for question_id, reference_answer in reference["answers"].items():
                    candidate_answer = variant["answers"].get(question_id)
                    if candidate_answer is None:
                        raise ValueError(f"Pair {pair_id} is missing answer {question_id}")
                    if (
                        candidate_answer["answer_type"] != reference_answer["answer_type"]
                        or candidate_answer["task_family"] != reference_answer["task_family"]
                    ):
                        raise ValueError(f"Pair {pair_id} has inconsistent answer metadata")
                    expected_answer = reference_answer["answer"]
                    if reference_answer["answer_type"] == "numeric":
                        expected_answer *= variant["scale_factor"]
                    if candidate_answer["answer"] != expected_answer:
                        raise ValueError(
                            f"Pair {pair_id} has an invalid transformed answer for {question_id}"
                        )
        if any("answers" in row or "source_data" in row or "chart_spec" in row or "transformation" in row or "scale_factor" in row for row in inputs):
            raise ValueError(f"Gold/source fields leaked into {split} model inputs")

