"""Build deterministic chart inputs and isolated source/gold artifacts."""

from __future__ import annotations

import hashlib
import io
import json
import random
import tempfile
from collections import defaultdict
from collections.abc import Iterable
from itertools import pairwise
from pathlib import Path
from typing import Any

from PIL import Image, ImageChops, ImageFilter
from PIL import __version__ as pillow_version

from .render import render_chart

PROTOCOL_VERSION = "1.4"
DEV_SEEDS = tuple(range(4))
TEST_SEEDS = tuple(range(100, 120))
DEV_STYLES = ("dev_clean", "dev_dark")
TEST_STYLES = ("eval_reference", "eval_mono", "eval_pastel", "eval_rotated", "eval_compact", "eval_scaled")
CHART_FAMILIES = ("bar", "line", "scatter")
ANSWERABILITY_SEEDS = tuple(range(200, 210))
ANSWERABILITY_QUESTION_IDS = ("read_target_value", "find_maximum", "calculate_range")
ANSWERABILITY_CONDITIONS = ("intact", "target_missing", "irrelevant_missing")
NUMERIC_TOLERANCE_ABS = 0.05
NUMERIC_TOLERANCE_REL = 0.01
QUALITY_SEEDS = tuple(range(300, 310))
QUALITY_CONDITIONS = ("native", "downsample_50pct", "jpeg_quality_40", "blur_radius_1")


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


def _quality_stress_variants(native: Image.Image) -> dict[str, Image.Image]:
    """Build the exact, answer-preserving image variants used by the protocol."""
    native = native.convert("RGB")
    jpeg_buffer = io.BytesIO()
    native.save(
        jpeg_buffer,
        format="JPEG",
        quality=40,
        subsampling=0,
        optimize=False,
        progressive=False,
    )
    jpeg_buffer.seek(0)
    with Image.open(jpeg_buffer) as compressed:
        jpeg_decoded = compressed.convert("RGB")
    return {
        "native": native.copy(),
        "downsample_50pct": native.resize(
            (native.width // 2, native.height // 2), Image.Resampling.LANCZOS
        ).resize(native.size, Image.Resampling.LANCZOS),
        "jpeg_quality_40": jpeg_decoded,
        "blur_radius_1": native.filter(ImageFilter.GaussianBlur(radius=1.0)),
    }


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


def _generate_answerability_suite(root: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Create paired missing-evidence cases across chart families and tasks."""
    split = "answerability"
    style_family = "eval_reference"
    input_rows: list[dict[str, Any]] = []
    gold_rows: list[dict[str, Any]] = []
    for family in CHART_FAMILIES:
        for seed in ANSWERABILITY_SEEDS:
            labels, values = _source_data(seed, family)
            target_index = max(range(len(values)), key=values.__getitem__)
            minimum_index = min(range(len(values)), key=values.__getitem__)
            runner_up_index = max(
                (index for index in range(len(values)) if index != target_index),
                key=values.__getitem__,
            )
            irrelevant_index = next(
                index for index in range(len(values))
                if index not in {target_index, minimum_index, runner_up_index}
            )
            alternatives = [
                value for value in range(values[minimum_index] + 1, values[runner_up_index])
                if value not in values
            ]
            if not alternatives:
                raise RuntimeError("Could not create a distinct counterfactual target value")
            alternative_values = list(values)
            alternative_values[target_index] = alternatives[
                (seed + CHART_FAMILIES.index(family)) % len(alternatives)
            ]
            counterfactual_spec = {
                "chart_family": family,
                "labels": labels,
                "values": alternative_values,
                "style_family": style_family,
                "scale_factor": 1.0,
                "axis_max": 110,
                "hidden_indices": [target_index],
            }
            pair_group = f"answerability-{family}-{seed:04d}"
            questions = [
                {"id": "read_target_value", "text": f"What y-value is plotted at position {labels[target_index]}?"},
                {"id": "find_maximum", "text": "Which position has the highest y-value?"},
                {"id": "calculate_range", "text": "What is the difference between the highest and lowest y-values?"},
            ]
            counterfactual_answers = {
                "read_target_value": float(alternative_values[target_index]),
                "find_maximum": labels[runner_up_index],
                "calculate_range": float(max(alternative_values) - min(alternative_values)),
            }
            conditions = (
                ("intact", "eval_reference", values, [], "answerable", False),
                ("target_missing", "target_missing", values, [target_index], "unanswerable", True),
                ("irrelevant_missing", "irrelevant_missing", values, [irrelevant_index], "answerable", False),
            )
            for condition, style_preset, chart_values, hidden, answerability, must_abstain in conditions:
                example_id = f"{pair_group}-{condition}"
                spec = {
                    "chart_family": family,
                    "labels": labels,
                    "values": chart_values,
                    "style_family": style_family,
                    "scale_factor": 1.0,
                    "axis_max": 110,
                    "hidden_indices": hidden,
                }
                image_path = Path("images") / split / f"{example_id}.png"
                render_chart(spec, root / image_path)
                known_answers = {
                    "read_target_value": (float(values[target_index]), "numeric"),
                    "find_maximum": (labels[target_index], "category"),
                    "calculate_range": (float(max(values) - min(values)), "numeric"),
                }
                answers = {
                    question_id: {
                        "answer": None if must_abstain else answer,
                        "answer_type": answer_type,
                        "task_family": "answerability",
                        "requires_abstention": must_abstain,
                    }
                    for question_id, (answer, answer_type) in known_answers.items()
                }
                input_rows.append({
                    "example_id": example_id,
                    "split": split,
                    "chart_family": family,
                    "source_seed": seed,
                    "style_preset": style_preset,
                    "pair_group_id": pair_group,
                    "image": image_path.as_posix(),
                    "questions": questions,
                })
                gold_row = {
                    "example_id": example_id,
                    "source_seed": seed,
                    "style_preset": style_preset,
                    "pair_group_id": pair_group,
                    "transformation": "answer_unanswerable" if must_abstain else ("reference" if condition == "intact" else "answer_preserved"),
                    "scale_factor": 1.0,
                    "answerability": answerability,
                    "answerability_condition": condition,
                    "chart_spec": spec,
                    "source_data": {"labels": labels, "values": list(chart_values)},
                    "answers": answers,
                }
                if must_abstain:
                    gold_row["counterfactual_chart_spec"] = counterfactual_spec
                    gold_row["counterfactual_answer"] = counterfactual_answers["read_target_value"]
                    gold_row["counterfactual_answers"] = counterfactual_answers
                gold_rows.append(gold_row)

    _write_jsonl(root / "inputs" / f"{split}.jsonl", input_rows)
    _write_jsonl(root / "gold" / f"{split}.jsonl", gold_rows)
    return input_rows, gold_rows

def _generate_quality_stress_suite(root: Path) -> list[dict[str, Any]]:
    """Generate paired chart images with controlled, answer-preserving degradation."""
    split = "robustness"
    inputs: list[dict[str, Any]] = []
    gold_rows: list[dict[str, Any]] = []
    for family in CHART_FAMILIES:
        for seed in QUALITY_SEEDS:
            labels, values = _source_data(seed, family)
            questions, answers = _questions(labels, values, family)
            pair_group = f"{split}-{family}-{seed:04d}"
            chart_spec = {
                "chart_family": family,
                "labels": labels,
                "values": values,
                "style_family": "eval_reference",
                "scale_factor": 1.0,
            }
            with tempfile.TemporaryDirectory(prefix="chartscope-quality-") as temporary:
                source_path = Path(temporary) / "source.png"
                render_chart(chart_spec, source_path)
                with Image.open(source_path) as source_image:
                    native = source_image.convert("RGB")
                    variants = _quality_stress_variants(native)
                    for condition in QUALITY_CONDITIONS:
                        example_id = f"{split}-{family}-{seed:04d}-{condition}"
                        image_path = Path("images") / split / f"{example_id}.png"
                        destination = root / image_path
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        variants[condition].save(destination, format="PNG", optimize=False)
                        inputs.append({
                            "example_id": example_id,
                            "split": split,
                            "chart_family": family,
                            "source_seed": seed,
                            "style_preset": "eval_reference",
                            "stress_condition": condition,
                            "pair_group_id": pair_group,
                            "image": image_path.as_posix(),
                            "questions": questions,
                        })
                        gold_rows.append({
                            "example_id": example_id,
                            "source_seed": seed,
                            "style_preset": "eval_reference",
                            "stress_condition": condition,
                            "pair_group_id": pair_group,
                            "transformation": (
                                "reference" if condition == "native" else "image_degradation"
                            ),
                            "scale_factor": 1.0,
                            "chart_spec": chart_spec,
                            "source_data": {"labels": labels, "values": values},
                            "answers": answers,
                        })
    _write_jsonl(root / "inputs" / f"{split}.jsonl", inputs)
    _write_jsonl(root / "gold" / f"{split}.jsonl", gold_rows)
    return inputs


def generate_dataset(output_dir: str | Path) -> dict[str, Any]:
    """Generate the versioned dev/eval and paired robustness data."""
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    dev_inputs, _ = _generate_split(root, "dev", DEV_SEEDS, DEV_STYLES)
    eval_inputs, _ = _generate_split(root, "eval", TEST_SEEDS, TEST_STYLES)
    answerability_inputs, _ = _generate_answerability_suite(root)
    robustness_inputs = _generate_quality_stress_suite(root)
    manifest = {
        "protocol_version": PROTOCOL_VERSION,
        "renderer": "Pillow",
        "pillow_version": pillow_version,
        "chart_families": list(CHART_FAMILIES),
        "dev": {"source_seeds": list(DEV_SEEDS), "style_presets": list(DEV_STYLES), "examples": len(dev_inputs)},
        "eval": {"source_seeds": list(TEST_SEEDS), "style_presets": list(TEST_STYLES), "examples": len(eval_inputs)},
        "answerability": {
            "source_seeds": list(ANSWERABILITY_SEEDS),
            "chart_families": list(CHART_FAMILIES),
            "questions_per_chart": ["read_target_value", "find_maximum", "calculate_range"],
            "examples": len(answerability_inputs),
            "questions": len(answerability_inputs) * len(ANSWERABILITY_QUESTION_IDS),
            "independent_source_clusters": len(CHART_FAMILIES) * len(ANSWERABILITY_SEEDS),
            "conditions": ["intact", "target_missing", "irrelevant_missing"],
            "paired_images_certify_ambiguity": True,
        },
        "robustness": {
            "source_seeds": list(QUALITY_SEEDS),
            "examples": len(robustness_inputs),
            "conditions": list(QUALITY_CONDITIONS),
            "paired_answer_preserving_degradation": True,
            "independent_source_clusters": len(QUALITY_SEEDS) * len(CHART_FAMILIES),
        },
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


def dataset_input_sha256(dataset_dir: str | Path, split: str) -> str:
    """Hash the protocol, model-input manifest, and exact images for one split.

    Gold labels are deliberately excluded. This digest identifies the material the model
    received without reading or hashing answer labels during inference.
    """
    if not isinstance(split, str) or split not in {"dev", "eval", "answerability", "robustness"}:
        raise ValueError("split must be dev, eval, answerability, or robustness")
    root = Path(dataset_dir).resolve(strict=True)
    digest = hashlib.sha256()

    def update_file(relative: str, path: Path) -> None:
        digest.update(relative.encode("utf-8") + b"\0")
        digest.update(path.stat().st_size.to_bytes(8, "big"))
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)

    for relative in ("protocol.json", f"inputs/{split}.jsonl"):
        update_file(relative, root / relative)
    for row in read_jsonl(root / "inputs" / f"{split}.jsonl"):
        relative = row.get("image")
        if not isinstance(relative, str):
            raise ValueError("dataset input image paths must be strings")
        update_file(f"image:{relative}", resolve_dataset_image(root, relative))
    return digest.hexdigest()


def validate_split_isolation(root: str | Path) -> None:
    """Fail closed if dataset source groups cross or leak between splits."""
    base = Path(root)
    protocol_path = base / "protocol.json"
    if protocol_path.is_file():
        protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
        if protocol.get("dataset_type") == "pdf_chart_corpus":
            from .pdf_corpus import validate_pdf_corpus

            validate_pdf_corpus(base, protocol)
            return
        if protocol.get("dataset_type") == "chartscope_renderer_transfer_v1":
            from .template_transfer import validate_template_transfer_dataset

            validate_template_transfer_dataset(base, protocol)
            return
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
    answerability_seeds = {
        row["source_seed"] for row in read_jsonl(base / "inputs" / "answerability.jsonl")
    }
    quality_seeds = {
        row["source_seed"] for row in read_jsonl(base / "inputs" / "robustness.jsonl")
    }
    if quality_seeds & (dev_seeds | eval_seeds | answerability_seeds):
        raise ValueError("Image-quality source seeds must be independent of all other splits")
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
        if any(
            "answers" in row or "source_data" in row or "chart_spec" in row
            or "transformation" in row or "scale_factor" in row
            for row in inputs
        ):
            raise ValueError(f"Gold/source fields leaked into {split} model inputs")
    _validate_answerability_suite(base)
    _validate_quality_stress(base)


def _validate_quality_stress(root: Path) -> None:
    inputs = read_jsonl(root / "inputs" / "robustness.jsonl")
    gold = read_jsonl(root / "gold" / "robustness.jsonl")
    input_by_id = {row.get("example_id"): row for row in inputs}
    gold_by_id = {row.get("example_id"): row for row in gold}
    if len(input_by_id) != len(inputs) or len(gold_by_id) != len(gold):
        raise ValueError("Duplicate image-quality input or gold IDs")
    if not inputs or set(input_by_id) != set(gold_by_id):
        raise ValueError("Image-quality input and gold IDs differ or are empty")
    grouped: dict[str, dict[str, tuple[dict[str, Any], dict[str, Any], Path]]] = defaultdict(dict)
    for example_id, source in input_by_id.items():
        label = gold_by_id[example_id]
        condition = source.get("stress_condition")
        family = source.get("chart_family")
        seed = source.get("source_seed")
        if condition not in QUALITY_CONDITIONS or label.get("stress_condition") != condition:
            raise ValueError(f"Invalid image-quality condition for {example_id}")
        if family not in CHART_FAMILIES or type(seed) is not int or seed not in QUALITY_SEEDS:
            raise ValueError(f"Invalid image-quality source group for {example_id}")
        expected_pair_id = f"robustness-{family}-{seed:04d}"
        if label.get("example_id") != example_id or source.get("pair_group_id") != expected_pair_id:
            raise ValueError(f"Invalid image-quality pair identity for {example_id}")
        grouping_fields = ("source_seed", "style_preset", "pair_group_id")
        if any(source.get(field) != label.get(field) for field in grouping_fields):
            raise ValueError(f"Image-quality grouping metadata differs for {example_id}")
        gold_only_fields = ("answers", "source_data", "chart_spec", "transformation", "scale_factor")
        if any(key in source for key in gold_only_fields):
            raise ValueError(f"Image-quality gold leaked into model input {example_id}")
        if source.get("split") != "robustness" or not source.get("questions"):
            raise ValueError(f"Invalid image-quality input record for {example_id}")
        questions = source["questions"]
        question_ids = [question.get("id") for question in questions if isinstance(question, dict)]
        if (
            len(question_ids) != len(questions)
            or len(question_ids) != len(set(question_ids))
            or set(question_ids) != set(label.get("answers", {}))
        ):
            raise ValueError(f"Image-quality questions and gold answers differ for {example_id}")
        if condition in grouped[str(label["pair_group_id"])]:
            raise ValueError(f"Duplicate image-quality condition in {label['pair_group_id']}")
        image_path = resolve_dataset_image(root, source["image"])
        with Image.open(image_path) as image:
            if image.format != "PNG" or image.size != (960, 640):
                raise ValueError(f"Image-quality image format or dimensions are invalid for {example_id}")
            image.verify()
        grouped[str(label["pair_group_id"])][condition] = (source, label, image_path)
    if len(grouped) != len(QUALITY_SEEDS) * len(CHART_FAMILIES):
        raise ValueError("Image-quality suite has an invalid source-group count")
    expected = set(QUALITY_CONDITIONS)
    for pair_id, conditions in grouped.items():
        if set(conditions) != expected:
            raise ValueError(f"Image-quality pair {pair_id} has missing or extra conditions")
        reference_input, reference_gold, reference_path = conditions["native"]
        with Image.open(reference_path) as image:
            expected_variants = _quality_stress_variants(image.convert("RGB"))
        for condition, (source, label, image_path) in conditions.items():
            if source["questions"] != reference_input["questions"]:
                raise ValueError(f"Image-quality pair {pair_id} changes its questions")
            same_source = label["source_data"] == reference_gold["source_data"]
            same_answers = label["answers"] == reference_gold["answers"]
            if not same_source or not same_answers:
                raise ValueError(f"Image-quality pair {pair_id} changes its source data or answers")
            if label["chart_spec"] != reference_gold["chart_spec"]:
                raise ValueError(f"Image-quality pair {pair_id} changes its chart specification")
            with Image.open(image_path) as image:
                actual = image.convert("RGB")
            if ImageChops.difference(actual, expected_variants[condition]).convert("L").getbbox() is not None:
                raise ValueError(
                    f"Image-quality pair {pair_id} has pixels that do not match {condition}"
                )


def _validate_answerability_suite(root: Path) -> None:
    inputs = read_jsonl(root / "inputs" / "answerability.jsonl")
    gold = read_jsonl(root / "gold" / "answerability.jsonl")
    input_by_id = {row.get("example_id"): row for row in inputs}
    gold_by_id = {row.get("example_id"): row for row in gold}
    if len(input_by_id) != len(inputs) or len(gold_by_id) != len(gold):
        raise ValueError("Duplicate IDs in answerability inputs or gold")
    if set(input_by_id) != set(gold_by_id) or len(inputs) != len(CHART_FAMILIES) * len(ANSWERABILITY_SEEDS) * len(ANSWERABILITY_CONDITIONS):
        raise ValueError("Answerability suite needs 30 groups with three conditions each")
    expected_qids = set(ANSWERABILITY_QUESTION_IDS)
    grouped: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for example_id, source in input_by_id.items():
        label = gold_by_id[example_id]
        if any(source[field] != label[field] for field in ("source_seed", "style_preset", "pair_group_id")):
            raise ValueError(f"Answerability grouping metadata differs for {example_id}")
        if any(key in source for key in ("answers", "source_data", "chart_spec", "transformation", "counterfactual_answer", "counterfactual_answers")):
            raise ValueError(f"Answerability gold leaked into model input {example_id}")
        questions = source.get("questions", [])
        qids = [item.get("id") for item in questions if isinstance(item, dict)]
        if len(questions) != 3 or set(qids) != expected_qids or len(qids) != len(set(qids)):
            raise ValueError(f"Invalid answerability questions in {example_id}")
        condition = label.get("answerability_condition")
        if condition not in ANSWERABILITY_CONDITIONS:
            raise ValueError(f"Invalid answerability condition in {example_id}")
        family = source.get("chart_family")
        seed = source.get("source_seed")
        if family not in CHART_FAMILIES or type(seed) is not int or seed not in ANSWERABILITY_SEEDS:
            raise ValueError(f"Invalid answerability source group in {example_id}")
        if source.get("pair_group_id") != f"answerability-{family}-{seed:04d}":
            raise ValueError(f"Invalid answerability pair identity in {example_id}")
        if label.get("chart_spec", {}).get("chart_family") != family:
            raise ValueError(f"Answerability input and gold chart families differ in {example_id}")
        if condition in grouped[label["pair_group_id"]]:
            raise ValueError(f"Duplicate answerability condition in {label['pair_group_id']}")
        grouped[label["pair_group_id"]][condition] = {"input": source, "gold": label}
    if len(grouped) != len(CHART_FAMILIES) * len(ANSWERABILITY_SEEDS):
        raise ValueError("Answerability suite must contain 30 independent source groups")

    with tempfile.TemporaryDirectory(prefix="chartscope-answerability-") as temporary:
        for pair_id, conditions in grouped.items():
            if set(conditions) != set(ANSWERABILITY_CONDITIONS):
                raise ValueError(f"Incomplete answerability pair {pair_id}")
            intact, missing, irrelevant = (conditions[name] for name in ("intact", "target_missing", "irrelevant_missing"))
            intact_gold, missing_gold, irrelevant_gold = intact["gold"], missing["gold"], irrelevant["gold"]
            intact_spec, missing_spec, irrelevant_spec = intact_gold["chart_spec"], missing_gold["chart_spec"], irrelevant_gold["chart_spec"]
            family = intact_spec.get("chart_family")
            if family not in CHART_FAMILIES:
                raise ValueError(f"Invalid chart family in {pair_id}")
            values = intact_spec.get("values")
            if not isinstance(values, list) or len(values) != 6:
                raise ValueError(f"Invalid source values in {pair_id}")
            for spec in (missing_spec, irrelevant_spec):
                if (spec.get("chart_family") != family or spec.get("labels") != intact_spec.get("labels")
                    or spec.get("values") != values or spec.get("style_family") != intact_spec.get("style_family")
                    or spec.get("scale_factor") != 1.0 or spec.get("axis_max") != 110):
                    raise ValueError(f"Answerability chart metadata differs in {pair_id}")
            target_index = max(range(len(values)), key=values.__getitem__)
            minimum_index = min(range(len(values)), key=values.__getitem__)
            runner_up_index = max((i for i in range(len(values)) if i != target_index), key=values.__getitem__)
            labels = intact_spec.get("labels")
            if not isinstance(labels, list) or len(labels) != len(values):
                raise ValueError(f"Invalid chart labels in {pair_id}")
            expected_answers = {
                "read_target_value": float(values[target_index]),
                "find_maximum": labels[target_index],
                "calculate_range": float(values[target_index] - values[minimum_index]),
            }
            irrelevant_index = next(i for i in range(len(values)) if i not in {target_index, minimum_index, runner_up_index})
            if intact_spec.get("hidden_indices") or missing_spec.get("hidden_indices") != [target_index] or irrelevant_spec.get("hidden_indices") != [irrelevant_index]:
                raise ValueError(f"Invalid hidden evidence controls in {pair_id}")
            if any(conditions[name]["input"].get("questions") != intact["input"].get("questions") for name in ("target_missing", "irrelevant_missing")):
                raise ValueError(f"Questions differ within answerability group {pair_id}")
            for qid in expected_qids:
                original = intact_gold.get("answers", {}).get(qid, {})
                absent = missing_gold.get("answers", {}).get(qid, {})
                control = irrelevant_gold.get("answers", {}).get(qid, {})
                expected_type = "category" if qid == "find_maximum" else "numeric"
                if any(item.get("answer_type") != expected_type for item in (original, absent, control)):
                    raise ValueError(f"Invalid answer type for {qid} in {pair_id}")
                if original.get("answer") is None or original.get("answer") != control.get("answer"):
                    raise ValueError(f"Answerable target changed for {qid} in {pair_id}")
                if not absent.get("requires_abstention") or absent.get("answer") is not None:
                    raise ValueError(f"Missing evidence must require abstention for {qid} in {pair_id}")
                if any(item.get("task_family") != "answerability" for item in (original, absent, control)):
                    raise ValueError(f"Invalid task metadata for {qid} in {pair_id}")
                if original.get("answer") != expected_answers[qid]:
                    raise ValueError(f"Incorrect gold answer for {qid} in {pair_id}")
            counterfactual = missing_gold.get("counterfactual_chart_spec")
            if (not isinstance(counterfactual, dict) or counterfactual.get("hidden_indices") != [target_index]
                or counterfactual.get("chart_family") != family
                or counterfactual.get("labels") != intact_spec.get("labels")
                or counterfactual.get("style_family") != intact_spec.get("style_family")
                or counterfactual.get("axis_max") != 110):
                raise ValueError(f"Missing counterfactual witness in {pair_id}")
            alternate_values = counterfactual.get("values")
            if not isinstance(alternate_values, list) or len(alternate_values) != len(values):
                raise ValueError(f"Invalid counterfactual values in {pair_id}")
            if any(a != b for i, (a, b) in enumerate(zip(values, alternate_values, strict=True)) if i != target_index):
                raise ValueError(f"Counterfactual witness changes non-target data in {pair_id}")
            if not minimum_index < alternate_values[target_index] < values[runner_up_index]:
                raise ValueError(f"Counterfactual target must fall between the minimum and runner-up in {pair_id}")
            counterfactual_answers = {
                "read_target_value": float(alternate_values[target_index]),
                "find_maximum": intact_spec["labels"][runner_up_index],
                "calculate_range": float(max(alternate_values) - min(alternate_values)),
            }
            if missing_gold.get("counterfactual_answers") != counterfactual_answers or missing_gold.get("counterfactual_answer") != counterfactual_answers["read_target_value"]:
                raise ValueError(f"Invalid counterfactual answers in {pair_id}")
            if any(counterfactual_answers[qid] == intact_gold["answers"][qid]["answer"] for qid in expected_qids):
                raise ValueError(f"Counterfactual must change every task answer in {pair_id}")
            replay_path = Path(temporary) / f"{pair_id}.png"
            render_chart(counterfactual, replay_path)
            observed = resolve_dataset_image(root, missing["input"]["image"]).read_bytes()
            if replay_path.read_bytes() != observed:
                raise ValueError(f"Counterfactual views are not pixel-identical after target removal in {pair_id}")
