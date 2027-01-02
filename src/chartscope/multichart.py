"""Deterministic paired-chart reasoning data, inference, and scoring."""

from __future__ import annotations

import hashlib
import json
import random
import statistics
import tempfile
import time
from collections import defaultdict
from itertools import combinations_with_replacement
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont
from PIL import __version__ as pillow_version

from .dataset import CHART_FAMILIES, _source_data, read_jsonl, resolve_dataset_image
from .fileio import write_text_atomically
from .inference import (
    MODEL_ID,
    MODEL_REVISION,
    PROMPT_VERSION,
    _make_backend,
    _prepare_run_output,
    _write_run_outputs,
)
from .render import HEIGHT, WIDTH, render_chart
from .scoring import _answer_map, _is_correct

PROTOCOL_VERSION = "chartscope-multichart-1.2"
DEV_SEEDS = tuple(range(300, 310))
EVAL_SEEDS = tuple(range(400, 430))
DEV_STYLES = ("dev_clean",)
EVAL_STYLES = ("eval_reference", "eval_rotated", "eval_compact")
QUESTIONS = (
    ("mean_a", "What is the arithmetic mean of the y-values in Chart A? Give a number, rounded to at most three decimal places."),
    ("mean_b", "What is the arithmetic mean of the y-values in Chart B? Give a number, rounded to at most three decimal places."),
    ("range_a", "What is the range (highest y-value minus lowest y-value) in Chart A? Give a number."),
    ("range_b", "What is the range (highest y-value minus lowest y-value) in Chart B? Give a number."),
    ("higher_mean", "Which chart (A or B) has the higher average y-value?"),
    ("larger_range", "Which chart (A or B) has the larger range (highest minus lowest y-value)?"),
)
READING_QUESTION_IDS = ("mean_a", "mean_b", "range_a", "range_b")
COMPARISON_PREREQUISITES = {
    "higher_mean": ("mean_a", "mean_b"),
    "larger_range": ("range_a", "range_b"),
}
_LEGACY_MODEL_BACKENDS = {
    "mlx-gemma-4-e4b-it-4bit",
    "magnitude-local-openai-compatible",
    "local-openai-compatible-vlm",
}


def _jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_text_atomically(path, "".join(json.dumps(row, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n" for row in rows))


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def multichart_dataset_sha256(dataset_dir: str | Path, split: str) -> str:
    """Hash every input, label, manifest, and image used by one split."""
    root = Path(dataset_dir).resolve(strict=True)
    digest = hashlib.sha256()
    for relative in ("protocol.json", f"inputs/{split}.jsonl", f"gold/{split}.jsonl"):
        digest.update(relative.encode("utf-8") + b"\0")
        digest.update((root / relative).read_bytes())
    for row in read_jsonl(root / "inputs" / f"{split}.jsonl"):
        relative = row["image"]
        digest.update(relative.encode("utf-8") + b"\0")
        with resolve_dataset_image(root, relative).open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def _render_pair(root: Path, row: dict[str, Any], gold: dict[str, Any]) -> None:
    with tempfile.TemporaryDirectory(prefix="chartscope-pair-") as temporary:
        paths = [Path(temporary) / "a.png", Path(temporary) / "b.png"]
        for spec, path in zip(gold["chart_specs"], paths, strict=True):
            render_chart(spec, path)
        canvas = Image.new("RGB", (WIDTH * 2, HEIGHT + 44), "#f5f7fa")
        draw = ImageDraw.Draw(canvas)
        font = ImageFont.load_default(size=22)
        draw.text((WIDTH // 2, 22), "Chart A", fill="#17212b", font=font, anchor="mm")
        draw.text((WIDTH + WIDTH // 2, 22), "Chart B", fill="#17212b", font=font, anchor="mm")
        for index, path in enumerate(paths):
            with Image.open(path) as source:
                canvas.paste(source.convert("RGB"), (index * WIDTH, 44))
        destination = root / row["image"]
        destination.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(destination, format="PNG", optimize=False)


def _stats(values: list[int]) -> tuple[float, int]:
    return statistics.mean(values), max(values) - min(values)


def _pair_data(seed: int, family_a: str, family_b: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    labels_a, values_a = _source_data(seed, family_a)
    labels_b, values_b = _source_data(seed + 10000, family_b)
    specs = [
        {"chart_family": family_a, "labels": labels_a, "values": values_a, "style_family": "eval_reference", "axis_max": 110},
        {"chart_family": family_b, "labels": labels_b, "values": values_b, "style_family": "eval_reference", "axis_max": 110},
    ]
    # Reject close answers because visual reading uncertainty would dominate reasoning.
    attempts = 0
    while True:
        stats_a, stats_b = _stats(values_a), _stats(values_b)
        if abs(stats_a[0] - stats_b[0]) >= 8 and abs(stats_a[1] - stats_b[1]) >= 12:
            break
        attempts += 1
        if attempts > 1000:
            raise RuntimeError("Unable to create a pair with separated answers")
        labels_b, values_b = _source_data(seed + 10000 + attempts, family_b)
        specs[1] = {**specs[1], "labels": labels_b, "values": values_b}
    answers = {
        "mean_a": {"answer": stats_a[0], "answer_type": "numeric"},
        "mean_b": {"answer": stats_b[0], "answer_type": "numeric"},
        "range_a": {"answer": stats_a[1], "answer_type": "numeric"},
        "range_b": {"answer": stats_b[1], "answer_type": "numeric"},
        "higher_mean": {"answer": "A" if stats_a[0] > stats_b[0] else "B", "answer_type": "category"},
        "larger_range": {"answer": "A" if stats_a[1] > stats_b[1] else "B", "answer_type": "category"},
    }
    return specs, {"answers": answers, "statistics": {"A": {"mean": stats_a[0], "range": stats_a[1]}, "B": {"mean": stats_b[0], "range": stats_b[1]}}}


def generate_multichart_dataset(output_dir: str | Path) -> dict[str, Any]:
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("multichart dataset path must be a real directory")
    inputs: dict[str, list[dict[str, Any]]] = {"dev": [], "eval": []}
    gold_rows: dict[str, list[dict[str, Any]]] = {"dev": [], "eval": []}
    for split, seeds, styles in (("dev", DEV_SEEDS, DEV_STYLES), ("eval", EVAL_SEEDS, EVAL_STYLES)):
        for seed in seeds:
            for family_a, family_b in combinations_with_replacement(CHART_FAMILIES, 2):
                base_specs, answer_data = _pair_data(seed, family_a, family_b)
                pair_group = f"{split}-{seed:04d}"
                for style in styles:
                    example_id = f"{split}-{seed:04d}-{family_a}-{family_b}-{style}"
                    specs = [{**spec, "style_family": style} for spec in base_specs]
                    row = {
                        "example_id": example_id, "split": split, "source_seed": seed,
                        "pair_group_id": pair_group, "chart_families": [family_a, family_b],
                        "style_preset": style, "image": f"images/{split}/{example_id}.png",
                        "questions": [{"id": qid, "text": question} for qid, question in QUESTIONS],
                    }
                    gold = {"example_id": example_id, "source_seed": seed, "pair_group_id": pair_group,
                            "chart_specs": specs, **answer_data}
                    _render_pair(root, row, gold)
                    gold["image_sha256"] = _file_sha256(root / row["image"])
                    inputs[split].append(row)
                    gold_rows[split].append(gold)
        _jsonl(root / "inputs" / f"{split}.jsonl", inputs[split])
        _jsonl(root / "gold" / f"{split}.jsonl", gold_rows[split])
    manifest = {
        "protocol_version": PROTOCOL_VERSION, "renderer": "Pillow", "pillow_version": pillow_version,
        "development_seeds": list(DEV_SEEDS), "evaluation_seeds": list(EVAL_SEEDS),
        "development_styles": list(DEV_STYLES), "evaluation_styles": list(EVAL_STYLES),
        "family_pairs": [list(pair) for pair in combinations_with_replacement(CHART_FAMILIES, 2)],
        "dev_examples": len(inputs["dev"]), "eval_examples": len(inputs["eval"]),
        "questions_per_example": len(QUESTIONS), "gold_separate_from_inputs": True,
        "limitations": ["Synthetic charts from one renderer", "Two charts are shown side-by-side", "Not evidence of model performance until a local model run is scored"],
    }
    write_text_atomically(root / "protocol.json", json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    validate_multichart_dataset(root)
    return manifest


def validate_multichart_dataset(dataset_dir: str | Path) -> tuple[dict[str, list[dict[str, Any]]], dict[str, list[dict[str, Any]]]]:
    root = Path(dataset_dir).resolve(strict=True)
    protocol = json.loads((root / "protocol.json").read_text(encoding="utf-8"))
    if protocol.get("protocol_version") != PROTOCOL_VERSION:
        raise ValueError("unsupported multichart protocol")
    input_by_split: dict[str, list[dict[str, Any]]] = {}
    gold_by_split: dict[str, list[dict[str, Any]]] = {}
    seed_sets: dict[str, set[int]] = {}
    style_sets: dict[str, set[str]] = {}
    for split in ("dev", "eval"):
        inputs = read_jsonl(root / "inputs" / f"{split}.jsonl")
        gold = read_jsonl(root / "gold" / f"{split}.jsonl")
        by_id = {r.get("example_id"): r for r in gold}
        if len(by_id) != len(gold) or len({r.get("example_id") for r in inputs}) != len(inputs) or set(by_id) != {r.get("example_id") for r in inputs}:
            raise ValueError(f"multichart input/gold IDs are invalid for {split}")
        for row in inputs:
            label = by_id[row["example_id"]]
            if set(row) != {"example_id", "split", "source_seed", "pair_group_id", "chart_families", "style_preset", "image", "questions"}:
                raise ValueError(f"unexpected model input fields: {row['example_id']}")
            expected_questions = [{"id": qid, "text": text} for qid, text in QUESTIONS]
            if row["questions"] != expected_questions:
                raise ValueError("multichart question text does not match protocol")
            if set(label["answers"]) != {qid for qid, _ in QUESTIONS}:
                raise ValueError("question and answer IDs do not match protocol")
            if (
                row["split"] != split
                or row["source_seed"] != label["source_seed"]
                or row["pair_group_id"] != label["pair_group_id"]
                or row["pair_group_id"] != f"{split}-{row['source_seed']:04d}"
                or row["chart_families"] not in [list(pair) for pair in combinations_with_replacement(CHART_FAMILIES, 2)]
                or row["style_preset"] not in (DEV_STYLES if split == "dev" else EVAL_STYLES)
            ):
                raise ValueError("input and gold group metadata differ")
            if len(label.get("chart_specs", [])) != 2:
                raise ValueError("multichart gold must contain exactly two chart specifications")
            if (root / row["image"]).is_symlink():
                raise ValueError("multichart image must not be a symlink")
            image = resolve_dataset_image(root, row["image"])
            if label.get("image_sha256") != _file_sha256(image):
                raise ValueError("multichart image hash does not match gold manifest")
            expected_specs, expected = _pair_data(label["source_seed"], *row["chart_families"])
            for expected_spec, actual_spec in zip(expected_specs, label["chart_specs"], strict=True):
                if any(actual_spec[k] != expected_spec[k] for k in ("chart_family", "labels", "values", "axis_max")) or actual_spec.get("style_family") != row["style_preset"]:
                    raise ValueError("gold source data does not match its deterministic seed")
            if label["answers"] != expected["answers"] or label.get("statistics") != expected["statistics"]:
                raise ValueError("multichart answers or statistics do not match source data")
        input_by_split[split], gold_by_split[split] = inputs, gold
        seed_sets[split] = {r["source_seed"] for r in inputs}
        style_sets[split] = {r["style_preset"] for r in inputs}
    if seed_sets["dev"] & seed_sets["eval"] or style_sets["dev"] & style_sets["eval"]:
        raise ValueError("multichart development and evaluation data overlap")
    return input_by_split, gold_by_split


def run_multichart(dataset_dir: str | Path, output_dir: str | Path, split: str = "eval", backend_name: str = "fixture") -> dict[str, Any]:
    if split not in {"dev", "eval"}:
        raise ValueError("split must be dev or eval")
    root = Path(dataset_dir).resolve(strict=True)
    inputs, _ = validate_multichart_dataset(root)
    rows = inputs[split]
    backend = _make_backend(backend_name)
    out = _prepare_run_output(output_dir)
    predictions = []
    for row in rows:
        start = time.perf_counter()
        try:
            raw = backend.generate(resolve_dataset_image(root, row["image"]), row["questions"])
            error = None
        except Exception as exc:  # noqa: BLE001 - record each inference failure and continue the run.
            raw, error = "", f"{type(exc).__name__}: {exc}"
        predictions.append({"example_id": row["example_id"], "raw_response": raw, "error": error,
                            "latency_seconds": time.perf_counter() - start})
    digest = multichart_dataset_sha256(root, split)
    metadata = {"benchmark": "chartscope-multichart", "protocol_version": PROTOCOL_VERSION,
                "split": split, "backend": backend.name,
                "model_id": MODEL_ID if backend_name == "mlx" else getattr(backend, "model_id", None),
                "model_revision": MODEL_REVISION if backend_name == "mlx" else None,
                "inference_endpoint": getattr(backend, "api_url", None),
                "prompt_version": PROMPT_VERSION, "dataset_sha256": digest,
                "evaluated_example_ids": [r["example_id"] for r in rows],
                "model_evidence": backend_name in {"mlx", "magnitude", "local-vlm"}}
    _write_run_outputs(out, predictions, metadata)
    return metadata


def _model_evidence(metadata: dict[str, Any]) -> bool:
    """Read the explicit run flag, with a conservative fallback for older runs."""
    recorded = metadata.get("model_evidence")
    if type(recorded) is bool:
        return recorded
    return metadata.get("backend") in _LEGACY_MODEL_BACKENDS


def score_multichart(dataset_dir: str | Path, run_dir: str | Path) -> dict[str, Any]:
    root = Path(dataset_dir).resolve(strict=True)
    run = Path(run_dir)
    metadata = json.loads((run / "run.json").read_text(encoding="utf-8"))
    if metadata.get("benchmark") != "chartscope-multichart" or metadata.get("protocol_version") != PROTOCOL_VERSION:
        raise ValueError("run does not match the multichart protocol")
    split = metadata.get("split")
    if split not in {"dev", "eval"}:
        raise ValueError("run has invalid split")
    if metadata.get("dataset_sha256") != multichart_dataset_sha256(root, split):
        raise ValueError("run dataset hash does not match current multichart inputs, gold, and images")
    model_evidence = _model_evidence(metadata)
    inputs, gold = validate_multichart_dataset(root)
    expected = {row["example_id"]: row for row in inputs[split]}
    labels = {row["example_id"]: row for row in gold[split]}
    declared = metadata.get("evaluated_example_ids")
    expected_ids = set(expected)
    if (
        not isinstance(declared, list)
        or any(not isinstance(example_id, str) for example_id in declared)
        or len(declared) != len(expected_ids)
        or set(declared) != expected_ids
    ):
        raise ValueError("run must cover every example in the declared split")
    records = read_jsonl(run / "predictions.jsonl")
    ids = [row.get("example_id") for row in records]
    if (
        any(not isinstance(example_id, str) for example_id in ids)
        or len(ids) != len(set(ids))
        or set(ids) != expected_ids
    ):
        raise ValueError("run must contain exactly its declared examples")
    rows = []
    for record in records:
        source, label = expected[record["example_id"]], labels[record["example_id"]]
        parsed = _answer_map(record.get("raw_response", ""))
        row = {"example_id": record["example_id"], "source_seed": source["source_seed"],
               "pair_group_id": source["pair_group_id"], "style_preset": source["style_preset"],
               "chart_families": source["chart_families"], "inference_error": record.get("error"),
               "answers": {}}
        for qid, _ in QUESTIONS:
            item = parsed.get(qid) if parsed and set(parsed) == {key for key, _ in QUESTIONS} else None
            valid = (
                item is not None
                and isinstance(item.get("abstain"), bool)
                and item.get("abstain") is False
                and "answer" in item
            )
            prediction = item.get("answer") if valid else None
            gold_answer = label["answers"][qid]
            correct, absolute_error = _is_correct(prediction, gold_answer) if valid else (False, None)
            if not correct and gold_answer["answer_type"] == "category":
                prediction = prediction.strip().upper() if isinstance(prediction, str) else prediction
                correct = prediction == gold_answer["answer"]
            row["answers"][qid] = {
                "gold": gold_answer["answer"],
                "answer_type": gold_answer["answer_type"],
                "prediction": prediction,
                "parse_ok": valid,
                "correct": correct,
                "absolute_error": absolute_error,
            }
        rows.append(row)
    groups: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[row["source_seed"]].append(row)
    total = sum(len(row["answers"]) for row in rows)
    correct = sum(answer["correct"] for row in rows for answer in row["answers"].values())
    pair_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        pair = "-".join(row["chart_families"])
        pair_rows[pair].append(row)
    by_pair: dict[str, dict[str, Any]] = {}
    for pair, pair_group in sorted(pair_rows.items()):
        pair_answers = [answer for row in pair_group for answer in row["answers"].values()]
        pair_total = len(pair_answers)
        by_pair[pair] = {
            "examples": len(pair_group),
            "answers": pair_total,
            "accuracy": sum(answer["correct"] for answer in pair_answers) / pair_total
            if pair_total
            else None,
            "parse_rate": sum(answer["parse_ok"] for answer in pair_answers) / pair_total
            if pair_total
            else None,
            "by_question": {
                qid: {
                    "n": sum(qid in row["answers"] for row in pair_group),
                    "accuracy": sum(row["answers"][qid]["correct"] for row in pair_group)
                    / len(pair_group)
                    if pair_group
                    else None,
                }
                for qid, _ in QUESTIONS
            },
        }
    group_keys = sorted(groups)
    all_question_ids = tuple(qid for qid, _ in QUESTIONS)
    comparison_ids = tuple(COMPARISON_PREREQUISITES)
    reading_answers = [row["answers"][qid] for row in rows for qid in READING_QUESTION_IDS]
    comparison_answers = [row["answers"][qid] for row in rows for qid in comparison_ids]

    def stage_metrics(answers: list[dict[str, Any]]) -> dict[str, Any]:
        count = len(answers)
        return {
            "answers": count,
            "parse_rate": sum(answer["parse_ok"] for answer in answers) / count if count else None,
            "accuracy": sum(answer["correct"] for answer in answers) / count if count else None,
        }

    comparison_diagnostics: dict[str, dict[str, Any]] = {}
    for comparison_id, prerequisites in COMPARISON_PREREQUISITES.items():
        eligible = [
            row for row in rows
            if all(row["answers"][qid]["correct"] for qid in prerequisites)
        ]
        ineligible = [
            row for row in rows
            if not all(row["answers"][qid]["correct"] for qid in prerequisites)
        ]
        comparison_diagnostics[comparison_id] = {
            "examples": len(rows),
            "statistics_correct_examples": len(eligible),
            "decision_accuracy_when_statistics_correct": (
                sum(row["answers"][comparison_id]["correct"] for row in eligible) / len(eligible)
                if eligible else None
            ),
            "statistics_incorrect_examples": len(ineligible),
            "decision_accuracy_when_statistics_incorrect": (
                sum(row["answers"][comparison_id]["correct"] for row in ineligible) / len(ineligible)
                if ineligible else None
            ),
        }

    def cluster_interval(question_ids: tuple[str, ...], seed_offset: int) -> list[float] | None:
        if len(group_keys) < 2:
            return None
        rng = random.Random(20261220 + seed_offset)
        estimates = []
        for _ in range(2000):
            chosen = [rng.choice(group_keys) for _ in group_keys]
            sample_answers = [
                row["answers"][qid]
                for key in chosen for row in groups[key] for qid in question_ids
            ]
            estimates.append(sum(answer["correct"] for answer in sample_answers) / len(sample_answers))
        estimates.sort()
        return [estimates[49], estimates[1949]]

    report = {
        "run": metadata,
        "overall": {
            "examples": len(rows),
            "answers": total,
            "parse_rate": (
                sum(answer["parse_ok"] for row in rows for answer in row["answers"].values()) / total
                if total
                else None
            ),
            "accuracy": correct / total if total else None,
            "source_seed_groups": len(groups),
            "accuracy_95_cluster_bootstrap": cluster_interval(all_question_ids, 0),
            "bootstrap_unit": "source seed; all family pairs, questions, and styles stay together",
            "model_evidence": model_evidence,
        },
        "by_stage": {
            "reported_chart_statistics": stage_metrics(reading_answers),
            "chart_comparisons": stage_metrics(comparison_answers),
            "reported_chart_statistics_accuracy_95_cluster_bootstrap": cluster_interval(READING_QUESTION_IDS, 1),
            "chart_comparison_accuracy_95_cluster_bootstrap": cluster_interval(comparison_ids, 2),
        },
        "comparison_diagnostics": comparison_diagnostics,
        "by_question": {
            qid: {
                "n": sum(qid in row["answers"] for row in rows),
                "accuracy": (
                    sum(row["answers"][qid]["correct"] for row in rows) / len(rows)
                    if rows
                    else None
                ),
            }
            for qid, _ in QUESTIONS
        },
        "by_pair": by_pair,
        "rows": rows,
    }
    return report


def write_multichart_report(result: dict[str, Any], output_dir: str | Path) -> Path:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    overall = result["overall"]
    ci = overall["accuracy_95_cluster_bootstrap"]
    ci_text = f"[{ci[0]:.3f}, {ci[1]:.3f}]" if ci else "Not available"
    label = (
        "Pipeline fixture only; not model evidence."
        if not overall["model_evidence"]
        else "Local model run."
    )
    accuracy = (
        f"{overall['accuracy']:.3f}"
        if overall["accuracy"] is not None
        else "not available"
    )
    parse_rate = (
        f"{overall['parse_rate']:.3f}"
        if overall["parse_rate"] is not None
        else "not available"
    )
    lines = [
        "# Multi-chart reasoning report",
        "",
        label,
        "",
        f"- Examples: {overall['examples']}",
        f"- Answers: {overall['answers']}",
        f"- Accuracy: {accuracy}",
        f"- Parse rate: {parse_rate}",
        f"- Independent source groups: {overall['source_seed_groups']}",
        f"- 95% source-group bootstrap interval: {ci_text}",
        "",
        "| Question | Examples | Accuracy |",
        "| --- | ---: | ---: |",
    ]
    for qid, values in result["by_question"].items():
        value = f"{values['accuracy']:.3f}" if values["accuracy"] is not None else "not available"
        lines.append(f"| {qid} | {values['n']} | {value} |")
    stage = result["by_stage"]
    reading_ci = stage["reported_chart_statistics_accuracy_95_cluster_bootstrap"]
    comparison_ci = stage["chart_comparison_accuracy_95_cluster_bootstrap"]
    reading_ci_text = f"[{reading_ci[0]:.3f}, {reading_ci[1]:.3f}]" if reading_ci else "not available"
    comparison_ci_text = f"[{comparison_ci[0]:.3f}, {comparison_ci[1]:.3f}]" if comparison_ci else "not available"

    def metric_text(value: float | None) -> str:
        return f"{value:.3f}" if value is not None else "not available"

    lines += [
        "",
        "## Stage summary",
        "",
        "| Stage | Answers | Parse rate | Accuracy | 95% source-group interval |",
        "| --- | ---: | ---: | ---: | ---: |",
        f"| Reported chart statistics | {stage['reported_chart_statistics']['answers']} | {metric_text(stage['reported_chart_statistics']['parse_rate'])} | {metric_text(stage['reported_chart_statistics']['accuracy'])} | {reading_ci_text} |",
        f"| Chart comparisons | {stage['chart_comparisons']['answers']} | {metric_text(stage['chart_comparisons']['parse_rate'])} | {metric_text(stage['chart_comparisons']['accuracy'])} | {comparison_ci_text} |",
        "",
        "## Comparison accuracy by reported-statistic correctness",
        "",
        "This is a descriptive diagnostic. It does not prove which intermediate values a model used or establish causal error propagation.",
        "",
        "| Comparison | Both required statistics correct | Decision accuracy when both are correct | Decision accuracy when either is incorrect |",
        "| --- | ---: | ---: | ---: |",
    ]
    for qid, values in result["comparison_diagnostics"].items():
        accurate_when_correct = values["decision_accuracy_when_statistics_correct"]
        accurate_when_incorrect = values["decision_accuracy_when_statistics_incorrect"]
        correct_text = f"{accurate_when_correct:.3f}" if accurate_when_correct is not None else "not available"
        incorrect_text = f"{accurate_when_incorrect:.3f}" if accurate_when_incorrect is not None else "not available"
        lines.append(
            f"| {qid} | {values['statistics_correct_examples']} | {correct_text} | {incorrect_text} |"
        )
    if result.get("by_pair"):
        lines += [
            "",
            "## Chart-family pairs",
            "",
            "| Pair | Examples | Answers | Accuracy | Parse rate |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
        for pair, values in result["by_pair"].items():
            accuracy = f"{values['accuracy']:.3f}" if values["accuracy"] is not None else "not available"
            parse_rate = f"{values['parse_rate']:.3f}" if values["parse_rate"] is not None else "not available"
            lines.append(f"| {pair} | {values['examples']} | {values['answers']} | {accuracy} | {parse_rate} |")
        lines += [
            "",
            "| Pair | Question | Answers | Accuracy |",
            "| --- | --- | ---: | ---: |",
        ]
        for pair, values in result["by_pair"].items():
            for qid, question in values["by_question"].items():
                accuracy = (
                    f"{question['accuracy']:.3f}"
                    if question["accuracy"] is not None
                    else "not available"
                )
                lines.append(f"| {pair} | {qid} | {question['n']} | {accuracy} |")
    lines += [
        "",
        "Reported statistics are separate model outputs. The conditional comparison breakdown is descriptive; it does not prove which intermediate values the model used or establish causal error propagation.",
        "",
        "The evaluation uses synthetic charts from one renderer. Do not generalize this result to real-world charts.",
    ]
    path = out / "report.md"
    write_text_atomically(path, "\n".join(lines) + "\n")
    write_text_atomically(out / "metrics.json", json.dumps(result, indent=2, sort_keys=True) + "\n")
    return path
