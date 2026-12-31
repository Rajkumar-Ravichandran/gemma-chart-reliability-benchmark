"""Paired synthetic evaluation across an independent chart renderer."""

from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from PIL import Image
from PIL import __version__ as pillow_version

from .dataset import (
    CHART_FAMILIES,
    TEST_SEEDS,
    _questions,
    _source_data,
    _write_jsonl,
    read_jsonl,
    resolve_dataset_image,
)
from .fileio import write_text_atomically
from .render import render_chart
from .render_transfer import RENDERER_ID, render_transfer_chart

DATASET_TYPE = "chartscope_renderer_transfer_v1"
PROTOCOL_VERSION = "1.1"
BASELINE_STYLE = "primary_reference"
TRANSFER_STYLE = "independent_layout"
BOOTSTRAP_DRAWS = 4000
BOOTSTRAP_SEED = 20261230


def generate_template_transfer_dataset(output_dir: str | Path) -> dict[str, Any]:
    """Build paired examples with identical chart data and two renderer layouts."""
    root = Path(output_dir)
    if root.is_symlink():
        raise ValueError("template-transfer output path must not be a symlink")
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        raise ValueError("template-transfer output directory must be new or empty")
    root.mkdir(parents=True, exist_ok=True)

    inputs: list[dict[str, Any]] = []
    gold: list[dict[str, Any]] = []
    for family in CHART_FAMILIES:
        for seed in TEST_SEEDS:
            labels, values = _source_data(seed, family)
            questions, answers = _questions(labels, values, family)
            pair_group = f"renderer-transfer-{family}-{seed:04d}"
            for style, renderer_id in (
                (BASELINE_STYLE, "chartscope-primary-pillow-v1"),
                (TRANSFER_STYLE, RENDERER_ID),
            ):
                example_id = f"transfer-{family}-{seed:04d}-{style}"
                spec = {
                    "chart_family": family,
                    "labels": labels,
                    "values": values,
                    "style_family": "eval_reference",
                    "scale_factor": 1.0,
                    "axis_max": max(1, math.ceil(max(values) / 5)) * 5,
                }
                image_path = Path("images") / "eval" / f"{example_id}.png"
                destination = root / image_path
                if style == BASELINE_STYLE:
                    render_chart(spec, destination)
                else:
                    render_transfer_chart(spec, destination)
                inputs.append(
                    {
                        "example_id": example_id,
                        "split": "eval",
                        "chart_family": family,
                        "source_seed": seed,
                        "style_preset": style,
                        "pair_group_id": pair_group,
                        "image": image_path.as_posix(),
                        "questions": questions,
                    }
                )
                gold.append(
                    {
                        "example_id": example_id,
                        "source_seed": seed,
                        "style_preset": style,
                        "pair_group_id": pair_group,
                        "renderer_id": renderer_id,
                        "transformation": "renderer_change",
                        "scale_factor": 1.0,
                        "chart_spec": spec,
                        "source_data": {"labels": labels, "values": values},
                        "answers": answers,
                    }
                )

    manifest = {
        "dataset_type": DATASET_TYPE,
        "schema_version": 1,
        "protocol_version": PROTOCOL_VERSION,
        "renderer_transfer_question": (
            "Does accuracy change when the same chart data is drawn by an independent layout implementation?"
        ),
        "chart_families": list(CHART_FAMILIES),
        "source_seeds": list(TEST_SEEDS),
        "source_clusters": len(CHART_FAMILIES) * len(TEST_SEEDS),
        "examples": len(inputs),
        "questions_per_chart": 4,
        "styles": {
            BASELINE_STYLE: "chartscope-primary-pillow-v1",
            TRANSFER_STYLE: RENDERER_ID,
        },
        "renderer_library": "Pillow",
        "pillow_version": pillow_version,
        "paired_source_data": True,
        "model_inputs_exclude_source_data_and_answers": True,
    }
    _write_jsonl(root / "inputs" / "eval.jsonl", inputs)
    _write_jsonl(root / "gold" / "eval.jsonl", gold)
    write_text_atomically(
        root / "protocol.json",
        json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
    )
    validate_template_transfer_dataset(root, manifest)
    return manifest


def validate_template_transfer_dataset(
    root: str | Path, manifest: dict[str, Any] | None = None
) -> None:
    """Reject malformed pairs, leakage, broken image paths, and altered labels."""
    base = Path(root)
    if base.is_symlink() or not base.is_dir():
        raise ValueError("template-transfer dataset path must be a real directory")
    protocol_path = base / "protocol.json"
    protocol = manifest or json.loads(protocol_path.read_text(encoding="utf-8"))
    if (
        protocol.get("dataset_type") != DATASET_TYPE
        or protocol.get("schema_version") != 1
    ):
        raise ValueError("unsupported renderer-transfer dataset type or schema")
    if (
        protocol.get("protocol_version") != PROTOCOL_VERSION
        or protocol.get("chart_families") != list(CHART_FAMILIES)
        or protocol.get("source_seeds") != list(TEST_SEEDS)
        or protocol.get("source_clusters") != len(CHART_FAMILIES) * len(TEST_SEEDS)
        or protocol.get("examples") != len(CHART_FAMILIES) * len(TEST_SEEDS) * 2
        or protocol.get("questions_per_chart") != 4
        or protocol.get("paired_source_data") is not True
        or protocol.get("model_inputs_exclude_source_data_and_answers") is not True
    ):
        raise ValueError(
            "renderer-transfer protocol counts or isolation rules are invalid"
        )
    if protocol.get("styles") != {
        BASELINE_STYLE: "chartscope-primary-pillow-v1",
        TRANSFER_STYLE: RENDERER_ID,
    }:
        raise ValueError("renderer-transfer protocol does not identify both renderers")
    inputs = read_jsonl(base / "inputs" / "eval.jsonl")
    gold = read_jsonl(base / "gold" / "eval.jsonl")
    input_ids = [row.get("example_id") for row in inputs]
    gold_ids = [row.get("example_id") for row in gold]
    expected_count = len(CHART_FAMILIES) * len(TEST_SEEDS) * 2
    if len(inputs) != expected_count or len(gold) != expected_count:
        raise ValueError(
            "renderer-transfer dataset has an unexpected number of examples"
        )
    if len(set(input_ids)) != expected_count or set(input_ids) != set(gold_ids):
        raise ValueError(
            "renderer-transfer input and gold IDs must be unique and match"
        )

    gold_by_id = {row["example_id"]: row for row in gold}
    pairs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in inputs:
        required = {
            "example_id",
            "split",
            "chart_family",
            "source_seed",
            "style_preset",
            "pair_group_id",
            "image",
            "questions",
        }
        if set(row) != required:
            raise ValueError(
                "renderer-transfer model input has unexpected or missing fields"
            )
        if row["split"] != "eval" or row["chart_family"] not in CHART_FAMILIES:
            raise ValueError(
                "renderer-transfer input has an invalid split or chart family"
            )
        if row["style_preset"] not in {BASELINE_STYLE, TRANSFER_STYLE}:
            raise ValueError(
                "renderer-transfer input has an unknown renderer condition"
            )
        if type(row["source_seed"]) is not int or row["source_seed"] not in TEST_SEEDS:
            raise ValueError("renderer-transfer input has an invalid source seed")
        if not isinstance(row["pair_group_id"], str) or not row["pair_group_id"]:
            raise ValueError("renderer-transfer input needs a pair group ID")
        if not isinstance(row["image"], str):
            raise ValueError("renderer-transfer image path must be a string")
        image_path = resolve_dataset_image(base, row["image"])
        try:
            with Image.open(image_path) as image:
                image.verify()
        except (OSError, ValueError) as exc:
            raise ValueError(
                f"invalid renderer-transfer image: {row['image']}"
            ) from exc
        labels, values = _source_data(row["source_seed"], row["chart_family"])
        questions, _ = _questions(labels, values, row["chart_family"])
        if row["questions"] != questions:
            raise ValueError(
                "renderer-transfer questions do not match their source chart"
            )
        label = gold_by_id[row["example_id"]]
        if set(label) != {
            "example_id",
            "source_seed",
            "style_preset",
            "pair_group_id",
            "renderer_id",
            "transformation",
            "scale_factor",
            "chart_spec",
            "source_data",
            "answers",
        }:
            raise ValueError("renderer-transfer gold has unexpected or missing fields")
        if label.get("example_id") != row["example_id"]:
            raise ValueError("renderer-transfer input/gold IDs do not match")
        if any(
            label.get(field) != row[field]
            for field in ("source_seed", "style_preset", "pair_group_id")
        ):
            raise ValueError("renderer-transfer input/gold grouping metadata differs")
        expected_renderer = (
            "chartscope-primary-pillow-v1"
            if row["style_preset"] == BASELINE_STYLE
            else RENDERER_ID
        )
        expected_spec = {
            "chart_family": row["chart_family"],
            "labels": labels,
            "values": values,
            "style_family": "eval_reference",
            "scale_factor": 1.0,
            "axis_max": max(1, math.ceil(max(values) / 5)) * 5,
        }
        if (
            label.get("renderer_id") != expected_renderer
            or label.get("chart_spec") != expected_spec
            or label.get("source_data") != {"labels": labels, "values": values}
            or label.get("answers")
            != _questions(labels, values, row["chart_family"])[1]
            or label.get("scale_factor") != 1.0
            or label.get("transformation") != "renderer_change"
        ):
            raise ValueError(
                "renderer-transfer gold does not match the deterministic source chart"
            )
        pairs[row["pair_group_id"]].append(row)

    if len(pairs) != len(CHART_FAMILIES) * len(TEST_SEEDS):
        raise ValueError("renderer-transfer source groups are not complete")
    for pair_id, pair in pairs.items():
        if len(pair) != 2 or {row["style_preset"] for row in pair} != {
            BASELINE_STYLE,
            TRANSFER_STYLE,
        }:
            raise ValueError(f"renderer-transfer pair {pair_id} is incomplete")
        if len({(row["chart_family"], row["source_seed"]) for row in pair}) != 1:
            raise ValueError(f"renderer-transfer pair {pair_id} changes source data")
        first, second = (gold_by_id[row["example_id"]] for row in pair)
        if (
            first["source_data"] != second["source_data"]
            or first["answers"] != second["answers"]
        ):
            raise ValueError(
                f"renderer-transfer pair {pair_id} changes labels or answers"
            )


def summarize_renderer_transfer(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Measure paired accuracy change with source-chart cluster resampling."""
    grouped: dict[tuple[str, str], dict[str, list[bool]]] = defaultdict(
        lambda: {BASELINE_STYLE: [], TRANSFER_STYLE: []}
    )
    for row in rows:
        style = row.get("style_preset")
        if style not in {BASELINE_STYLE, TRANSFER_STYLE}:
            raise ValueError(
                "renderer-transfer scored row has an unknown renderer condition"
            )
        grouped[(row["pair_group_id"], row["question_id"])][style].append(
            bool(row["correct"])
        )
    by_cluster: dict[str, list[tuple[bool, bool]]] = defaultdict(list)
    for (pair_id, _question_id), variants in grouped.items():
        if len(variants[BASELINE_STYLE]) != 1 or len(variants[TRANSFER_STYLE]) != 1:
            raise ValueError(
                "renderer-transfer run must score each paired question once"
            )
        by_cluster[pair_id].append(
            (variants[BASELINE_STYLE][0], variants[TRANSFER_STYLE][0])
        )
    if not by_cluster:
        raise ValueError(
            "renderer-transfer run contains no complete paired chart questions"
        )

    cluster_scores = []
    paired_questions = 0
    baseline_correct = 0
    transfer_correct = 0
    for pair_id in sorted(by_cluster):
        pairs = by_cluster[pair_id]
        paired_questions += len(pairs)
        baseline_correct += sum(int(before) for before, _after in pairs)
        transfer_correct += sum(int(after) for _before, after in pairs)
        cluster_scores.append(
            (
                sum(int(before) for before, _after in pairs) / len(pairs),
                sum(int(after) for _before, after in pairs) / len(pairs),
            )
        )
    baseline_accuracy = baseline_correct / paired_questions
    transfer_accuracy = transfer_correct / paired_questions
    delta = transfer_accuracy - baseline_accuracy
    rng = random.Random(BOOTSTRAP_SEED)
    draws: list[float] = []
    for _ in range(BOOTSTRAP_DRAWS):
        sample = [
            cluster_scores[rng.randrange(len(cluster_scores))] for _ in cluster_scores
        ]
        draws.append(sum(after - before for before, after in sample) / len(sample))
    draws.sort()
    lower = draws[math.floor(0.025 * (len(draws) - 1))]
    upper = draws[math.ceil(0.975 * (len(draws) - 1))]
    chart_deltas = [
        sum(int(after) - int(before) for before, after in pairs) / len(pairs)
        for pairs in by_cluster.values()
    ]
    return {
        "baseline_style": BASELINE_STYLE,
        "transfer_style": TRANSFER_STYLE,
        "baseline_accuracy": baseline_accuracy,
        "transfer_accuracy": transfer_accuracy,
        "accuracy_delta_transfer_minus_baseline": delta,
        "paired_question_count": paired_questions,
        "independent_source_clusters": len(cluster_scores),
        "clusters_improved": sum(value > 0 for value in chart_deltas),
        "clusters_unchanged": sum(value == 0 for value in chart_deltas),
        "clusters_worsened": sum(value < 0 for value in chart_deltas),
        "delta_ci_95": [lower, upper],
        "bootstrap": {
            "method": "percentile bootstrap resampling paired source charts",
            "draws": BOOTSTRAP_DRAWS,
            "seed": BOOTSTRAP_SEED,
        },
        "limits": [
            "The interval describes only the paired synthetic source charts in this set.",
            "A renderer effect does not establish performance on real-world charts.",
        ],
    }
