from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from PIL import Image, ImageChops

from chartscope.dataset import QUALITY_CONDITIONS, read_jsonl, validate_split_isolation
from chartscope.inference import run_inference
from chartscope.report import write_report
from chartscope.scoring import _paired_quality_stress, score_run


def test_quality_stress_inputs_are_paired_and_keep_gold_separate(dataset_dir: Path) -> None:
    inputs = read_jsonl(dataset_dir / "inputs/robustness.jsonl")
    gold = read_jsonl(dataset_dir / "gold/robustness.jsonl")
    assert len(inputs) == 120
    assert len(gold) == len(inputs)
    assert {row["stress_condition"] for row in inputs} == set(QUALITY_CONDITIONS)
    assert len({row["pair_group_id"] for row in inputs}) == 30
    gold_by_id = {row["example_id"]: row for row in gold}
    paired_inputs: dict[str, dict[str, dict[str, object]]] = {}
    for source in inputs:
        leaked_fields = {"answers", "source_data", "chart_spec", "transformation", "scale_factor"}
        assert not (leaked_fields & set(source))
        label = gold_by_id[source["example_id"]]
        assert label["stress_condition"] == source["stress_condition"]
        paired_inputs.setdefault(source["pair_group_id"], {})[source["stress_condition"]] = source
        with Image.open(dataset_dir / source["image"]) as image:
            assert image.size == (960, 640)
            image.verify()
    for variants in paired_inputs.values():
        assert set(variants) == set(QUALITY_CONDITIONS)
        reference = variants["native"]
        reference_gold = gold_by_id[reference["example_id"]]
        for source in variants.values():
            assert source["questions"] == reference["questions"]
            assert gold_by_id[source["example_id"]]["answers"] == reference_gold["answers"]
        with Image.open(dataset_dir / reference["image"]) as source_image:
            native = source_image.convert("RGB")
        for condition in QUALITY_CONDITIONS:
            if condition == "native":
                continue
            with Image.open(dataset_dir / variants[condition]["image"]) as source_image:
                degraded = source_image.convert("RGB")
            difference = ImageChops.difference(native, degraded).convert("L")
            assert difference.getbbox() is not None


def test_quality_stress_validator_rejects_a_missing_condition(
    tmp_path: Path, dataset_dir: Path
) -> None:
    copied = tmp_path / "copied"
    shutil.copytree(dataset_dir, copied)
    input_path = copied / "inputs/robustness.jsonl"
    rows = read_jsonl(input_path)
    rows.pop()
    input_path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    with pytest.raises(ValueError, match="input and gold IDs differ"):
        validate_split_isolation(copied)


def test_quality_stress_validator_rejects_an_image_with_a_false_condition_label(
    tmp_path: Path, dataset_dir: Path
) -> None:
    copied = tmp_path / "copied"
    shutil.copytree(dataset_dir, copied)
    inputs = read_jsonl(copied / "inputs/robustness.jsonl")
    native = next(row for row in inputs if row["stress_condition"] == "native")
    compressed = next(row for row in inputs if row["stress_condition"] == "jpeg_quality_40")
    (copied / compressed["image"]).write_bytes((copied / native["image"]).read_bytes())

    with pytest.raises(ValueError, match="pixels that do not match jpeg_quality_40"):
        validate_split_isolation(copied)


def test_quality_stress_seed_isolation_uses_observed_split_seeds(
    tmp_path: Path, dataset_dir: Path
) -> None:
    copied = tmp_path / "copied"
    shutil.copytree(dataset_dir, copied)
    for relative in ("inputs/dev.jsonl", "gold/dev.jsonl"):
        path = copied / relative
        rows = read_jsonl(path)
        rows[0]["source_seed"] = 300
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    with pytest.raises(ValueError, match="Image-quality source seeds must be independent"):
        validate_split_isolation(copied)


@pytest.mark.parametrize("mutation", ["gold_answer", "leaked_answer", "outside_image"])
def test_quality_stress_validator_rejects_invalid_pair_data(
    tmp_path: Path, dataset_dir: Path, mutation: str
) -> None:
    copied = tmp_path / mutation
    shutil.copytree(dataset_dir, copied)
    input_path = copied / "inputs/robustness.jsonl"
    rows = read_jsonl(input_path)
    if mutation == "leaked_answer":
        rows[0]["answers"] = {"read_value": 42}
        input_path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        expected = "gold leaked"
    elif mutation == "outside_image":
        rows[0]["image"] = "../../outside.png"
        input_path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        expected = "escapes dataset root"
    else:
        gold_path = copied / "gold/robustness.jsonl"
        gold_rows = read_jsonl(gold_path)
        gold_rows[0]["answers"]["read_value"]["answer"] += 1
        gold_path.write_text("".join(json.dumps(row) + "\n" for row in gold_rows), encoding="utf-8")
        expected = "changes its source data or answers"
    with pytest.raises(ValueError, match=expected):
        validate_split_isolation(copied)


def test_quality_stress_score_reports_paired_source_cluster_deltas(
    tmp_path: Path, dataset_dir: Path
) -> None:
    run_dir = tmp_path / "run"
    run_inference(dataset_dir, run_dir, split="robustness", backend_name="fixture")
    inputs = {row["example_id"]: row for row in read_jsonl(dataset_dir / "inputs/robustness.jsonl")}
    gold = {row["example_id"]: row for row in read_jsonl(dataset_dir / "gold/robustness.jsonl")}
    predictions = []
    for example_id, source in inputs.items():
        correct_condition = source["stress_condition"] in {"native", "downsample_50pct"}
        answers = []
        for question in source["questions"]:
            expected = gold[example_id]["answers"][question["id"]]["answer"]
            answer = expected if correct_condition else (
                float(expected) + 100 if isinstance(expected, (int, float)) else "incorrect"
            )
            answers.append({
                "id": question["id"],
                "answer": answer,
                "confidence": 0.8,
                "abstain": False,
            })
        predictions.append({
            "example_id": example_id,
            "raw_response": json.dumps({"answers": answers}),
        })
    (run_dir / "predictions.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in predictions), encoding="utf-8"
    )

    scored = score_run(dataset_dir, run_dir)
    stress = scored["overall"]["paired_quality_stress"]["conditions"]
    assert stress["downsample_50pct"]["accuracy_delta"] == 0
    assert stress["jpeg_quality_40"]["accuracy_delta"] == -1
    assert stress["blur_radius_1"]["accuracy_delta"] == -1
    assert stress["jpeg_quality_40"]["clusters"] == 30
    assert stress["jpeg_quality_40"]["incomplete_clusters"] == 0
    assert stress["jpeg_quality_40"]["question_comparisons"] == 120
    assert stress["jpeg_quality_40"]["paired_cluster_bootstrap_95_ci"] == [-1, -1]

    report_path = write_report(scored, tmp_path / "report")
    report = report_path.read_text(encoding="utf-8")
    assert "Image-quality stress results" in report
    assert "paired source-chart cluster bootstrap" in report
    assert "synthetic raster degradation" in report


def test_quality_stress_scores_equal_weight_complete_clusters_and_excludes_mismatches() -> None:
    rows = []
    conditions = QUALITY_CONDITIONS
    for pair_id, question_ids in (("bar-a", ["q1"]), ("line-b", ["q1", "q2", "q3"])):
        for question_id in question_ids:
            native_correct = pair_id == "bar-a"
            for condition in conditions:
                if condition == "jpeg_quality_40" and pair_id == "line-b" and question_id == "q3":
                    continue
                correct = native_correct
                if condition == "downsample_50pct" and pair_id == "line-b":
                    correct = True
                if condition == "jpeg_quality_40" and pair_id == "bar-a":
                    correct = False
                rows.append({
                    "pair_group_id": pair_id,
                    "stress_condition": condition,
                    "question_id": question_id,
                    "correct": correct,
                })

    scored = _paired_quality_stress(rows)["conditions"]
    downsample = scored["downsample_50pct"]
    assert downsample["native_accuracy"] == 0.5
    assert downsample["condition_accuracy"] == 1.0
    assert downsample["accuracy_delta"] == 0.5
    assert downsample["weighting"] == "equal weight per complete source chart"

    jpeg = scored["jpeg_quality_40"]
    assert jpeg["clusters"] == 1
    assert jpeg["incomplete_clusters"] == 1
    assert jpeg["question_id_mismatches"] == 1
    assert jpeg["question_comparisons"] == 1
    assert jpeg["accuracy_delta"] == -1.0


def test_quality_stress_rejects_non_image_controls(tmp_path: Path, dataset_dir: Path) -> None:
    with pytest.raises(ValueError, match="require the paired image inputs"):
        run_inference(
            dataset_dir,
            tmp_path / "run",
            split="robustness",
            backend_name="fixture",
            control="wrong_image",
        )


def test_quality_stress_per_cell_smoke_keeps_complete_pairs(
    tmp_path: Path, dataset_dir: Path
) -> None:
    run_dir = tmp_path / "smoke"
    metadata = run_inference(
        dataset_dir, run_dir, split="robustness", backend_name="fixture", per_cell=1
    )
    assert len(metadata["evaluated_example_ids"]) == 12
    scored = score_run(dataset_dir, run_dir)
    conditions = scored["overall"]["paired_quality_stress"]["conditions"]
    assert set(conditions) == set(QUALITY_CONDITIONS) - {"native"}
    assert all(item["clusters"] == 3 for item in conditions.values())
    assert all(item["incomplete_clusters"] == 0 for item in conditions.values())
