import json
import shutil
from itertools import pairwise
from pathlib import Path

import pytest

from chartscope.dataset import (
    _slope,
    generate_dataset,
    read_jsonl,
    resolve_dataset_image,
    validate_split_isolation,
)


def test_protocol_counts_and_disjoint_splits(dataset_dir: Path) -> None:
    manifest = json.loads((dataset_dir / "protocol.json").read_text())
    assert manifest["dev"]["examples"] == 24
    assert manifest["eval"]["examples"] == 360
    assert manifest["answerability"]["examples"] == 90
    assert manifest["answerability"]["questions"] == 270
    assert manifest["answerability"]["independent_source_clusters"] == 30
    dev = read_jsonl(dataset_dir / "inputs/dev.jsonl")
    evaluation = read_jsonl(dataset_dir / "inputs/eval.jsonl")
    assert {row["source_seed"] for row in dev}.isdisjoint({row["source_seed"] for row in evaluation})
    assert {row["style_preset"] for row in dev}.isdisjoint({row["style_preset"] for row in evaluation})
    assert {row["chart_family"] for row in evaluation} == {"bar", "line", "scatter"}
    scatter_rows = [row for row in read_jsonl(dataset_dir / "gold/eval.jsonl") if row["chart_spec"]["chart_family"] == "scatter" and row["style_preset"] == "eval_reference"]
    assert scatter_rows
    for scatter in scatter_rows:
        labels = scatter["chart_spec"]["labels"]
        values = scatter["chart_spec"]["values"]
        assert labels == ["1", "2", "3", "4", "5", "6"]
        assert not all(a < b for a, b in pairwise(values))
        assert not all(a > b for a, b in pairwise(values))
        expected_trend = "increasing" if _slope([float(value) for value in values]) > 0 else "decreasing"
        assert scatter["answers"]["identify_trend"]["answer"] == expected_trend
    scatter_input = next(row for row in read_jsonl(dataset_dir / "inputs/eval.jsonl") if row["chart_family"] == "scatter")
    trend_question = next(q["text"] for q in scatter_input["questions"] if q["id"] == "identify_trend")
    assert trend_question == "What is the direction of association between x and y?"


def test_model_inputs_do_not_contain_gold_or_source_data(dataset_dir: Path) -> None:
    for split in ("dev", "eval"):
        rows = read_jsonl(dataset_dir / "inputs" / f"{split}.jsonl")
        for row in rows:
            assert "answers" not in row
            assert "source_data" not in row
            assert "chart_spec" not in row
            assert "transformation" not in row
            assert "scale_factor" not in row
            assert {"id", "text"} == set(row["questions"][0])
            difference_question = next(q["text"] for q in row["questions"] if q["id"] == "calculate_difference")
            assert "highest and lowest" in difference_question
            assert "position" not in difference_question
        gold_ids = {row["example_id"] for row in read_jsonl(dataset_dir / "gold" / f"{split}.jsonl")}
        assert gold_ids == {row["example_id"] for row in rows}


def test_answerability_suite_has_clean_inputs_and_three_conditions(dataset_dir: Path) -> None:
    inputs = read_jsonl(dataset_dir / "inputs/answerability.jsonl")
    gold = read_jsonl(dataset_dir / "gold/answerability.jsonl")
    assert len(inputs) == 90
    assert {row["answerability_condition"] for row in gold} == {
        "intact", "target_missing", "irrelevant_missing"
    }
    for source in inputs:
        assert not ({"answers", "source_data", "chart_spec", "transformation", "counterfactual_answer"} & set(source))
        assert {question["id"] for question in source["questions"]} == {
            "read_target_value", "find_maximum", "calculate_range"
        }
    targets = [row for row in gold if row["answerability_condition"] == "target_missing"]
    assert len(targets) == 30
    assert all(all(answer["requires_abstention"] for answer in row["answers"].values()) for row in targets)
    assert all(set(row["counterfactual_answers"]) == {"read_target_value", "find_maximum", "calculate_range"} for row in targets)


def test_answerability_validator_rejects_a_nonidentical_counterfactual(tmp_path: Path, dataset_dir: Path) -> None:
    copied = tmp_path / "copied"
    shutil.copytree(dataset_dir, copied)
    gold_path = copied / "gold/answerability.jsonl"
    rows = read_jsonl(gold_path)
    target = next(row for row in rows if row["answerability_condition"] == "target_missing")
    target_index = target["counterfactual_chart_spec"]["hidden_indices"][0]
    non_target_index = next(index for index in range(6) if index != target_index)
    target["counterfactual_chart_spec"]["values"][non_target_index] += 1
    gold_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="changes non-target data"):
        validate_split_isolation(copied)


def test_seeded_generation_has_identical_png_bytes(tmp_path: Path) -> None:
    first, second = tmp_path / "first", tmp_path / "second"
    generate_dataset(first)
    generate_dataset(second)
    paths = [
        "images/dev/dev-bar-0000-dev_clean.png",
        "images/eval/eval-scatter-0100-eval_reference.png",
        "images/robustness/robustness-line-0300-native.png",
        "images/robustness/robustness-line-0300-jpeg_quality_40.png",
    ]
    for relative in paths:
        assert (first / relative).read_bytes() == (second / relative).read_bytes()
    assert (first / "inputs/eval.jsonl").read_bytes() == (second / "inputs/eval.jsonl").read_bytes()
    assert (first / "inputs/robustness.jsonl").read_bytes() == (second / "inputs/robustness.jsonl").read_bytes()
    assert json.loads((first / "protocol.json").read_text())["protocol_version"] == "1.3"


def test_dataset_image_path_must_resolve_inside_dataset_root(tmp_path: Path) -> None:
    dataset = tmp_path / "dataset"
    image_dir = dataset / "images"
    image_dir.mkdir(parents=True)
    (image_dir / "chart.png").write_bytes(b"chart")
    outside = tmp_path / "private.png"
    outside.write_bytes(b"private")

    assert resolve_dataset_image(dataset, "images/chart.png") == image_dir / "chart.png"
    with pytest.raises(ValueError, match="escapes dataset root"):
        resolve_dataset_image(dataset, "../private.png")
    (image_dir / "linked.png").symlink_to(outside)
    with pytest.raises(ValueError, match="escapes dataset root"):
        resolve_dataset_image(dataset, "images/linked.png")


def test_scaled_pair_changes_numeric_answers_by_two(dataset_dir: Path) -> None:
    gold = {row["example_id"]: row for row in read_jsonl(dataset_dir / "gold/eval.jsonl")}
    base = gold["eval-bar-0100-eval_reference"]
    scaled = gold["eval-bar-0100-eval_scaled"]
    for task_id, answer in base["answers"].items():
        other = scaled["answers"][task_id]
        if answer["answer_type"] == "numeric":
            assert other["answer"] == 2 * answer["answer"]
        else:
            assert other["answer"] == answer["answer"]


def test_split_checker_rejects_a_shared_seed(tmp_path: Path, dataset_dir: Path) -> None:
    copied = tmp_path / "copied"
    shutil.copytree(dataset_dir, copied)
    eval_path = copied / "inputs/eval.jsonl"
    rows = read_jsonl(eval_path)
    rows[0]["source_seed"] = 0
    eval_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="Source seeds cross splits"):
        validate_split_isolation(copied)


def test_split_checker_rejects_mismatched_input_gold_grouping(tmp_path: Path, dataset_dir: Path) -> None:
    copied = tmp_path / "copied"
    shutil.copytree(dataset_dir, copied)
    gold_path = copied / "gold/eval.jsonl"
    rows = read_jsonl(gold_path)
    rows[0]["style_preset"] = "eval_mono"
    gold_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="Input/gold grouping metadata differs"):
        validate_split_isolation(copied)


@pytest.mark.parametrize("mismatch", ["extra_gold", "missing_gold", "duplicate_question"])
def test_split_checker_rejects_question_answer_id_mismatch(
    tmp_path: Path, dataset_dir: Path, mismatch: str
) -> None:
    copied = tmp_path / "copied"
    shutil.copytree(dataset_dir, copied)
    if mismatch == "duplicate_question":
        input_path = copied / "inputs/eval.jsonl"
        rows = read_jsonl(input_path)
        rows[0]["questions"][-1]["id"] = rows[0]["questions"][0]["id"]
        input_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    else:
        gold_path = copied / "gold/eval.jsonl"
        rows = read_jsonl(gold_path)
        if mismatch == "extra_gold":
            rows[0]["answers"]["unasked_question"] = {
                "answer": "unexpected",
                "answer_type": "category",
                "task_family": "reasoning",
            }
        else:
            rows[0]["answers"].pop(next(iter(rows[0]["answers"])))
        gold_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="Question/answer IDs differ"):
        validate_split_isolation(copied)


@pytest.mark.parametrize(
    ("example_id", "question_id", "invalid_answer"),
    [
        ("eval-bar-0100-eval_mono", "read_value", -1),
        ("eval-bar-0100-eval_scaled", "read_value", 999),
        ("eval-bar-0100-eval_scaled", "find_maximum", "A"),
    ],
)
def test_split_checker_rejects_broken_transformation_answers(
    tmp_path: Path,
    dataset_dir: Path,
    example_id: str,
    question_id: str,
    invalid_answer: int | str,
) -> None:
    copied = tmp_path / "copied"
    shutil.copytree(dataset_dir, copied)
    gold_path = copied / "gold/eval.jsonl"
    rows = read_jsonl(gold_path)
    row = next(item for item in rows if item["example_id"] == example_id)
    row["answers"][question_id]["answer"] = invalid_answer
    gold_path.write_text("".join(json.dumps(item) + "\n" for item in rows))

    with pytest.raises(ValueError, match="invalid transformed answer"):
        validate_split_isolation(copied)


def test_split_checker_rejects_changed_source_data_within_transformation_pair(
    tmp_path: Path, dataset_dir: Path
) -> None:
    copied = tmp_path / "copied"
    shutil.copytree(dataset_dir, copied)
    gold_path = copied / "gold/eval.jsonl"
    rows = read_jsonl(gold_path)
    row = next(item for item in rows if item["example_id"] == "eval-bar-0100-eval_mono")
    row["source_data"]["values"][0] += 1
    gold_path.write_text("".join(json.dumps(item) + "\n" for item in rows))

    with pytest.raises(ValueError, match="inconsistent source data"):
        validate_split_isolation(copied)


def test_split_checker_rejects_changed_chart_data_within_transformation_pair(
    tmp_path: Path, dataset_dir: Path
) -> None:
    copied = tmp_path / "copied"
    shutil.copytree(dataset_dir, copied)
    gold_path = copied / "gold/eval.jsonl"
    rows = read_jsonl(gold_path)
    row = next(item for item in rows if item["example_id"] == "eval-bar-0100-eval_mono")
    row["chart_spec"]["values"][0] += 1
    gold_path.write_text("".join(json.dumps(item) + "\n" for item in rows))

    with pytest.raises(ValueError, match="inconsistent chart data"):
        validate_split_isolation(copied)


def test_split_checker_rejects_duplicate_example_ids(tmp_path: Path, dataset_dir: Path) -> None:
    copied = tmp_path / "copied"
    shutil.copytree(dataset_dir, copied)
    input_path = copied / "inputs/eval.jsonl"
    rows = read_jsonl(input_path)
    rows.append(rows[0])
    input_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="Duplicate example IDs"):
        validate_split_isolation(copied)

