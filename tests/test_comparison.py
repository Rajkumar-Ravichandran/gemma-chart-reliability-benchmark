from __future__ import annotations

import json
import shutil
from copy import deepcopy
from pathlib import Path

import pytest

from chartscope.comparison import (
    _paired_accuracy,
    compare_runs,
    comparison_html,
    write_comparison,
)
from chartscope.dataset import dataset_input_sha256, read_jsonl
from chartscope.inference import run_inference


def test_input_hash_tracks_model_inputs_but_not_gold(
    tmp_path: Path, dataset_dir: Path
) -> None:
    copied = tmp_path / "data"
    shutil.copytree(dataset_dir, copied)
    initial = dataset_input_sha256(copied, "dev")
    gold = copied / "gold/dev.jsonl"
    gold.write_text(gold.read_text() + "\n")
    assert dataset_input_sha256(copied, "dev") == initial
    inputs = copied / "inputs/dev.jsonl"
    rows = read_jsonl(inputs)
    rows[0]["questions"][0]["text"] += " (revised wording)"
    inputs.write_text("".join(json.dumps(row) + "\n" for row in rows))
    assert dataset_input_sha256(copied, "dev") != initial


def test_paired_outcomes_separate_regressions_from_fixes() -> None:
    rows = []
    for seed, correct_a, correct_b in (
        (1, True, True),
        (1, True, False),
        (2, False, True),
        (2, False, False),
    ):
        rows.append(
            (
                {"chart_family": "bar", "source_seed": seed, "correct": correct_a},
                {"chart_family": "bar", "source_seed": seed, "correct": correct_b},
            )
        )
    result = _paired_accuracy(rows, draws=20, seed=11)
    assert result["both_correct"] == 1
    assert result["run_a_only_correct"] == 1
    assert result["run_b_only_correct"] == 1
    assert result["both_incorrect"] == 1
    assert result["difference_b_minus_a"] == 0


def test_compare_identical_runs_and_write_report(
    tmp_path: Path, dataset_dir: Path
) -> None:
    run_a, run_b = tmp_path / "run-a", tmp_path / "run-b"
    run_inference(dataset_dir, run_a, split="dev", backend_name="fixture")
    shutil.copytree(run_a, run_b)
    result = compare_runs(dataset_dir, run_a, run_b, draws=100, seed=17)
    assert result["primary"]["paired_questions"] == 96
    assert result["primary"]["difference_b_minus_a"] == 0
    assert result["primary"]["difference_ci_95"] == [0, 0]
    assert result["primary"]["independent_clusters"] == 12
    assert result["primary"]["run_a_only_correct"] == 0
    assert result["primary"]["run_b_only_correct"] == 0
    assert result["primary"]["difference_b_minus_a"] == pytest.approx(
        (
            result["primary"]["run_b_only_correct"]
            - result["primary"]["run_a_only_correct"]
        )
        / result["primary"]["paired_questions"]
    )
    assert (
        result["primary"]["both_correct"]
        + result["primary"]["run_a_only_correct"]
        + result["primary"]["run_b_only_correct"]
        + result["primary"]["both_incorrect"]
        == result["primary"]["paired_questions"]
    )
    report = write_comparison(result, tmp_path / "comparison")
    assert report.is_file()
    assert (
        json.loads((report.parent / "comparison.json").read_text())["schema_version"]
        == "chartscope-paired-run-comparison-v2"
    )
    assert "Paired 95% cluster-bootstrap interval" in report.read_text()
    html_report = report.parent / "report.html"
    assert html_report.is_file()
    html = html_report.read_text()
    assert 'role="img"' in html
    assert "Paired accuracy change by group" in html
    assert "Paired outcomes" in html
    assert "A only correct" in html and "B only correct" in html
    assert "This page makes no network requests" in html
    assert "<script" not in html
    assert "repeat(2, minmax(0, 1fr))" in html


def test_comparison_html_escapes_run_names_and_slice_labels(
    tmp_path: Path, dataset_dir: Path
) -> None:
    run_a, run_b = tmp_path / "run-a", tmp_path / "run-b"
    run_inference(dataset_dir, run_a, split="dev", backend_name="fixture")
    shutil.copytree(run_a, run_b)
    result = compare_runs(dataset_dir, run_a, run_b, draws=20, seed=3)
    result["run_a"]["model_id"] = '<img src=x onerror="alert(1)">'
    result["slices"]["style_preset"]["<unsafe>"] = deepcopy(
        next(iter(result["slices"]["style_preset"].values()))
    )
    document = comparison_html(result)
    assert '<img src=x onerror="alert(1)">' not in document
    assert "&lt;img src=x onerror=&quot;alert(1)&quot;&gt;" in document
    assert "&lt;unsafe&gt;" in document
    assert "<script" not in document


@pytest.mark.parametrize("field", ["split", "control", "dataset_input_sha256"])
def test_compare_rejects_mismatched_run_metadata(
    tmp_path: Path, dataset_dir: Path, field: str
) -> None:
    run_a, run_b = tmp_path / "run-a", tmp_path / "run-b"
    run_inference(dataset_dir, run_a, split="dev", backend_name="fixture")
    shutil.copytree(run_a, run_b)
    path = run_b / "run.json"
    metadata = json.loads(path.read_text())
    if field == "split":
        metadata[field] = "eval"
    elif field == "control":
        metadata[field] = "question_only"
    else:
        metadata[field] = "0" * 64
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="same|hash"):
        compare_runs(dataset_dir, run_a, run_b, draws=10)


def test_compare_rejects_different_question_rows(
    tmp_path: Path, dataset_dir: Path
) -> None:
    run_a, run_b = tmp_path / "run-a", tmp_path / "run-b"
    run_inference(dataset_dir, run_a, split="dev", backend_name="fixture")
    shutil.copytree(run_a, run_b)
    prediction_path = run_b / "predictions.jsonl"
    rows = prediction_path.read_text().splitlines()
    prediction_path.write_text("\n".join(rows[:-1]) + "\n")
    with pytest.raises(ValueError, match="exactly one response"):
        compare_runs(dataset_dir, run_a, run_b, draws=10)


def test_comparison_output_rejects_symlink_target(
    tmp_path: Path, dataset_dir: Path
) -> None:
    run_a, run_b = tmp_path / "run-a", tmp_path / "run-b"
    run_inference(dataset_dir, run_a, split="dev", backend_name="fixture")
    shutil.copytree(run_a, run_b)
    result = compare_runs(dataset_dir, run_a, run_b, draws=10)
    out = tmp_path / "comparison"
    out.mkdir()
    external = tmp_path / "external"
    external.write_text("keep")
    (out / "report.md").symlink_to(external)
    with pytest.raises(ValueError, match="regular file"):
        write_comparison(result, out)
    assert external.read_text() == "keep"


def test_comparison_output_preflights_html_symlink_before_writing(
    tmp_path: Path, dataset_dir: Path
) -> None:
    run_a, run_b = tmp_path / "run-a", tmp_path / "run-b"
    run_inference(dataset_dir, run_a, split="dev", backend_name="fixture")
    shutil.copytree(run_a, run_b)
    result = compare_runs(dataset_dir, run_a, run_b, draws=10)
    out = tmp_path / "comparison"
    out.mkdir()
    external = tmp_path / "external"
    external.write_text("keep")
    (out / "report.html").symlink_to(external)
    with pytest.raises(ValueError, match="regular file"):
        write_comparison(result, out)
    assert external.read_text() == "keep"
    assert not (out / "comparison.json").exists()
    assert not (out / "report.md").exists()
