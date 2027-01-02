from __future__ import annotations

import json
from pathlib import Path

import pytest

from chartscope.multichart import (
    COMPARISON_PREREQUISITES,
    PROTOCOL_VERSION,
    QUESTIONS,
    READING_QUESTION_IDS,
    _model_evidence,
    generate_multichart_dataset,
    run_multichart,
    score_multichart,
    validate_multichart_dataset,
    write_multichart_report,
)


@pytest.fixture
def multichart_data(tmp_path: Path) -> Path:
    root = tmp_path / "data"
    manifest = generate_multichart_dataset(root)
    assert manifest["protocol_version"] == PROTOCOL_VERSION
    assert manifest["eval_examples"] == 540
    return root


def test_model_evidence_uses_explicit_flag_and_conservative_legacy_fallback() -> None:
    assert _model_evidence({"backend": "renamed-fixture", "model_evidence": False}) is False
    assert _model_evidence({"backend": "fixture-abstaining", "model_evidence": True}) is True
    assert _model_evidence({"backend": "fixture-abstaining"}) is False
    assert _model_evidence({"backend": "mlx-gemma-4-e4b-it-4bit"}) is True
    assert _model_evidence({"backend": "unknown-backend"}) is False


def test_multichart_generation_is_deterministic_and_keeps_gold_out_of_inputs(
    multichart_data: Path,
) -> None:
    inputs, gold = validate_multichart_dataset(multichart_data)
    assert len(inputs["dev"]) == 60
    assert len(inputs["eval"]) == 540
    assert len({row["source_seed"] for row in inputs["dev"]}) == 10
    assert len({row["source_seed"] for row in inputs["eval"]}) == 30
    assert not (
        {row["source_seed"] for row in inputs["dev"]}
        & {row["source_seed"] for row in inputs["eval"]}
    )
    for row in inputs["eval"]:
        assert "answers" not in row
        assert set(row["chart_families"]) <= {"bar", "line", "scatter"}
        assert set(gold["eval"][0]["answers"]) == {qid for qid, _ in QUESTIONS}
        assert {row["questions"][i]["id"] for i in range(len(QUESTIONS))} == {
            qid for qid, _ in QUESTIONS
        }


def test_multichart_fixture_flow_is_labeled_as_pipeline_only(
    multichart_data: Path, tmp_path: Path
) -> None:
    run_dir = tmp_path / "run"
    metadata = run_multichart(multichart_data, run_dir, backend_name="fixture")
    assert metadata["model_evidence"] is False
    inputs, gold = validate_multichart_dataset(multichart_data)
    first_bar_pair = next(
        row for row in inputs["eval"] if row["chart_families"] == ["bar", "bar"]
    )
    gold_by_id = {row["example_id"]: row for row in gold["eval"]}
    prediction_path = run_dir / "predictions.jsonl"
    predictions = [
        json.loads(line) for line in prediction_path.read_text().splitlines()
    ]
    for prediction in predictions:
        if prediction["example_id"] == first_bar_pair["example_id"]:
            prediction["raw_response"] = json.dumps(
                {
                    "answers": [
                        {
                            "id": qid,
                            "answer": gold_by_id[first_bar_pair["example_id"]]["answers"][qid]["answer"],
                            "abstain": False,
                        }
                        for qid, _ in QUESTIONS
                    ]
                }
            )
            break
    prediction_path.write_text("".join(json.dumps(row) + "\n" for row in predictions))

    result = score_multichart(multichart_data, run_dir)
    assert result["overall"]["examples"] == 540
    assert result["overall"]["answers"] == 3240
    assert result["overall"]["accuracy"] == pytest.approx(1 / 540)
    assert result["overall"]["parse_rate"] == pytest.approx(1 / 540)
    assert result["overall"]["model_evidence"] is False
    assert set(result["by_pair"]) == {
        "bar-bar",
        "bar-line",
        "bar-scatter",
        "line-line",
        "line-scatter",
        "scatter-scatter",
    }
    assert all(values["examples"] == 90 for values in result["by_pair"].values())
    assert all(values["answers"] == 540 for values in result["by_pair"].values())
    assert result["by_pair"]["bar-bar"]["accuracy"] == pytest.approx(1 / 90)
    assert result["by_pair"]["bar-bar"]["parse_rate"] == pytest.approx(1 / 90)
    assert all(
        values["accuracy"] == 0
        for pair, values in result["by_pair"].items()
        if pair != "bar-bar"
    )
    assert all(
        set(values["by_question"]) == {qid for qid, _ in QUESTIONS}
        for values in result["by_pair"].values()
    )
    report = write_multichart_report(result, tmp_path / "report")
    report_text = report.read_text()
    assert "Pipeline fixture only; not model evidence." in report_text
    assert "## Chart-family pairs" in report_text
    assert "## Stage summary" in report_text
    assert "## Comparison accuracy by reported-statistic correctness" in report_text
    assert "| bar-scatter | 90 | 540 | 0.000 | 0.000 |" in report_text


def test_multichart_separates_reported_statistics_from_comparison_accuracy(
    multichart_data: Path, tmp_path: Path
) -> None:
    run_dir = tmp_path / "run"
    run_multichart(multichart_data, run_dir, backend_name="fixture")
    inputs, gold = validate_multichart_dataset(multichart_data)
    example = inputs["eval"][0]
    gold_by_id = {row["example_id"]: row for row in gold["eval"]}
    answers = gold_by_id[example["example_id"]]["answers"]
    predictions_path = run_dir / "predictions.jsonl"
    predictions = [json.loads(line) for line in predictions_path.read_text().splitlines()]
    predictions[0]["raw_response"] = json.dumps({
        "answers": [
            {
                "id": qid,
                "answer": (
                    f"{answers[qid]['answer']:.3f}"
                    if qid in READING_QUESTION_IDS
                    else ("B" if answers[qid]["answer"] == "A" else "A")
                ),
                "abstain": False,
            }
            for qid, _ in QUESTIONS
        ]
    })
    predictions_path.write_text("".join(json.dumps(row) + "\n" for row in predictions))

    result = score_multichart(multichart_data, run_dir)
    assert result["by_stage"]["reported_chart_statistics"]["accuracy"] == pytest.approx(1 / 540)
    assert result["by_stage"]["chart_comparisons"]["accuracy"] == 0
    for qid in COMPARISON_PREREQUISITES:
        diagnostic = result["comparison_diagnostics"][qid]
        assert diagnostic["statistics_correct_examples"] == 1
        assert diagnostic["decision_accuracy_when_statistics_correct"] == 0
        assert diagnostic["statistics_incorrect_examples"] == 539
        assert diagnostic["decision_accuracy_when_statistics_incorrect"] == 0


def test_multichart_rejects_gold_tampering(multichart_data: Path) -> None:
    path = multichart_data / "gold" / "eval.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines()]
    old_answer = records[0]["answers"]["higher_mean"]["answer"]
    records[0]["answers"]["higher_mean"]["answer"] = "A" if old_answer == "B" else "B"
    path.write_text("".join(json.dumps(row) + "\n" for row in records))
    with pytest.raises(ValueError, match="answers or statistics do not match"):
        validate_multichart_dataset(multichart_data)


def test_multichart_rejects_image_tampering(multichart_data: Path) -> None:
    inputs, _ = validate_multichart_dataset(multichart_data)
    image = multichart_data / inputs["eval"][0]["image"]
    image.write_bytes(image.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="image hash"):
        validate_multichart_dataset(multichart_data)


def test_multichart_rejects_gold_style_mismatch(multichart_data: Path) -> None:
    path = multichart_data / "gold" / "eval.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines()]
    records[0]["chart_specs"][0]["style_family"] = "eval_pastel"
    path.write_text("".join(json.dumps(row) + "\n" for row in records))
    with pytest.raises(ValueError, match="source data"):
        validate_multichart_dataset(multichart_data)


def test_multichart_rejects_question_text_change(multichart_data: Path) -> None:
    path = multichart_data / "inputs" / "eval.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines()]
    records[0]["questions"][0]["text"] = "Compare the charts."
    path.write_text("".join(json.dumps(row) + "\n" for row in records))
    with pytest.raises(ValueError, match="question text"):
        validate_multichart_dataset(multichart_data)


def test_multichart_rejects_path_traversal(multichart_data: Path) -> None:
    path = multichart_data / "inputs" / "eval.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines()]
    records[0]["image"] = "../../outside.png"
    path.write_text("".join(json.dumps(row) + "\n" for row in records))
    with pytest.raises(ValueError, match="escapes dataset root"):
        validate_multichart_dataset(multichart_data)


def test_multichart_score_rejects_run_for_another_protocol(
    multichart_data: Path, tmp_path: Path
) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "run.json").write_text(
        json.dumps({"benchmark": "wrong", "split": "eval"})
    )
    (run_dir / "predictions.jsonl").write_text("")
    with pytest.raises(ValueError, match="does not match"):
        score_multichart(multichart_data, run_dir)


def test_multichart_score_rejects_dataset_changed_after_run(
    multichart_data: Path, tmp_path: Path
) -> None:
    run_dir = tmp_path / "run"
    run_multichart(multichart_data, run_dir, backend_name="fixture")
    path = multichart_data / "inputs" / "eval.jsonl"
    path.write_text(
        path.read_text().replace(
            '"style_preset":"eval_reference"', '"style_preset":"eval_rotated"', 1
        )
    )
    with pytest.raises(ValueError, match="dataset hash"):
        score_multichart(multichart_data, run_dir)


def test_multichart_score_rejects_a_partial_run_even_when_metadata_matches(
    multichart_data: Path, tmp_path: Path
) -> None:
    run_dir = tmp_path / "run"
    run_multichart(multichart_data, run_dir, backend_name="fixture")
    metadata_path = run_dir / "run.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["evaluated_example_ids"].pop()
    metadata_path.write_text(json.dumps(metadata))
    predictions_path = run_dir / "predictions.jsonl"
    predictions = predictions_path.read_text().splitlines()
    predictions_path.write_text("\n".join(predictions[:-1]) + "\n")

    with pytest.raises(ValueError, match="cover every example"):
        score_multichart(multichart_data, run_dir)
