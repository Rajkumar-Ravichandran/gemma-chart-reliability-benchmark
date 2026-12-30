import json
import shutil
from pathlib import Path

import pytest

from chartscope.dataset import read_jsonl
from chartscope.inference import run_inference, run_oracle
from chartscope.scoring import (
    _answer_map,
    _answerability_group_bootstrap,
    _cluster_bootstrap,
    _confidence_calibration,
    _confidence_cluster_bootstrap,
    _direction_alias,
    _extract_object,
    _is_correct,
    _risk_coverage,
    _summary,
    score_run,
)


def test_numeric_tolerance_and_categorical_exactness() -> None:
    assert _is_correct(10.08, {"answer": 10.0, "answer_type": "numeric"})[0]
    assert not _is_correct(10.2, {"answer": 10.0, "answer_type": "numeric"})[0]
    assert _is_correct("1,234.5", {"answer": 1234.5, "answer_type": "numeric"})[0]
    assert _is_correct("12,345", {"answer": 12345, "answer_type": "numeric"})[0]
    assert _is_correct("1,2", {"answer": 12, "answer_type": "numeric"}) == (False, None)
    assert _is_correct("12,34", {"answer": 1234, "answer_type": "numeric"}) == (False, None)
    assert _is_correct("Increasing.", {"answer": "increasing", "answer_type": "category"})[0]
    assert not _is_correct("decreasing", {"answer": "increasing", "answer_type": "category"})[0]


def test_pdf_bootstrap_rejects_mixed_document_clusters() -> None:
    rows = [
        {
            "chart_family": "bar",
            "source_seed": 1,
            "source_document_sha256": "a" * 64,
            "correct": True,
            "style_preset": "pdf_native_144dpi",
        },
        {
            "chart_family": "line",
            "source_seed": 2,
            "correct": True,
            "style_preset": "eval_reference",
        },
    ]
    with pytest.raises(ValueError, match="cannot mix PDF and non-PDF"):
        _cluster_bootstrap(rows, draws=5)
    with pytest.raises(ValueError, match="cannot mix PDF and non-PDF"):
        _confidence_cluster_bootstrap(rows, draws=5)


def test_scatter_direction_alias_is_secondary_and_does_not_change_strict_score() -> None:
    gold = {"answer": "decreasing", "answer_type": "category"}
    assert _direction_alias("negative") == _direction_alias(gold["answer"])
    assert _direction_alias("positive") == "increasing"
    assert _direction_alias(None) is None
    assert not _is_correct("negative", gold)[0]


def test_scatter_direction_sensitivity_reports_secondary_rescues() -> None:
    summary = _summary([
        {"example_id": "a", "question_id": "identify_trend", "chart_family": "scatter",
         "source_seed": 1, "style_preset": "plain", "parse_ok": True, "abstain": False,
         "answer_type": "category", "correct": False, "scatter_direction_alias_correct": True,
         "absolute_error": None, "confidence": 1.0, "latency_seconds": None, "inference_error": None},
        {"example_id": "b", "question_id": "identify_trend", "chart_family": "scatter",
         "source_seed": 2, "style_preset": "plain", "parse_ok": False, "abstain": False,
         "answer_type": "category", "correct": False, "scatter_direction_alias_correct": False,
         "absolute_error": None, "confidence": None, "latency_seconds": None, "inference_error": None},
    ])
    assert summary["accuracy_all"] == 0.0
    assert summary["scatter_direction_sensitivity"] == {
        "n": 2, "strict_accuracy": 0.0, "alias_aware_accuracy": 0.5, "synonym_rescues": 1,
    }


def test_numeric_summary_reports_absolute_and_directional_error() -> None:
    summary = _summary([
        {"example_id": "a", "question_id": "q", "chart_family": "bar", "source_seed": 1,
         "style_preset": "plain", "parse_ok": True, "abstain": False, "answer_type": "numeric",
         "correct": False, "absolute_error": 2.0, "prediction": 8.0, "gold": 10.0,
         "confidence": 0.5, "latency_seconds": None, "inference_error": None},
        {"example_id": "b", "question_id": "q", "chart_family": "bar", "source_seed": 2,
         "style_preset": "plain", "parse_ok": True, "abstain": False, "answer_type": "numeric",
         "correct": False, "absolute_error": 5.0, "prediction": 15.0, "gold": 10.0,
         "confidence": 0.5, "latency_seconds": None, "inference_error": None},
    ])

    assert summary["numeric_n"] == 2
    assert summary["numeric_mae"] == pytest.approx(3.5)
    assert summary["numeric_rmse"] == pytest.approx((14.5) ** 0.5)
    assert summary["numeric_bias"] == pytest.approx(1.5)


def test_confidence_calibration_reports_equal_width_bins_and_weighted_error() -> None:
    rows = [
        {"confidence": 0.2, "correct": True},
        {"confidence": 0.3, "correct": False},
        {"confidence": 1.0, "correct": True},
    ]
    result = _confidence_calibration(rows, bins=2)
    assert result["n"] == 3
    assert result["expected_calibration_error"] == pytest.approx(1 / 6)
    assert result["bins"] == [
        {"lower_bound": 0.0, "upper_bound": 0.5, "n": 2, "mean_confidence": 0.25, "accuracy": 0.5},
        {"lower_bound": 0.5, "upper_bound": 1.0, "n": 1, "mean_confidence": 1.0, "accuracy": 1.0},
    ]


def test_confidence_calibration_is_unavailable_without_valid_confidence() -> None:
    assert _confidence_calibration([])["expected_calibration_error"] is None
    with pytest.raises(ValueError, match="bin count must be positive"):
        _confidence_calibration([], bins=0)


def test_risk_coverage_ranks_answers_by_confidence_and_keeps_ties_together() -> None:
    result = _risk_coverage([
        {"confidence": 0.9, "correct": True},
        {"confidence": 0.9, "correct": False},
        {"confidence": 0.2, "correct": True},
        {"confidence": 0.1, "correct": False},
    ])

    assert result["n"] == 4
    assert result["base_risk"] == 0.5
    assert result["area_under_risk_coverage"] == pytest.approx(11 / 24)
    assert result["points"] == [
        {"coverage": 0.0, "risk": 0.0, "minimum_confidence": None},
        {"coverage": 0.5, "risk": 0.5, "minimum_confidence": 0.9},
        {"coverage": 0.75, "risk": pytest.approx(1 / 3), "minimum_confidence": 0.2},
        {"coverage": 1.0, "risk": 0.5, "minimum_confidence": 0.1},
    ]


def test_risk_coverage_is_unavailable_without_confident_attempts() -> None:
    result = _risk_coverage([])
    assert result["n"] == 0
    assert result["base_risk"] is None
    assert result["area_under_risk_coverage"] is None
    assert result["points"] == []


def test_confidence_bootstrap_is_deterministic_and_resamples_source_clusters() -> None:
    rows = [
        {"chart_family": family, "source_seed": seed, "confidence": confidence,
         "correct": correct, "question_id": question}
        for family, seed, confidence, correct, question in (
            ("bar", 1, 0.9, True, "a"), ("bar", 1, 0.2, False, "b"),
            ("bar", 2, 0.7, False, "a"), ("bar", 2, 0.4, True, "b"),
            ("line", 3, 0.8, True, "a"), ("line", 3, 0.1, False, "b"),
            ("line", 4, 0.6, False, "a"), ("line", 4, 0.3, True, "b"),
        )
    ]

    first = _confidence_cluster_bootstrap(rows, draws=200, seed=29)
    second = _confidence_cluster_bootstrap(rows, draws=200, seed=29)

    assert first == second
    assert first["clusters"] == 4
    assert set(first["intervals_95"]) == {"brier_score", "expected_calibration_error", "risk_coverage_area"}
    assert all(0 <= low <= high <= 1 for low, high in first["intervals_95"].values())
    assert _confidence_cluster_bootstrap(rows[:2], draws=20)["intervals_95"] is None


def test_confidence_bootstrap_excludes_abstentions_with_zero_confidence() -> None:
    rows = [
        {
            "chart_family": family,
            "source_seed": seed,
            "source_document_sha256": document_hash,
            "confidence": 0.0,
            "correct": False,
            "abstain": True,
        }
        for family, seed, document_hash in (
            ("bar", 1, "a" * 64),
            ("bar", 2, "b" * 64),
            ("line", 1, "c" * 64),
            ("line", 2, "d" * 64),
        )
    ]

    result = _confidence_cluster_bootstrap(rows, draws=20, seed=7)

    assert result["clusters"] == 0
    assert result["intervals_95"] is None
    assert "valid confidence" in result["reason"]


def test_primary_evaluation_confidence_metric_recomputes_from_saved_scores() -> None:
    path = Path("artifacts/model-eval-report/scored_examples.jsonl")
    if not path.exists():
        pytest.skip("primary evaluation artifact is not present in this checkout")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    attempted = [row for row in rows if not row["abstain"] and row["confidence"] is not None]

    result = _risk_coverage(attempted)

    assert result["n"] == 1431
    assert result["base_risk"] == pytest.approx(0.6687631027253669)
    assert result["area_under_risk_coverage"] == pytest.approx(0.6660233383579025)


def test_unrepresentably_large_integer_answer_is_incorrect_without_crashing() -> None:
    assert _is_correct(10**400, {"answer": 10.0, "answer_type": "numeric"}) == (False, None)


def test_invalid_and_partial_json_are_detected() -> None:
    assert _answer_map("not json") is None
    parsed = _answer_map('prefix {"answers":[{"id":"x","answer":1}]} suffix')
    assert parsed is not None and parsed["x"]["answer"] == 1
    assert _answer_map('{"answers":"wrong shape"}') is None


def test_extract_object_accepts_string_subclasses() -> None:
    class ResponseText(str):
        pass

    assert _extract_object(ResponseText('{"answers": []}')) == {"answers": []}


def test_answerability_scores_abstention_and_unsupported_answers(dataset_dir: Path, tmp_path: Path) -> None:
    run_dir = tmp_path / "answerability-run"
    metadata = run_inference(dataset_dir, run_dir, split="answerability", backend_name="fixture")
    assert metadata["example_count"] == 90
    scored = score_run(dataset_dir, run_dir)
    metrics = scored["overall"]["answerability"]
    bootstrap = metrics.pop("paired_group_bootstrap")
    by_question = metrics.pop("by_question")
    assert metrics == {
        "answerable_n": 180,
        "answerable_accuracy": 0.0,
        "unanswerable_n": 90,
        "correct_abstention_rate": 1.0,
        "unsupported_answer_rate": 0.0,
        "parse_failure_rate": 0.0,
        "complete_group_n": 30,
        "complete_group_success_n": 0,
        "complete_group_success_rate": 0.0,
    }
    assert bootstrap["groups"] == 30
    assert set(by_question) == {"read_target_value", "find_maximum", "calculate_range"}
    assert all(value["answerable_n"] == 60 and value["unanswerable_n"] == 30 for value in by_question.values())
    assert bootstrap["intervals_95"]["answerable_accuracy"] == [0.0, 0.0]
    assert bootstrap["intervals_95"]["correct_abstention_rate"] == [1.0, 1.0]
    assert bootstrap["intervals_95"]["unsupported_answer_rate"] == [0.0, 0.0]
    rows = jsonl(run_dir / "predictions.jsonl")
    row = next(item for item in rows if item["example_id"].endswith("target_missing"))
    row["raw_response"] = json.dumps({"answers": [
        {"id": "read_target_value", "answer": 42, "abstain": False, "confidence": 0.5},
        {"id": "find_maximum", "answer": "A", "abstain": False, "confidence": 0.5},
        {"id": "calculate_range", "answer": 42, "abstain": False, "confidence": 0.5},
    ]})
    (run_dir / "predictions.jsonl").write_text("".join(json.dumps(item) + "\n" for item in rows))
    rescored = score_run(dataset_dir, run_dir)
    assert rescored["overall"]["answerability"]["unsupported_answer_rate"] == pytest.approx(3 / 90)
    assert rescored["overall"]["answerability"]["correct_abstention_rate"] == pytest.approx(87 / 90)


def test_answerability_bootstrap_is_deterministic_and_keeps_paired_conditions() -> None:
    groups = []
    for group_id, success in (("a", True), ("b", False)):
        groups.append([
            {
                "pair_group_id": group_id,
                "answerability": "unanswerable" if condition == "target_missing" else "answerable",
                "answerability_condition": condition,
                "correct": success,
                "parse_ok": True,
                "abstain": condition == "target_missing" and success,
            }
            for condition in ("intact", "target_missing", "irrelevant_missing")
        ])

    first = _answerability_group_bootstrap(groups, draws=200, seed=17)
    second = _answerability_group_bootstrap(groups, draws=200, seed=17)

    assert first == second
    assert first["groups"] == 2
    assert set(first["intervals_95"]) == {
        "answerable_accuracy",
        "correct_abstention_rate",
        "unsupported_answer_rate",
        "parse_failure_rate",
        "complete_group_success_rate",
    }
    assert all(0 <= bounds[0] <= bounds[1] <= 1 for bounds in first["intervals_95"].values())
    assert _answerability_group_bootstrap(groups[:1])["intervals_95"] is None


def test_answerability_complete_group_requires_all_three_conditions(
    dataset_dir: Path, tmp_path: Path
) -> None:
    run_dir = tmp_path / "answerability-complete-group"
    run_inference(dataset_dir, run_dir, split="answerability", backend_name="fixture")
    gold = {row["example_id"]: row for row in read_jsonl(dataset_dir / "gold/answerability.jsonl")}
    records = jsonl(run_dir / "predictions.jsonl")
    for record in records:
        if not record["example_id"].startswith("answerability-bar-0200-"):
            continue
        label = gold[record["example_id"]]
        answers = label["answers"]
        record["raw_response"] = json.dumps({"answers": [
            {"id": qid, "answer": item["answer"], "abstain": item.get("requires_abstention", False), "confidence": 0.9}
            for qid, item in answers.items()
        ]})
    (run_dir / "predictions.jsonl").write_text(
        "".join(json.dumps(record) + "\n" for record in records)
    )
    result = score_run(dataset_dir, run_dir)
    metrics = result["overall"]["answerability"]
    assert metrics["complete_group_n"] == 30
    assert metrics["complete_group_success_n"] == 1
    assert metrics["complete_group_success_rate"] == pytest.approx(1 / 30)


def test_offline_fixture_runs_controls_and_scores_abstentions(dataset_dir: Path, tmp_path: Path) -> None:
    run_dir = tmp_path / "fixture-run"
    metadata = run_inference(dataset_dir, run_dir, split="eval", backend_name="fixture")
    assert metadata["fixture_backend_is_not_model_evidence"] is True
    scored = score_run(dataset_dir, run_dir)
    assert scored["overall"]["n"] == 360 * 4
    assert scored["overall"]["coverage"] == 0.0
    assert scored["overall"]["accuracy_all"] == 0.0
    assert scored["overall"]["accuracy_attempted"] is None

    wrong_dir = tmp_path / "wrong-image-run"
    run_inference(dataset_dir, wrong_dir, split="eval", backend_name="fixture", control="wrong_image")
    inputs = read_jsonl(dataset_dir / "inputs/eval.jsonl")
    wrong = {row["example_id"]: row for row in jsonl(wrong_dir / "predictions.jsonl")}
    for row in inputs:
        assert wrong[row["example_id"]]["presented_image"] != row["image"]


def test_source_data_oracle_is_explicit_upper_bound(dataset_dir: Path, tmp_path: Path) -> None:
    run_dir = tmp_path / "oracle"
    metadata = run_oracle(dataset_dir, run_dir)
    assert metadata["backend"] == "source-data-oracle-upper-bound"
    assert "not comparable" in metadata["warning"]
    scored = score_run(dataset_dir, run_dir)
    assert scored["overall"]["accuracy_all"] == 1.0


@pytest.mark.parametrize("runner", [run_inference, run_oracle])
def test_run_writers_refuse_symlinked_output_directory(
    runner, dataset_dir: Path, tmp_path: Path
) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    sentinel = outside / "keep.txt"
    sentinel.write_text("keep")
    output = tmp_path / "run-link"
    output.symlink_to(outside, target_is_directory=True)

    with pytest.raises(ValueError, match="run output path must be a real directory"):
        runner(dataset_dir, output)

    assert sentinel.read_text() == "keep"
    assert sorted(path.name for path in outside.iterdir()) == ["keep.txt"]


@pytest.mark.parametrize("runner", [run_inference, run_oracle])
@pytest.mark.parametrize("name", ["predictions.jsonl", "run.json"])
def test_run_writers_refuse_symlinked_output_files(
    runner, name: str, dataset_dir: Path, tmp_path: Path
) -> None:
    output = tmp_path / "run"
    output.mkdir()
    target = tmp_path / "keep.txt"
    target.write_text("keep")
    (output / name).symlink_to(target)

    with pytest.raises(ValueError, match=f"run output file must not be a symlink: {name}"):
        runner(dataset_dir, output)

    assert target.read_text() == "keep"
    assert (output / name).is_symlink()


def test_scoring_reports_missing_latency_as_unavailable(dataset_dir: Path, tmp_path: Path) -> None:
    run_dir = tmp_path / "missing-latency"
    run_inference(dataset_dir, run_dir, split="eval", backend_name="fixture")
    records = jsonl(run_dir / "predictions.jsonl")
    for record in records:
        record.pop("latency_seconds")
    (run_dir / "predictions.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in records)
    )

    scored = score_run(dataset_dir, run_dir)

    assert scored["overall"]["mean_latency_seconds"] is None


@pytest.mark.parametrize("latency", [-0.01, float("nan"), float("inf"), -float("inf"), True, "0.2"])
def test_scoring_excludes_invalid_latency_from_summary(
    dataset_dir: Path, tmp_path: Path, latency: object
) -> None:
    run_dir = tmp_path / "invalid-latency"
    run_inference(dataset_dir, run_dir, split="eval", backend_name="fixture")
    records = jsonl(run_dir / "predictions.jsonl")
    invalid_id = records[0]["example_id"]
    valid_id = records[1]["example_id"]
    records[0]["latency_seconds"] = latency
    records[1]["latency_seconds"] = 0.4
    (run_dir / "predictions.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in records)
    )

    scored = score_run(dataset_dir, run_dir)

    row_by_id = {row["example_id"]: row for row in scored["rows"]}
    assert row_by_id[invalid_id]["latency_seconds"] is None
    assert row_by_id[valid_id]["latency_seconds"] == pytest.approx(0.4)
    chart_latencies = {
        row["example_id"]: row["latency_seconds"] for row in scored["rows"]
    }
    expected = sum(value for value in chart_latencies.values() if value is not None) / sum(
        value is not None for value in chart_latencies.values()
    )
    assert scored["overall"]["mean_latency_seconds"] == pytest.approx(expected)


def test_scoring_rejects_input_gold_grouping_mismatch(dataset_dir: Path, tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_inference(dataset_dir, run_dir, split="eval", backend_name="fixture")
    copied = tmp_path / "corrupt-data"
    shutil.copytree(dataset_dir, copied)
    gold_path = copied / "gold/eval.jsonl"
    gold_rows = jsonl(gold_path)
    gold_rows[0]["style_preset"] = "eval_mono"
    gold_path.write_text("".join(json.dumps(row) + "\n" for row in gold_rows))
    with pytest.raises(ValueError, match="Input/gold grouping metadata differs"):
        score_run(copied, run_dir)


def test_balanced_per_cell_smoke_can_be_scored(dataset_dir: Path, tmp_path: Path) -> None:
    run_dir = tmp_path / "balanced"
    metadata = run_inference(dataset_dir, run_dir, split="eval", backend_name="fixture", per_cell=1)
    assert metadata["example_count"] == 3 * 6
    scored = score_run(dataset_dir, run_dir)
    assert scored["overall"]["n"] == 3 * 6 * 4
    assert scored["overall"]["accuracy_all_cluster_bootstrap"]["accuracy_all_95_ci"] is None


def test_scoring_treats_missing_confidence_as_invalid(dataset_dir: Path, tmp_path: Path) -> None:
    run_dir = tmp_path / "malformed"
    run_inference(dataset_dir, run_dir, split="eval", backend_name="fixture")
    first = read_jsonl(dataset_dir / "inputs/eval.jsonl")[0]
    response = {"answers": [{"id": q["id"], "answer": "x", "abstain": False} for q in first["questions"]]}
    records = jsonl(run_dir / "predictions.jsonl")
    records[0]["raw_response"] = json.dumps(response)
    (run_dir / "predictions.jsonl").write_text("".join(json.dumps(row) + "\n" for row in records))
    result = score_run(dataset_dir, run_dir)
    own = [row for row in result["rows"] if row["example_id"] == first["example_id"]]
    assert all(not row["parse_ok"] for row in own)


@pytest.mark.parametrize("invalid_response", ["not json", {}, [], None, 7])
def test_scoring_preserves_invalid_raw_response_and_marks_parse_failure(
    dataset_dir: Path, tmp_path: Path, invalid_response: object
) -> None:
    run_dir = tmp_path / "non-string-response"
    run_inference(dataset_dir, run_dir, split="eval", backend_name="fixture")
    records = jsonl(run_dir / "predictions.jsonl")
    example_id = records[0]["example_id"]
    records[0]["raw_response"] = invalid_response
    (run_dir / "predictions.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in records)
    )

    result = score_run(dataset_dir, run_dir)

    affected = [row for row in result["rows"] if row["example_id"] == example_id]
    assert affected
    assert all(not row["parse_ok"] for row in affected)
    assert all(row["raw_response"] == invalid_response for row in affected)


@pytest.mark.parametrize("invalid_confidence", [1.01, -0.01, 10**400])
def test_scoring_treats_invalid_confidence_as_invalid(
    dataset_dir: Path, tmp_path: Path, invalid_confidence: float
) -> None:
    run_dir = tmp_path / "invalid-confidence"
    run_inference(dataset_dir, run_dir, split="eval", backend_name="fixture")
    first = read_jsonl(dataset_dir / "inputs/eval.jsonl")[0]
    first_gold = next(
        row for row in read_jsonl(dataset_dir / "gold/eval.jsonl")
        if row["example_id"] == first["example_id"]
    )
    response = {
        "answers": [
            {
                "id": question["id"],
                "answer": first_gold["answers"][question["id"]]["answer"] if index == 0 else "x",
                "abstain": False,
                "confidence": invalid_confidence if index == 0 else 0.5,
            }
            for index, question in enumerate(first["questions"])
        ]
    }
    records = jsonl(run_dir / "predictions.jsonl")
    records[0]["raw_response"] = json.dumps(response)
    (run_dir / "predictions.jsonl").write_text("".join(json.dumps(row) + "\n" for row in records))

    result = score_run(dataset_dir, run_dir)
    own = [row for row in result["rows"] if row["example_id"] == first["example_id"]]
    invalid = next(row for row in own if row["question_id"] == first["questions"][0]["id"])
    assert not invalid["parse_ok"]
    assert invalid["confidence"] is None
    assert invalid["correct"] is False
    assert result["overall"]["parse_rate"] == (len(result["rows"]) - 1) / len(result["rows"])
    assert result["overall"]["coverage"] == (len(own) - 1) / len(result["rows"])
    assert result["overall"]["accuracy_all"] == 0.0


def test_paired_consistency_excludes_invalid_responses(dataset_dir: Path, tmp_path: Path) -> None:
    run_dir = tmp_path / "invalid-pair"
    run_oracle(dataset_dir, run_dir)
    baseline = score_run(dataset_dir, run_dir)
    records = jsonl(run_dir / "predictions.jsonl")
    reference = next(row for row in records if row["example_id"] == "eval-bar-0100-eval_reference")
    response = json.loads(reference["raw_response"])
    trend = next(answer for answer in response["answers"] if answer["id"] == "identify_trend")
    trend["confidence"] = 1.5
    reference["raw_response"] = json.dumps(response)
    (run_dir / "predictions.jsonl").write_text("".join(json.dumps(row) + "\n" for row in records))

    result = score_run(dataset_dir, run_dir)

    invalid = next(
        row for row in result["rows"]
        if row["example_id"] == reference["example_id"] and row["question_id"] == "identify_trend"
    )
    assert not invalid["parse_ok"]
    assert result["overall"]["paired_consistency"]["answer_preserving_pairs_n"] == (
        baseline["overall"]["paired_consistency"]["answer_preserving_pairs_n"] - 4
    )


def jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

