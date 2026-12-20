from __future__ import annotations

import json
from pathlib import Path

import pytest

from chartscope.cli import main
from chartscope.temporal import (
    generate_temporal_dataset,
    run_temporal,
    score_temporal,
    temporal_dataset_sha256,
    validate_temporal_dataset,
    write_temporal_report,
)


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _write_prediction_run(data: Path, run: Path, values_by_clip: dict[str, list[float]]) -> None:
    inputs, _gold = validate_temporal_dataset(data)
    run.mkdir(parents=True)
    (run / "run.json").write_text(
        json.dumps(
            {
                "protocol_version": "chartscope-temporal-1.0",
                "backend": "test",
                "temporal_dataset_sha256": temporal_dataset_sha256(data),
            }
        ),
        encoding="utf-8",
    )
    rows = []
    for clip in inputs:
        for frame in clip["frames"]:
            value = values_by_clip[clip["clip_id"]][frame["frame_index"]]
            rows.append(
                {
                    "frame_id": f"{clip['clip_id']}:{frame['frame_index']}",
                    "clip_id": clip["clip_id"],
                    "frame_index": frame["frame_index"],
                    "timestamp_ms": frame["timestamp_ms"],
                    "raw_response": json.dumps(
                        {
                            "answers": [
                                {
                                    "id": "current_value",
                                    "answer": value,
                                    "abstain": False,
                                }
                            ]
                        }
                    ),
                    "latency_seconds": 0.01,
                }
            )
    _write_jsonl(run / "predictions.jsonl", rows)


def test_temporal_dataset_is_deterministic_and_keeps_gold_out_of_inputs(tmp_path: Path) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"

    metadata = generate_temporal_dataset(first)
    generate_temporal_dataset(second)

    assert metadata["clip_count"] == 3
    assert metadata["frame_count"] == 12
    first_inputs, first_gold = validate_temporal_dataset(first)
    assert (first / "inputs.jsonl").read_bytes() == (second / "inputs.jsonl").read_bytes()
    assert (first / "gold.jsonl").read_bytes() == (second / "gold.jsonl").read_bytes()
    for input_row in first_inputs:
        assert set(input_row) == {"clip_id", "question", "frames"}
        assert all("value" not in frame and "event" not in frame for frame in input_row["frames"])
    assert [len(label["events"]) for label in first_gold] == [1, 1, 0]


def test_temporal_validation_rejects_timestamp_order_and_state_mismatch(tmp_path: Path) -> None:
    dataset = tmp_path / "data"
    generate_temporal_dataset(dataset)
    inputs = _read_jsonl(dataset / "inputs.jsonl")
    inputs[0]["frames"][2]["timestamp_ms"] = inputs[0]["frames"][1]["timestamp_ms"]
    _write_jsonl(dataset / "inputs.jsonl", inputs)

    with pytest.raises(ValueError, match="timestamps or gold alignment"):
        validate_temporal_dataset(dataset)


def test_temporal_validation_rejects_unsupported_protocol(tmp_path: Path) -> None:
    dataset = tmp_path / "data"
    generate_temporal_dataset(dataset)
    (dataset / "protocol.json").write_text(
        json.dumps({"protocol_version": "future-version"}), encoding="utf-8"
    )

    with pytest.raises(ValueError, match="unsupported protocol"):
        validate_temporal_dataset(dataset)


def test_temporal_validation_rejects_image_symlink(tmp_path: Path) -> None:
    dataset = tmp_path / "data"
    generate_temporal_dataset(dataset)
    inputs = _read_jsonl(dataset / "inputs.jsonl")
    outside = tmp_path / "outside.png"
    outside.write_bytes((dataset / inputs[0]["frames"][0]["image"]).read_bytes())
    linked = dataset / "frames" / "linked.png"
    linked.symlink_to(outside)
    inputs[0]["frames"][0]["image"] = "frames/linked.png"
    _write_jsonl(dataset / "inputs.jsonl", inputs)

    with pytest.raises(ValueError, match="must not be a symlink"):
        validate_temporal_dataset(dataset)


def test_fixture_run_and_report_are_explicitly_not_model_evidence(tmp_path: Path) -> None:
    dataset = tmp_path / "data"
    run = tmp_path / "run"
    report_dir = tmp_path / "report"
    generate_temporal_dataset(dataset)

    metadata = run_temporal(dataset, run, "fixture")
    scored = score_temporal(dataset, run)
    report = write_temporal_report(scored, report_dir)

    assert metadata["fixture_backend_is_not_model_evidence"] is True
    assert metadata["frame_count"] == 12
    assert scored["overall"]["frame_accuracy"] == 0
    assert scored["overall"]["event_recall"] == 0
    assert scored["overall"]["stale_previous_value_rate"] == 0
    assert "not model evidence" in report.read_text(encoding="utf-8")
    assert json.loads((report_dir / "report.json").read_text(encoding="utf-8"))["overall"]["clip_count"] == 3


def test_temporal_scoring_measures_delayed_updates_and_false_transitions(tmp_path: Path) -> None:
    dataset = tmp_path / "data"
    run = tmp_path / "run"
    generate_temporal_dataset(dataset)
    _write_prediction_run(
        dataset,
        run,
        {
            "step-up": [12, 12, 12, 23],
            "step-down": [26, 26, 13, 13],
            "unchanged": [18, 18, 22, 18],
        },
    )

    summary = score_temporal(dataset, run)["overall"]

    assert summary["frame_accuracy"] == pytest.approx(10 / 12)
    assert summary["event_precision"] == pytest.approx(0.5)
    assert summary["event_recall"] == 1
    assert summary["event_f1"] == pytest.approx(2 / 3)
    assert summary["false_transition_count"] == 2
    assert summary["stale_previous_value_rate"] == 0.5
    assert summary["mean_update_delay_ms"] == 250


def test_temporal_scoring_rejects_unknown_and_misaligned_prediction_rows(tmp_path: Path) -> None:
    dataset = tmp_path / "data"
    run = tmp_path / "run"
    generate_temporal_dataset(dataset)
    _write_prediction_run(
        dataset,
        run,
        {"step-up": [12, 12, 23, 23], "step-down": [26, 26, 13, 13], "unchanged": [18, 18, 18, 18]},
    )
    predictions = _read_jsonl(run / "predictions.jsonl")
    predictions[0]["timestamp_ms"] = 999
    _write_jsonl(run / "predictions.jsonl", predictions)

    with pytest.raises(ValueError, match="metadata differs"):
        score_temporal(dataset, run)


def test_temporal_scoring_counts_missing_malformed_and_abstained_predictions(tmp_path: Path) -> None:
    dataset = tmp_path / "data"
    run = tmp_path / "run"
    generate_temporal_dataset(dataset)
    _write_prediction_run(
        dataset,
        run,
        {"step-up": [12, 12, 23, 23], "step-down": [26, 26, 13, 13], "unchanged": [18, 18, 18, 18]},
    )
    predictions = _read_jsonl(run / "predictions.jsonl")
    predictions[0]["raw_response"] = "not-json"
    predictions[1]["raw_response"] = json.dumps(
        {"answers": [{"id": "current_value", "answer": None, "abstain": True}]}
    )
    _write_jsonl(run / "predictions.jsonl", [predictions[0], *predictions[2:]])

    scored = score_temporal(dataset, run)
    summary = scored["overall"]

    assert summary["frame_count"] == 12
    assert summary["parse_rate"] == pytest.approx(10 / 12)
    assert summary["frame_accuracy"] == pytest.approx(10 / 12)
    assert scored["clips"][0]["frames"][0]["parsed"] is False
    assert scored["clips"][0]["frames"][1]["parsed"] is False
    assert scored["clips"][0]["frames"][1]["predicted_value"] is None


def test_temporal_cli_demo_creates_report(tmp_path: Path) -> None:
    output = tmp_path / "demo"

    assert main(["temporal", "demo", "--out", str(output)]) == 0
    assert (output / "report-fixture" / "report.md").is_file()


def test_temporal_report_rejects_symlink_output_file(tmp_path: Path) -> None:
    dataset = tmp_path / "data"
    run = tmp_path / "run"
    report_dir = tmp_path / "report"
    generate_temporal_dataset(dataset)
    run_temporal(dataset, run)
    scored = score_temporal(dataset, run)
    report_dir.mkdir()
    outside = tmp_path / "outside.json"
    outside.write_text("keep", encoding="utf-8")
    (report_dir / "report.json").symlink_to(outside)

    with pytest.raises(ValueError, match="must be a regular file"):
        write_temporal_report(scored, report_dir)
    assert outside.read_text(encoding="utf-8") == "keep"


def test_temporal_report_keeps_untrusted_clip_ids_inside_one_table_cell(tmp_path: Path) -> None:
    dataset = tmp_path / "data"
    run = tmp_path / "run"
    report_dir = tmp_path / "report"
    generate_temporal_dataset(dataset)
    run_temporal(dataset, run)
    scored = score_temporal(dataset, run)
    scored["clips"][0]["clip_id"] = "bad|row`\ninjected"

    report = write_temporal_report(scored, report_dir).read_text(encoding="utf-8")

    assert "| bad&#124;row&#96;&#10;injected |" in report
    assert "| bad|row`" not in report
    assert "\n| injected |" not in report
