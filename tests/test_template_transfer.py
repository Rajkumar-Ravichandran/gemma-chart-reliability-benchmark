import json
import shutil
from pathlib import Path

import pytest
from PIL import Image, ImageChops

from chartscope.cli import main
from chartscope.render_transfer import render_transfer_chart
from chartscope.scoring import score_run
from chartscope.template_transfer import (
    BASELINE_STYLE,
    BOOTSTRAP_DRAWS,
    PROTOCOL_VERSION,
    TRANSFER_STYLE,
    generate_template_transfer_dataset,
    summarize_renderer_transfer,
)


@pytest.fixture()
def transfer_data(tmp_path: Path) -> Path:
    path = tmp_path / "transfer-data"
    generate_template_transfer_dataset(path)
    return path


def test_generator_writes_complete_paired_set_without_model_input_leakage(
    transfer_data: Path,
) -> None:
    protocol = json.loads((transfer_data / "protocol.json").read_text())
    inputs = [
        json.loads(line)
        for line in (transfer_data / "inputs/eval.jsonl").read_text().splitlines()
    ]
    gold = [
        json.loads(line)
        for line in (transfer_data / "gold/eval.jsonl").read_text().splitlines()
    ]
    assert protocol["dataset_type"] == "chartscope_renderer_transfer_v1"
    assert protocol["protocol_version"] == PROTOCOL_VERSION
    assert protocol["examples"] == 120
    assert protocol["source_clusters"] == 60
    assert len(inputs) == len(gold) == 120
    assert {row["style_preset"] for row in inputs} == {BASELINE_STYLE, TRANSFER_STYLE}
    assert all(
        set(row)
        == {
            "example_id",
            "split",
            "chart_family",
            "source_seed",
            "style_preset",
            "pair_group_id",
            "image",
            "questions",
        }
        for row in inputs
    )
    assert all(
        not ({"answers", "source_data", "chart_spec"} & set(row)) for row in inputs
    )
    assert all(row["answers"] for row in gold)


def test_independent_layout_has_distinct_pixels_and_generation_is_deterministic(
    tmp_path: Path,
    transfer_data: Path,
    dataset_dir: Path,
) -> None:
    baseline = transfer_data / "images/eval/transfer-bar-0100-primary_reference.png"
    transfer = transfer_data / "images/eval/transfer-bar-0100-independent_layout.png"
    with Image.open(baseline) as first, Image.open(transfer) as second:
        assert first.size == second.size == (960, 640)
        assert ImageChops.difference(
            first.convert("RGB"), second.convert("RGB")
        ).getbbox()
        bar_x = [184 + round((860 - 184) * (index + 0.5) / 6) for index in range(6)]
        assert {second.convert("RGB").getpixel((x, 460)) for x in bar_x} == {
            (138, 169, 181)
        }
    original_baseline = dataset_dir / "images/eval/eval-bar-0100-eval_reference.png"
    assert baseline.read_bytes() == original_baseline.read_bytes()

    another = tmp_path / "transfer-data-again"
    generate_template_transfer_dataset(another)
    assert (transfer_data / "inputs/eval.jsonl").read_bytes() == (
        another / "inputs/eval.jsonl"
    ).read_bytes()
    assert (transfer_data / "protocol.json").read_bytes() == (
        another / "protocol.json"
    ).read_bytes()
    assert (
        transfer_data / "images/eval/transfer-scatter-0119-independent_layout.png"
    ).read_bytes() == (
        another / "images/eval/transfer-scatter-0119-independent_layout.png"
    ).read_bytes()


def test_validator_rejects_input_path_escape(
    tmp_path: Path, transfer_data: Path
) -> None:
    copied = tmp_path / "copied"
    shutil.copytree(transfer_data, copied)
    input_path = copied / "inputs/eval.jsonl"
    rows = [json.loads(line) for line in input_path.read_text().splitlines()]
    rows[0]["image"] = "../../outside.png"
    input_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    from chartscope.dataset import validate_split_isolation

    with pytest.raises(ValueError, match="escapes dataset root"):
        validate_split_isolation(copied)


def test_renderer_transfer_summary_uses_paired_source_chart_clusters() -> None:
    rows = []
    outcomes = {
        "chart-1": ([True, True], [True, False]),
        "chart-2": ([True, False], [True, True]),
        "chart-3": ([False, False], [False, False]),
    }
    for pair_id, (baseline, transfer) in outcomes.items():
        for index, (before, after) in enumerate(zip(baseline, transfer)):
            for style, correct in ((BASELINE_STYLE, before), (TRANSFER_STYLE, after)):
                rows.append(
                    {
                        "pair_group_id": pair_id,
                        "question_id": f"q-{index}",
                        "style_preset": style,
                        "correct": correct,
                    }
                )
    result = summarize_renderer_transfer(rows)
    assert result["baseline_accuracy"] == 0.5
    assert result["transfer_accuracy"] == 0.5
    assert result["accuracy_delta_transfer_minus_baseline"] == 0
    assert result["paired_question_count"] == 6
    assert result["independent_source_clusters"] == 3
    assert (
        result["clusters_improved"],
        result["clusters_unchanged"],
        result["clusters_worsened"],
    ) == (1, 1, 1)
    assert result["bootstrap"]["draws"] == BOOTSTRAP_DRAWS


def test_cli_fixture_run_scores_and_reports_renderer_transfer(tmp_path: Path) -> None:
    data = tmp_path / "data"
    run = tmp_path / "run"
    report = tmp_path / "report"
    assert main(["generate-template-transfer", "--out", str(data)]) == 0
    assert (
        main(
            [
                "run",
                "--data",
                str(data),
                "--split",
                "eval",
                "--backend",
                "fixture",
                "--out",
                str(run),
            ]
        )
        == 0
    )
    scored = score_run(data, run)
    assert scored["renderer_transfer"]["independent_source_clusters"] == 60
    assert (
        main(["score", "--data", str(data), "--run", str(run), "--out", str(report)])
        == 0
    )
    report_text = (report / "report.md").read_text()
    assert "## Paired renderer transfer" in report_text
    assert (
        "The interval describes only the paired synthetic source charts" in report_text
    )


def test_generator_refuses_to_replace_existing_data(tmp_path: Path) -> None:
    output = tmp_path / "occupied"
    output.mkdir()
    (output / "keep.txt").write_text("keep")
    with pytest.raises(ValueError, match="new or empty"):
        generate_template_transfer_dataset(output)
    assert (output / "keep.txt").read_text() == "keep"


def test_transfer_line_keeps_segments_disconnected_at_hidden_points(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from PIL import ImageDraw

    segments = []
    original_line = ImageDraw.ImageDraw.line

    def record_line(draw, xy, *args, **kwargs):
        if kwargs.get("fill") == "#2c8c83":
            segments.append(tuple(xy))
        return original_line(draw, xy, *args, **kwargs)

    monkeypatch.setattr(ImageDraw.ImageDraw, "line", record_line)
    render_transfer_chart(
        {
            "chart_family": "line",
            "labels": ["A", "B", "C", "D"],
            "values": [20, 80, 30, 70],
            "hidden_indices": [1],
        },
        tmp_path / "line.png",
    )
    left, right = 184, 860
    xs = [left + round((right - left) * (index + 0.5) / 4) for index in range(4)]
    ys = [465 - round(287 * value / 80) for value in (20, 80, 30, 70)]
    assert segments == [(xs[2], ys[2], xs[3], ys[3])]


def test_transfer_scatter_positions_preserve_numeric_x_spacing(tmp_path: Path) -> None:
    destination = tmp_path / "scatter.png"
    labels = ["10", "20", "50", "90"]
    values = [20, 40, 60, 80]
    render_transfer_chart(
        {"chart_family": "scatter", "labels": labels, "values": values},
        destination,
    )
    left, right, top, bottom = 184, 860, 178, 465
    expected_xs = [
        left + round((right - left) * (float(value) - 10) / 80) for value in labels
    ]
    expected_ys = [round(bottom - (bottom - top) * value / 80) for value in values]
    with Image.open(destination) as image:
        pixels = image.convert("RGB")
        for x, y in zip(expected_xs, expected_ys, strict=True):
            assert pixels.getpixel((x, y)) == (227, 107, 66)
