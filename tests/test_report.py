import json
import re
from pathlib import Path
from xml.etree import ElementTree as ET

import pytest

from chartscope import report as report_module
from chartscope.cli import main
from chartscope.inference import run_inference, run_oracle
from chartscope.report import (
    _chart_alt_text,
    verify_report_integrity,
    write_report,
    write_saved_report_views,
)
from chartscope.scoring import score_run


def test_committed_answerability_report_gallery_links_resolve() -> None:
    report_dir = (
        Path(__file__).parents[1]
        / "docs"
        / "evaluations"
        / "gemma4-answerability-2026-12-17"
    )
    report = (report_dir / "report.md").read_text()
    image_paths = re.findall(r"!\[[^]]*\]\(([^)]+)\)", report)

    assert len(image_paths) == 4
    assert all((report_dir / path).is_file() for path in image_paths)


def test_documented_demo_supports_relative_output_paths(tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.chdir(tmp_path)

    assert main(["demo", "--out", "./artifacts/offline-demo"]) == 0

    output = tmp_path / "artifacts" / "offline-demo" / "report-oracle"
    assert (output / "report.md").is_file()
    assert (output / "report.html").is_file()
    assert (output / "metrics.json").is_file()
    assert (output / "summary.svg").is_file()
    assert (output / "artifact-manifest.json").is_file()
    assert (output / "gallery").is_dir()
    output = capsys.readouterr().out
    assert "Oracle results read source answers" in output
    assert "Offline oracle-preview HTML report:" in output
    assert "report-oracle/report.html" in output
    report = (tmp_path / "artifacts" / "offline-demo" / "report-oracle" / "report.md").read_text()
    assert "source-data oracle reads gold answers and is an upper bound only" in report
    html_report = (
        tmp_path / "artifacts" / "offline-demo" / "report-oracle" / "report.html"
    ).read_text()
    assert "Oracle examples are correct by construction" in html_report
    assert "sample of correct and incorrect answers" not in html_report
    metrics = (tmp_path / "artifacts" / "offline-demo" / "report-oracle" / "metrics.json").read_text()
    assert '"accuracy_all": 1.0' in metrics


def test_report_is_portable_and_labels_fixture_results(dataset_dir: Path, tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_inference(dataset_dir, run_dir, split="eval", backend_name="fixture")
    report_path = write_report(score_run(dataset_dir, run_dir), tmp_path / "report")
    report = report_path.read_text()
    html_report_path = report_path.parent / "report.html"
    assert html_report_path.is_file()
    html_report = html_report_path.read_text()
    assert "Numeric RMSE" in report
    assert "Numeric bias (prediction minus gold; positive means overestimation)" in report
    assert "Numeric MAE, RMSE, and bias include attempted answers with finite numeric predictions." in report
    assert "not evidence about Gemma 4" in report
    assert "cluster-bootstrap" in report
    assert "Confidence expected calibration error" in report
    assert "Confidence risk-coverage area" in report
    assert "source-cluster bootstrap CI: Brier / ECE / risk-coverage area" in report
    assert (
        "| 95% source-cluster bootstrap CI: Brier / ECE / risk-coverage area | "
        "not estimable / not estimable / not estimable |"
    ) in report
    assert "Accuracy, all questions (abstain correct only when required)" in report
    assert "## Confidence risk-coverage" in report
    assert "## Scatter direction sensitivity (secondary)" in report
    assert "depends on the bin count and sample size" in report
    assert "![Overall rates and accuracy by comparison group](summary.svg)" in report
    summary = report_path.parent / "summary.svg"
    root = ET.parse(summary).getroot()
    assert root.attrib["role"] == "img"
    assert root.find("{http://www.w3.org/2000/svg}title") is not None
    assert root.find("{http://www.w3.org/2000/svg}desc") is not None
    assert "95% cluster CI:" in "".join(root.itertext())
    assert (report_path.parent / "gallery").is_dir()
    assert 'href="summary.svg">Summary graphic (SVG)</a>' in html_report
    assert 'aria-label="Accuracy by evaluation condition"' in html_report
    assert "Compact layout" in html_report
    assert "Values doubled" in html_report
    assert "doubled-value stress condition" in html_report
    summary_svg = summary.read_text()
    assert "Compact layout" in summary_svg
    assert "Values doubled" in summary_svg
    assert "Accuracy by evaluation condition" in summary_svg
    assert "Evaluation condition preset" in report
    assert "All-question accuracy, including required abstentions." in html_report
    assert 'img src="summary.svg"' not in html_report
    assert 'src="gallery/' in html_report
    assert 'href="metrics.json"' in html_report
    assert "No attempted answers to score." in html_report
    assert 'aria-labelledby="confidence-title"' in html_report
    assert "Confidence reliability" in html_report
    assert "Brier score" in html_report
    assert "Expected calibration error" in html_report
    assert "Risk-coverage area" in html_report
    assert "attempted answers with valid confidence values" in html_report
    assert "source-cluster interval" in html_report
    assert "No attempted answers have valid confidence values." in html_report
    assert "<script" not in html_report.lower()
    assert "http://" not in html_report and "https://" not in html_report
    gallery_alts = [
        line.split("](", 1)[0][2:]
        for line in report.splitlines()
        if line.startswith("![") and "](gallery/" in line
    ]
    assert gallery_alts
    assert all(" chart for " in alt and " task (" in alt for alt in gallery_alts)
    assert all("Plotted values (" in alt for alt in gallery_alts)
    assert len(set(gallery_alts)) > 1
    metrics = (report_path.parent / "metrics.json").read_text()
    assert str(dataset_dir) not in metrics
    manifest = json.loads((report_path.parent / "artifact-manifest.json").read_text())
    assert manifest["schema"] == "chartscope_report_integrity_v1"
    assert verify_report_integrity(report_path.parent)["passed"]
    assert all(not Path(row["path"]).is_absolute() for row in manifest["artifacts"])


def test_report_integrity_verifier_detects_changed_and_missing_files(
    dataset_dir: Path, tmp_path: Path
) -> None:
    run_dir = tmp_path / "run"
    report_dir = tmp_path / "report"
    run_inference(dataset_dir, run_dir, split="eval", backend_name="fixture")
    write_report(score_run(dataset_dir, run_dir), report_dir)

    metrics = report_dir / "metrics.json"
    metrics.write_text(metrics.read_text() + " ", encoding="utf-8")
    changed = verify_report_integrity(report_dir)
    assert not changed["passed"]
    assert "size mismatch for metrics.json" in changed["errors"]

    metrics.write_text(metrics.read_text().rstrip(), encoding="utf-8")
    (report_dir / "summary.svg").unlink()
    missing = verify_report_integrity(report_dir)
    assert not missing["passed"]
    assert "report artifact must be a regular file: summary.svg" in missing["errors"]


def test_report_integrity_rejects_unsafe_manifest_paths_without_reading_them(
    dataset_dir: Path, tmp_path: Path
) -> None:
    run_dir = tmp_path / "run"
    report_dir = tmp_path / "report"
    outside = tmp_path / "outside.txt"
    outside.write_text("private sentinel", encoding="utf-8")
    run_inference(dataset_dir, run_dir, split="eval", backend_name="fixture")
    write_report(score_run(dataset_dir, run_dir), report_dir)
    manifest_path = report_dir / "artifact-manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["artifacts"][0]["path"] = "../outside.txt"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    result = verify_report_integrity(report_dir)

    assert not result["passed"]
    assert any("not a safe relative path" in error for error in result["errors"])
    assert outside.read_text(encoding="utf-8") == "private sentinel"


def test_saved_report_views_rebuild_without_changing_scored_results(
    dataset_dir: Path, tmp_path: Path
) -> None:
    run_dir = tmp_path / "run"
    report_dir = tmp_path / "report"
    run_inference(dataset_dir, run_dir, split="eval", backend_name="fixture")
    write_report(score_run(dataset_dir, run_dir), report_dir)
    metrics_before = (report_dir / "metrics.json").read_bytes()
    rows_before = (report_dir / "scored_examples.jsonl").read_bytes()
    (report_dir / "report.html").unlink()
    (report_dir / "summary.svg").unlink()

    html_path, summary_path = write_saved_report_views(report_dir)

    assert html_path.is_file() and summary_path.is_file()
    assert (report_dir / "metrics.json").read_bytes() == metrics_before
    assert (report_dir / "scored_examples.jsonl").read_bytes() == rows_before
    assert verify_report_integrity(report_dir)["passed"]
    html_report = html_path.read_text()
    assert 'href="report.md"' in html_report
    assert 'src="gallery/' in html_report
    assert 'href="artifact-manifest.json"' in html_report
    assert "Pipeline fixture" in html_report


def test_saved_report_views_reject_changed_source_artifacts(
    dataset_dir: Path, tmp_path: Path
) -> None:
    run_dir = tmp_path / "run"
    report_dir = tmp_path / "report"
    run_inference(dataset_dir, run_dir, split="eval", backend_name="fixture")
    write_report(score_run(dataset_dir, run_dir), report_dir)
    (report_dir / "metrics.json").write_text("{}\n", encoding="utf-8")
    (report_dir / "report.html").unlink()
    (report_dir / "summary.svg").unlink()

    with pytest.raises(ValueError, match="saved report integrity check failed"):
        write_saved_report_views(report_dir)

    assert not (report_dir / "report.html").exists()
    assert not (report_dir / "summary.svg").exists()


def test_verify_report_cli_returns_failure_for_changed_artifact(
    dataset_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run_dir = tmp_path / "run"
    report_dir = tmp_path / "report"
    run_inference(dataset_dir, run_dir, split="eval", backend_name="fixture")
    write_report(score_run(dataset_dir, run_dir), report_dir)

    assert main(["verify-report", "--report", str(report_dir)]) == 0
    assert json.loads(capsys.readouterr().out)["passed"]

    (report_dir / "metrics.json").write_text("changed", encoding="utf-8")
    assert main(["verify-report", "--report", str(report_dir)]) == 1
    result = json.loads(capsys.readouterr().out)
    assert not result["passed"]
    assert "size mismatch for metrics.json" in result["errors"]


def test_saved_report_views_render_both_outputs_before_replacing_files(
    dataset_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = tmp_path / "run"
    report_dir = tmp_path / "report"
    run_inference(dataset_dir, run_dir, split="eval", backend_name="fixture")
    write_report(score_run(dataset_dir, run_dir), report_dir)
    html_path = report_dir / "report.html"
    summary_path = report_dir / "summary.svg"
    html_path.write_text("keep-html", encoding="utf-8")
    summary_path.write_text("keep-svg", encoding="utf-8")

    def fail_html(*_args: object, **_kwargs: object) -> str:
        raise ValueError("invalid nested report data")

    monkeypatch.setattr(report_module, "_html_report", fail_html)
    with pytest.raises(ValueError, match="invalid nested report data"):
        write_saved_report_views(report_dir)

    assert html_path.read_text() == "keep-html"
    assert summary_path.read_text() == "keep-svg"


def test_html_report_labels_breakdown_cells_for_narrow_layouts(
    dataset_dir: Path, tmp_path: Path
) -> None:
    run_dir = tmp_path / "run"
    run_inference(dataset_dir, run_dir, split="eval", backend_name="fixture")
    report_path = write_report(score_run(dataset_dir, run_dir), tmp_path / "report")

    html_report = (report_path.parent / "report.html").read_text()

    for label in ("Answers", "Accuracy", "Coverage", "Numeric MAE"):
        assert f'data-label="{label}"' in html_report
    assert "@media (max-width: 600px)" in html_report
    assert "tbody td::before" in html_report


def test_summary_svg_escapes_untrusted_style_names(dataset_dir: Path, tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_inference(dataset_dir, run_dir, split="eval", backend_name="fixture")
    scored = score_run(dataset_dir, run_dir)
    style_name = "style <script>alert(1)</script>"
    scored["slices"]["style_preset"] = {
        style_name: {"accuracy_all": 0.5, "coverage": 0.75, "n": 8}
    }

    report_path = write_report(scored, tmp_path / "report")

    root = ET.parse(report_path.parent / "summary.svg").getroot()
    assert root.find(".//{http://www.w3.org/2000/svg}script") is None
    assert style_name in "".join(root.itertext())


def test_report_marks_oversized_integer_rates_unavailable(
    dataset_dir: Path, tmp_path: Path
) -> None:
    run_dir = tmp_path / "run"
    run_inference(dataset_dir, run_dir, split="eval", backend_name="fixture")
    scored = score_run(dataset_dir, run_dir)
    oversized = 10**1000
    scored["overall"]["accuracy_all"] = oversized
    scored["overall"]["accuracy_all_cluster_bootstrap"] = {
        "accuracy_all_95_ci": [0, oversized]
    }
    scored["slices"]["style_preset"]["oversized"] = {
        "accuracy_all": oversized,
        "coverage": 0.5,
        "n": 1,
        "numeric_mae": None,
    }

    report_path = write_report(scored, tmp_path / "report")

    svg_text = "".join(ET.parse(report_path.parent / "summary.svg").getroot().itertext())
    html_report = (report_path.parent / "report.html").read_text()
    assert "n/a" in svg_text
    assert "95% cluster CI: not estimable" in svg_text
    assert "oversized" in html_report
    assert '<span class="accuracy-value">—</span>' in html_report


def test_html_report_escapes_untrusted_labels_and_questions(
    dataset_dir: Path, tmp_path: Path
) -> None:
    run_dir = tmp_path / "run"
    run_inference(dataset_dir, run_dir, split="eval", backend_name="fixture")
    scored = score_run(dataset_dir, run_dir)
    style_name = "<script>alert(1)</script>"
    question = '<img src=x onerror="alert(1)">'
    scored["slices"]["style_preset"][style_name] = {
        "accuracy_all": 0.5,
        "coverage": 0.75,
        "n": 8,
        "numeric_mae": None,
    }
    scored["rows"][0]["question"] = question

    report_path = write_report(scored, tmp_path / "report")
    html_report = (report_path.parent / "report.html").read_text()

    assert "<script>alert(1)</script>" not in html_report
    assert "<img src=x onerror=\"alert(1)\">" not in html_report
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_report
    assert "&lt;img src=x onerror=&quot;alert(1)&quot;&gt;" in html_report
    assert "Content-Security-Policy" in html_report
    assert "default-src 'none'" in html_report


def test_rerunning_report_removes_stale_gallery_images(
    dataset_dir: Path, tmp_path: Path
) -> None:
    run_dir = tmp_path / "run"
    output_dir = tmp_path / "report"
    run_inference(dataset_dir, run_dir, split="eval", backend_name="fixture")
    scored = score_run(dataset_dir, run_dir)

    write_report(scored, output_dir)
    gallery_dir = output_dir / "gallery"
    old_images = list(gallery_dir.glob("*.png"))
    assert old_images

    scored["rows"] = []
    write_report(scored, output_dir)

    assert list(gallery_dir.glob("*.png")) == []


def test_report_refuses_gallery_symlink_without_deleting_target(
    dataset_dir: Path, tmp_path: Path
) -> None:
    run_dir = tmp_path / "run"
    report_dir = tmp_path / "report"
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    sentinel = outside_dir / "keep.txt"
    sentinel.write_text("keep")
    run_inference(dataset_dir, run_dir, split="eval", backend_name="fixture")
    scored = score_run(dataset_dir, run_dir)
    report_dir.mkdir()
    (report_dir / "gallery").symlink_to(outside_dir, target_is_directory=True)

    with pytest.raises(ValueError, match="real directory"):
        write_report(scored, report_dir)

    assert sentinel.read_text() == "keep"


def test_report_refuses_output_symlink_without_writing_to_target(
    dataset_dir: Path, tmp_path: Path
) -> None:
    run_dir = tmp_path / "run"
    report_dir = tmp_path / "report-link"
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    run_inference(dataset_dir, run_dir, split="eval", backend_name="fixture")
    scored = score_run(dataset_dir, run_dir)
    report_dir.symlink_to(outside_dir, target_is_directory=True)

    with pytest.raises(ValueError, match="output path must be a real directory"):
        write_report(scored, report_dir)

    assert list(outside_dir.iterdir()) == []


def test_report_refuses_unexpected_gallery_subdirectory_without_deleting_it(
    dataset_dir: Path, tmp_path: Path
) -> None:
    run_dir = tmp_path / "run"
    report_dir = tmp_path / "report"
    nested = report_dir / "gallery" / "saved"
    nested.mkdir(parents=True)
    sentinel = nested / "keep.txt"
    sentinel.write_text("keep")
    run_inference(dataset_dir, run_dir, split="eval", backend_name="fixture")
    scored = score_run(dataset_dir, run_dir)

    with pytest.raises(ValueError, match="unexpected subdirectory"):
        write_report(scored, report_dir)

    assert sentinel.read_text() == "keep"


def test_report_preflights_gallery_before_removing_existing_images(
    dataset_dir: Path, tmp_path: Path
) -> None:
    run_dir = tmp_path / "run"
    report_dir = tmp_path / "report"
    gallery_dir = report_dir / "gallery"
    gallery_dir.mkdir(parents=True)
    existing_image = gallery_dir / "existing.png"
    existing_image.write_bytes(b"keep")
    existing_outputs = {
        name: report_dir / name
        for name in (
            "metrics.json",
            "scored_examples.jsonl",
            "report.md",
            "report.html",
            "summary.svg",
        )
    }
    for path in existing_outputs.values():
        path.write_text(f"keep {path.name}")
    nested = gallery_dir / "saved"
    nested.mkdir()
    run_inference(dataset_dir, run_dir, split="eval", backend_name="fixture")
    scored = score_run(dataset_dir, run_dir)

    with pytest.raises(ValueError, match="unexpected subdirectory"):
        write_report(scored, report_dir)

    assert existing_image.read_bytes() == b"keep"
    assert all(path.read_text() == f"keep {path.name}" for path in existing_outputs.values())


def test_report_preserves_existing_outputs_when_source_gallery_image_is_missing(
    dataset_dir: Path, tmp_path: Path
) -> None:
    run_dir = tmp_path / "run"
    report_dir = tmp_path / "report"
    gallery_dir = report_dir / "gallery"
    gallery_dir.mkdir(parents=True)
    existing_image = gallery_dir / "saved.png"
    existing_image.write_bytes(b"previous gallery")
    existing_report = report_dir / "report.md"
    existing_report.write_text("previous report", encoding="utf-8")
    existing_summary = report_dir / "summary.svg"
    existing_summary.write_text("previous summary", encoding="utf-8")
    run_inference(dataset_dir, run_dir, split="eval", backend_name="fixture")
    scored = score_run(dataset_dir, run_dir)
    for row in scored["rows"]:
        row["image"] = "missing-source.png"

    with pytest.raises(FileNotFoundError):
        write_report(scored, report_dir)

    assert existing_image.read_bytes() == b"previous gallery"
    assert existing_report.read_text(encoding="utf-8") == "previous report"
    assert existing_summary.read_text(encoding="utf-8") == "previous summary"


@pytest.mark.parametrize(
    "name",
    [
        "artifact-manifest.json",
        "metrics.json",
        "scored_examples.jsonl",
        "report.md",
        "report.html",
        "summary.svg",
    ],
)
def test_report_refuses_symlinked_output_files_before_writing(
    dataset_dir: Path, tmp_path: Path, name: str
) -> None:
    run_dir = tmp_path / "run"
    report_dir = tmp_path / "report"
    outside_file = tmp_path / "outside.txt"
    outside_file.write_text("keep")
    report_dir.mkdir()
    (report_dir / name).symlink_to(outside_file)
    run_inference(dataset_dir, run_dir, split="eval", backend_name="fixture")
    scored = score_run(dataset_dir, run_dir)

    with pytest.raises(ValueError, match="must not be a symlink"):
        write_report(scored, report_dir)

    assert outside_file.read_text() == "keep"
    assert sorted(path.name for path in report_dir.iterdir()) == [name]


def test_gallery_filename_cannot_escape_gallery_for_malformed_example_id(
    dataset_dir: Path, tmp_path: Path
) -> None:
    run_dir = tmp_path / "run"
    report_dir = tmp_path / "report"
    run_inference(dataset_dir, run_dir, split="eval", backend_name="fixture")
    scored = score_run(dataset_dir, run_dir)
    scored["rows"][0]["example_id"] = "../../outside"

    write_report(scored, report_dir)

    gallery_files = list((report_dir / "gallery").glob("*.png"))
    assert gallery_files
    assert all(path.parent == report_dir / "gallery" for path in gallery_files)


def test_report_rejects_image_path_outside_dataset_root(dataset_dir: Path, tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_inference(dataset_dir, run_dir, split="eval", backend_name="fixture")
    scored = score_run(dataset_dir, run_dir)
    scored["rows"][0]["image"] = "../private.png"

    with pytest.raises(ValueError, match="escapes dataset root"):
        write_report(scored, tmp_path / "report")
    assert not (tmp_path / "outside.png").exists()


def test_report_renders_confidence_bins_with_oracle_warning(dataset_dir: Path, tmp_path: Path) -> None:
    run_dir = tmp_path / "oracle"
    report_dir = tmp_path / "oracle-report"
    run_oracle(dataset_dir, run_dir)

    report = write_report(score_run(dataset_dir, run_dir), report_dir).read_text()
    html_report = (report_dir / "report.html").read_text()

    assert "source-data oracle reads gold answers and is an upper bound only" in report
    assert "## Confidence calibration bins" in report
    assert "| [0.900, 1.000] | 1440 | 1.000 | 1.000 |" in report
    assert "## Confidence risk-coverage" in report
    assert "| 1.000 | 1.000 | 0.000 |" in report
    assert "Mean confidence" in html_report
    assert "Observed accuracy" in html_report
    assert "calibration-row" in html_report
    assert "n=1440" in html_report


def test_html_report_handles_missing_confidence_bins(dataset_dir: Path, tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_inference(dataset_dir, run_dir, split="eval", backend_name="fixture")
    scored = score_run(dataset_dir, run_dir)
    scored["overall"]["confidence_calibration"] = {
        "expected_calibration_error": None,
        "bins": [],
    }
    scored["overall"]["confidence_cluster_bootstrap"] = {"intervals_95": None}

    html_report = report_module._html_report(scored, [], {})

    assert "No attempted answers have valid confidence values." in html_report
    assert "Not estimable" in html_report
    assert "—" in html_report


def test_chart_alt_text_reports_default_scale_and_units() -> None:
    alt = _chart_alt_text(
        {"chart_family": "bar", "task_family": "visual_reading", "example_id": "chart-1"},
        {"labels": ["A", "B"], "values": [12, 7.25]},
    )

    assert alt == (
        "Bar chart for visual reading task (chart-1). "
        "Plotted values (units): A: 12, B: 7.25."
    )


def test_chart_alt_text_reports_scaled_values_and_units() -> None:
    alt = _chart_alt_text(
        {"chart_family": "bar", "task_family": "visual_reading", "example_id": "chart-1"},
        {"labels": ["A", "B"], "values": [12, 7.25], "scale_factor": 2},
    )

    assert alt == (
        "Bar chart for visual reading task (chart-1). "
        "Plotted values (units ×2): A: 24, B: 14.5."
    )


def test_chart_alt_text_reports_actual_non_integer_scale() -> None:
    alt = _chart_alt_text(
        {"chart_family": "bar", "task_family": "visual_reading", "example_id": "chart-1"},
        {"labels": ["A", "B"], "values": [12, 7.25], "scale_factor": 0.5},
    )

    assert alt == (
        "Bar chart for visual reading task (chart-1). "
        "Plotted values (units ×0.5): A: 6, B: 3.625."
    )


def test_chart_alt_text_reports_actual_integer_scale() -> None:
    alt = _chart_alt_text(
        {"chart_family": "bar", "task_family": "visual_reading", "example_id": "chart-1"},
        {"labels": ["A"], "values": [12], "scale_factor": 3},
    )

    assert alt.endswith("Plotted values (units ×3): A: 36.")


def test_chart_alt_text_does_not_disclose_hidden_values() -> None:
    alt = _chart_alt_text(
        {"chart_family": "bar", "task_family": "answerability", "example_id": "chart-3"},
        {"labels": ["A", "B", "C"], "values": [10, 91, 35], "hidden_indices": [1]},
    )
    assert "B: hidden" in alt
    assert "91" not in alt


def test_chart_alt_text_ignores_invalid_boolean_hidden_index() -> None:
    alt = _chart_alt_text(
        {"chart_family": "bar", "task_family": "answerability", "example_id": "chart-4"},
        {"labels": ["A", "B"], "values": [10, 91], "hidden_indices": [True]},
    )

    assert alt == "Bar chart for answerability task (chart-4)."


def test_answerability_report_labels_abstentions_and_limits(dataset_dir: Path, tmp_path: Path) -> None:
    run_dir = tmp_path / "answerability-run"
    run_inference(dataset_dir, run_dir, split="answerability", backend_name="fixture")
    report = write_report(score_run(dataset_dir, run_dir), tmp_path / "answerability-report").read_text()
    summary_svg = (tmp_path / "answerability-report" / "summary.svg").read_text()
    assert "## Answerability and abstention" in report
    assert "Accuracy by evidence condition" in summary_svg
    assert "intact" in summary_svg and "target_missing" in summary_svg
    assert "Correct abstention rate | 1.000" in report
    assert "Complete nine-answer group success | 0.000 | [0.000, 0.000] | 0/30" in report
    assert "Intervals use a percentile bootstrap" in report
    assert "three chart families and three question types" in report
    assert "INSUFFICIENT" in report
    assert "## Scatter direction sensitivity (secondary)" not in report
    assert "## Paired transformations" not in report


def test_chart_alt_text_falls_back_for_invalid_chart_values() -> None:
    row = {"chart_family": "line", "task_family": "reasoning", "example_id": "chart-2"}
    fallback = "Line chart for reasoning task (chart-2)."

    assert _chart_alt_text(row, {"labels": ["A"], "values": [float("nan")]}) == fallback
    assert _chart_alt_text(row, {"labels": ["A", "B"], "values": [1]}) == fallback


def test_report_keeps_multiline_model_output_inside_prediction_field(
    dataset_dir: Path, tmp_path: Path
) -> None:
    run_dir = tmp_path / "run"
    run_inference(dataset_dir, run_dir, split="eval", backend_name="fixture")
    scored = score_run(dataset_dir, run_dir)
    for row in scored["rows"]:
        row["prediction"] = "unexpected`\n\n## Injected section"

    report = write_report(scored, tmp_path / "report").read_text()

    assert not any(
        line.startswith("## Injected section") for line in report.splitlines()
    )


def test_report_keeps_untrusted_questions_inside_code_spans(
    dataset_dir: Path, tmp_path: Path
) -> None:
    run_dir = tmp_path / "run"
    run_inference(dataset_dir, run_dir, split="eval", backend_name="fixture")
    scored = score_run(dataset_dir, run_dir)
    for row in scored["rows"]:
        row["question"] = "Read this\n\n## Injected section\n<img src=x onerror=alert(1)>"

    report = write_report(scored, tmp_path / "report").read_text()

    assert not any(line.startswith("## Injected section") for line in report.splitlines())
    assert not any(line.startswith("<img") for line in report.splitlines())
    assert "- Question: `Read this ## Injected section <img src=x onerror=alert(1)>`" in report


def test_chart_alt_text_collapses_and_escapes_untrusted_markdown_values() -> None:
    alt = _chart_alt_text(
        {
            "chart_family": "bar\n## Injected",
            "task_family": "read<img src=x>",
            "example_id": "chart-1\n![payload](https://example.invalid)",
        },
        {"labels": ["A\n<img src=x>"], "values": [1]},
    )

    assert "\n" not in alt
    assert "<img" not in alt
    assert "&lt;img" in alt

