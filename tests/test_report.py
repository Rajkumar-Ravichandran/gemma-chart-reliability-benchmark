from pathlib import Path

from chartscope.inference import run_inference
from chartscope.report import write_report
from chartscope.scoring import score_run


def test_report_is_portable_and_labels_fixture_results(dataset_dir: Path, tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_inference(dataset_dir, run_dir, split="eval", backend_name="fixture")
    report_path = write_report(score_run(dataset_dir, run_dir), tmp_path / "report")
    report = report_path.read_text()
    assert "not evidence about Gemma 4" in report
    assert "cluster-bootstrap" in report
    assert (report_path.parent / "gallery").is_dir()
    assert "![Chart example](gallery/" in report
    metrics = (report_path.parent / "metrics.json").read_text()
    assert str(dataset_dir) not in metrics

