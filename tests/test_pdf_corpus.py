import json
from pathlib import Path

import pytest

from chartscope.cli import main
from chartscope.inference import run_inference, run_oracle
from chartscope.pdf_corpus import (
    _validate_record,
    build_pdf_corpus,
    validate_pdf_corpus,
)
from chartscope.report import write_report
from chartscope.scoring import score_run


def _pymupdf():
    return pytest.importorskip("pymupdf")


def _pdf(path: Path, *, rotation: int = 0) -> None:
    pymupdf = _pymupdf()
    document = pymupdf.open()
    page = document.new_page(width=360, height=240)
    page.draw_rect(pymupdf.Rect(20, 20, 160, 200), color=(0, 0, 0), width=1)
    page.insert_text((28, 45), "Quarterly results", fontsize=12)
    page.draw_line((35, 160), (135, 80), color=(0, 0, 1), width=3)
    page.set_rotation(rotation)
    document.save(path)
    document.close()


def _rotated_red_chart_pdf(path: Path, rotation: int) -> list[float]:
    pymupdf = _pymupdf()
    document = pymupdf.open()
    page = document.new_page(width=360, height=240)
    page.draw_rect(pymupdf.Rect(20, 20, 160, 200), fill=(1, 0, 0), color=(1, 0, 0))
    page.set_rotation(rotation)
    displayed = pymupdf.Rect(20, 20, 160, 200) * page.rotation_matrix
    bbox = [displayed.x0, displayed.y0, displayed.x1, displayed.y1]
    document.save(path)
    document.close()
    return bbox


def _record(crop_id: str, source_pdf: str, split: str = "eval") -> dict:
    return {
        "crop_id": crop_id,
        "source_pdf": source_pdf,
        "source_url": "https://example.test/report.pdf",
        "license": "CC BY 4.0",
        "redistribution_status": "allowed",
        "split": split,
        "page_index": 0,
        "bbox_points": [10, 10, 180, 210],
        "chart_family": "line",
        "questions": [{"id": "trend", "text": "What is the chart trend?"}],
        "answers": {
            "trend": {
                "answer": "increasing",
                "answer_type": "category",
                "task_family": "visual_reading",
                "evidence": "The plotted line rises from left to right.",
            }
        },
    }


def _manifest(path: Path, records: list[dict]) -> Path:
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in records), encoding="utf-8"
    )
    return path


@pytest.mark.parametrize("field", ["bbox_points", "numeric_answer"])
def test_manifest_rejects_integers_outside_finite_float_range(field: str) -> None:
    record = _record("chart-a", "report.pdf")
    if field == "bbox_points":
        record["bbox_points"] = [10**1000, 10, 180, 210]
    else:
        record["answers"]["trend"] = {
            "answer": 10**1000,
            "answer_type": "numeric",
            "task_family": "visual_reading",
            "evidence": "The plotted value is shown on the chart.",
        }

    with pytest.raises(ValueError):
        _validate_record(record, 1)


def test_pdf_corpus_runs_through_inference_and_scoring(tmp_path: Path) -> None:
    source = tmp_path / "report.pdf"
    _pdf(source)
    manifest = _manifest(
        tmp_path / "manifest.jsonl",
        [_record("chart-a", source.name), _record("chart-b", source.name)],
    )
    data = tmp_path / "data"
    protocol = build_pdf_corpus(manifest, data)

    inputs = [
        json.loads(line)
        for line in (data / "inputs/eval.jsonl").read_text().splitlines()
    ]
    assert protocol["counts"] == {"dev": 0, "eval": 2}
    assert all("answers" not in row and "source_pdf" not in row for row in inputs)
    assert len({row["source_document_sha256"] for row in inputs}) == 1

    run = tmp_path / "run"
    run_inference(data, run, split="eval", backend_name="fixture")
    result = score_run(data, run)
    assert result["overall"]["n"] == 2
    assert result["overall"]["source_document_clusters"] == 1
    assert "source_seed_clusters" not in result["overall"]
    assert (
        result["overall"]["accuracy_all_cluster_bootstrap"]["accuracy_all_95_ci"]
        is None
    )


def test_pdf_bootstrap_keeps_all_chart_families_in_one_document_cluster(
    tmp_path: Path,
) -> None:
    source_a = tmp_path / "report-a.pdf"
    source_b = tmp_path / "report-b.pdf"
    _pdf(source_a)
    _pdf(source_b)
    first = _record("line-chart", source_a.name)
    second = _record("bar-chart", source_a.name)
    second["chart_family"] = "bar"
    third = _record("second-document-chart", source_b.name)
    manifest = _manifest(tmp_path / "manifest.jsonl", [first, second, third])
    data = tmp_path / "data"
    build_pdf_corpus(manifest, data)
    run = tmp_path / "run"
    run_oracle(data, run, split="eval")
    scored = score_run(data, run)
    overall = scored["overall"]
    assert overall["source_document_clusters"] == 2
    assert "source_seed_clusters" not in overall
    assert overall["accuracy_all_cluster_bootstrap"]["clusters"] == 2
    assert overall["accuracy_all_cluster_bootstrap"]["method"].startswith(
        "source-document cluster"
    )
    assert overall["confidence_cluster_bootstrap"]["clusters"] == 2
    report = write_report(scored, tmp_path / "report").read_text(encoding="utf-8")
    assert "| Independent source document clusters | 2 |" in report
    assert "| Independent source seed clusters | 3 |" not in report


def test_pdf_corpus_rejects_document_leakage_across_splits(tmp_path: Path) -> None:
    source = tmp_path / "report.pdf"
    _pdf(source)
    manifest = _manifest(
        tmp_path / "manifest.jsonl",
        [
            _record("dev-chart", source.name, "dev"),
            _record("eval-chart", source.name, "eval"),
        ],
    )
    with pytest.raises(
        ValueError, match="cannot contribute crops to both dev and eval"
    ):
        build_pdf_corpus(manifest, tmp_path / "data")


@pytest.mark.parametrize("rotation", [90, 180, 270])
def test_pdf_corpus_renders_rotated_crop_in_display_coordinates(
    tmp_path: Path, rotation: int
) -> None:
    source = tmp_path / "rotated.pdf"
    bbox = _rotated_red_chart_pdf(source, rotation)
    record = _record(f"rotated-{rotation}", source.name)
    record["bbox_points"] = bbox
    manifest = _manifest(tmp_path / "manifest.jsonl", [record])

    build_pdf_corpus(manifest, tmp_path / "data")

    from PIL import Image

    crop = Image.open(
        tmp_path / "data/images/eval" / f"rotated-{rotation}.png"
    ).convert("RGB")
    assert crop.size == (round((bbox[2] - bbox[0]) * 2), round((bbox[3] - bbox[1]) * 2))
    assert crop.getpixel((crop.width // 2, crop.height // 2)) == (255, 0, 0)


def test_failed_pdf_corpus_build_leaves_output_directory_empty(tmp_path: Path) -> None:
    source = tmp_path / "report.pdf"
    _pdf(source)
    first = _record("valid-chart", source.name)
    later_invalid = _record("invalid-chart", source.name)
    later_invalid["page_index"] = 1
    manifest = _manifest(tmp_path / "manifest.jsonl", [first, later_invalid])
    output = tmp_path / "data"
    output.mkdir()

    with pytest.raises(ValueError, match="Invalid or excessive page count"):
        build_pdf_corpus(manifest, output)

    assert list(output.iterdir()) == []
    assert list(tmp_path.glob(".data.chartscope-*")) == []


def test_pdf_corpus_publishes_into_an_existing_empty_directory(tmp_path: Path) -> None:
    source = tmp_path / "report.pdf"
    _pdf(source)
    manifest = _manifest(tmp_path / "manifest.jsonl", [_record("chart-a", source.name)])
    output = tmp_path / "data"
    output.mkdir()

    build_pdf_corpus(manifest, output)

    assert (output / "protocol.json").is_file()
    assert (output / "images/eval/chart-a.png").is_file()


def test_pdf_corpus_requires_visible_answer_evidence(tmp_path: Path) -> None:
    source = tmp_path / "report.pdf"
    _pdf(source)
    record = _record("chart-a", source.name)
    del record["answers"]["trend"]["evidence"]
    manifest = _manifest(tmp_path / "manifest.jsonl", [record])
    with pytest.raises(ValueError, match="visible evidence"):
        build_pdf_corpus(manifest, tmp_path / "data")


def test_pdf_corpus_removes_url_credentials_and_query_tokens(tmp_path: Path) -> None:
    source = tmp_path / "report.pdf"
    _pdf(source)
    record = _record("chart-a", source.name)
    record["source_url"] = (
        "https://user:secret@example.test/report.pdf?token=private#section"
    )
    manifest = _manifest(tmp_path / "manifest.jsonl", [record])
    protocol = build_pdf_corpus(manifest, tmp_path / "data")
    assert (
        protocol["source_documents"][0]["source_url"]
        == "https://example.test/report.pdf"
    )
    serialized = (tmp_path / "data/protocol.json").read_text()
    assert "secret" not in serialized and "token=private" not in serialized


def test_pdf_corpus_preserves_ipv6_source_url_syntax(tmp_path: Path) -> None:
    source = tmp_path / "report.pdf"
    _pdf(source)
    record = _record("chart-a", source.name)
    record["source_url"] = (
        "https://user:secret@[2001:db8::1]:8443/report.pdf?token=private"
    )
    manifest = _manifest(tmp_path / "manifest.jsonl", [record])

    protocol = build_pdf_corpus(manifest, tmp_path / "data")

    assert protocol["source_documents"][0]["source_url"] == (
        "https://[2001:db8::1]:8443/report.pdf"
    )


def test_pdf_corpus_rejects_malformed_source_url_port(tmp_path: Path) -> None:
    source = tmp_path / "report.pdf"
    _pdf(source)
    record = _record("chart-a", source.name)
    record["source_url"] = "https://example.test:invalid/report.pdf"
    manifest = _manifest(tmp_path / "manifest.jsonl", [record])
    with pytest.raises(ValueError, match="invalid port"):
        build_pdf_corpus(manifest, tmp_path / "data")


def test_pdf_corpus_rejects_path_like_crop_id(tmp_path: Path) -> None:
    source = tmp_path / "report.pdf"
    _pdf(source)
    record = _record("../escape", source.name)
    manifest = _manifest(tmp_path / "manifest.jsonl", [record])
    with pytest.raises(ValueError, match="safe filename component"):
        build_pdf_corpus(manifest, tmp_path / "data")


def test_pdf_corpus_rejects_symlink_output_directory(tmp_path: Path) -> None:
    source = tmp_path / "report.pdf"
    _pdf(source)
    manifest = _manifest(tmp_path / "manifest.jsonl", [_record("chart-a", source.name)])
    destination = tmp_path / "destination"
    destination.mkdir()
    output_link = tmp_path / "output-link"
    output_link.symlink_to(destination, target_is_directory=True)
    with pytest.raises(ValueError, match="must not be a symlink"):
        build_pdf_corpus(manifest, output_link)


def test_pdf_corpus_rejects_source_path_outside_manifest_directory(
    tmp_path: Path,
) -> None:
    source = tmp_path / "report.pdf"
    _pdf(source)
    manifest_dir = tmp_path / "manifest"
    manifest_dir.mkdir()
    record = _record("chart-a", "../report.pdf")
    manifest = _manifest(manifest_dir / "manifest.jsonl", [record])
    with pytest.raises(ValueError, match="escapes the manifest directory"):
        build_pdf_corpus(manifest, manifest_dir / "data")


def test_pdf_corpus_detects_changed_crop_image(tmp_path: Path) -> None:
    source = tmp_path / "report.pdf"
    _pdf(source)
    manifest = _manifest(tmp_path / "manifest.jsonl", [_record("chart-a", source.name)])
    data = tmp_path / "data"
    build_pdf_corpus(manifest, data)
    (data / "images/eval/chart-a.png").write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed image"):
        validate_pdf_corpus(data)


def test_pdf_corpus_validator_rejects_bad_scoring_metadata(tmp_path: Path) -> None:
    source = tmp_path / "report.pdf"
    _pdf(source)
    manifest = _manifest(tmp_path / "manifest.jsonl", [_record("chart-a", source.name)])
    data = tmp_path / "data"
    build_pdf_corpus(manifest, data)
    input_path = data / "inputs/eval.jsonl"
    row = json.loads(input_path.read_text().splitlines()[0])
    row["source_seed"] = "invalid"
    input_path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid source seed"):
        validate_pdf_corpus(data)


def test_pdf_corpus_validator_matches_row_and_protocol_provenance(
    tmp_path: Path,
) -> None:
    source = tmp_path / "report.pdf"
    _pdf(source)
    manifest = _manifest(tmp_path / "manifest.jsonl", [_record("chart-a", source.name)])
    data = tmp_path / "data"
    build_pdf_corpus(manifest, data)
    protocol_path = data / "protocol.json"
    protocol = json.loads(protocol_path.read_text())
    protocol["source_documents"][0]["license"] = "different terms"
    protocol_path.write_text(json.dumps(protocol), encoding="utf-8")
    with pytest.raises(ValueError, match="Protocol provenance does not match"):
        validate_pdf_corpus(data)


def test_pdf_corpus_validator_checks_input_gold_crop_provenance(tmp_path: Path) -> None:
    source = tmp_path / "report.pdf"
    _pdf(source)
    manifest = _manifest(tmp_path / "manifest.jsonl", [_record("chart-a", source.name)])
    data = tmp_path / "data"
    build_pdf_corpus(manifest, data)
    input_path = data / "inputs/eval.jsonl"
    row = json.loads(input_path.read_text().splitlines()[0])
    row["page_index"] = 1
    input_path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="page_index"):
        validate_pdf_corpus(data)


def test_pdf_corpus_rejects_non_object_manifest_row(tmp_path: Path) -> None:
    source = tmp_path / "report.pdf"
    _pdf(source)
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("null\n", encoding="utf-8")
    with pytest.raises(ValueError, match="must be a JSON object"):
        build_pdf_corpus(manifest, tmp_path / "data")


def test_pdf_corpus_cli_builds_dataset(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = tmp_path / "report.pdf"
    _pdf(source)
    manifest = _manifest(tmp_path / "manifest.jsonl", [_record("chart-a", source.name)])
    result = main(
        [
            "pdf-corpus",
            "build",
            "--manifest",
            str(manifest),
            "--out",
            str(tmp_path / "data"),
        ]
    )
    assert result == 0
    assert json.loads(capsys.readouterr().out)["dataset_type"] == "pdf_chart_corpus"


def test_pdf_corpus_rejects_oversized_render_before_rasterization(
    tmp_path: Path,
) -> None:
    pymupdf = _pymupdf()
    source = tmp_path / "wide.pdf"
    document = pymupdf.open()
    document.new_page(width=2500, height=100)
    document.save(source)
    document.close()
    record = _record("wide-chart", source.name)
    record["bbox_points"] = [10, 10, 2100, 80]
    manifest = _manifest(tmp_path / "manifest.jsonl", [record])
    with pytest.raises(ValueError, match="larger than 4096 pixels per side"):
        build_pdf_corpus(manifest, tmp_path / "data")
